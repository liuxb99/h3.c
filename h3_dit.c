#include "h3_dit.h"

#include "h3_internal.h"

#include "h3_dit_schedule.h"
#include "h3_weights.h"
#include "h3_lora.h"
#include "h3_dit_gguf.h"   /* R5b opt-in GGUF binding; inert unless H3_GGUF_MODEL is set */

#include <sys/statvfs.h>

static const char *h3_dump_dir(void);
static int h3_dump_selective_mode(void);
static int h3_dump_quota_suppress(int suppress);
static int h3_dump_gate_open(const h3_dit *dit);
static int h3_dump_tap_allowed(const h3_dit *dit, const char *name);
static void dit_dump_raw(h3_dit *dit, const void *values, size_t bytes,
                         const char *tag, uint32_t rows, uint32_t cols,
                         const char *dtype);
static void dit_dump_gpu(h3_dit *dit, const h3_gpu_tensor *tensor,
                         const char *tag, uint32_t rows, uint32_t cols);
static int dit_dump_pause(h3_dit *dit);
static int dit_dump_resume(h3_dit *dit);
static void refine_dump(h3_dit *dit, const h3_gpu_tensor *tensor,
                        const char *tag);
static void cond_debug(h3_dit *dit, const h3_gpu_tensor *input,
                       const h3_gpu_tensor *weight,
                       const h3_gpu_tensor *bias,
                       const h3_gpu_tensor *output, const char *phase);

#include <math.h>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* R02 experiment knob (mirrors h3_dit_schedule.c): conditioning timestep =
 * sigma instead of 1 - sigma.  Toggles the TIME MAPPING only. */
static int h3_t_sigma_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("H3_T_SIGMA_MODE");
        cached = env && *env && strcmp(env, "0") != 0;
    }
    return cached;
}

/* R02 prediction-consumption knob (independent of the time mapping):
 * 0 = native velocity semantics (extrapolation enabled, Euler delta =
 *     sigma - sigma_next);
 * 1 = reference eps semantics (no extrapolation, Euler delta =
 *     sigma_next - sigma, denoised = x - sigma * model output). */
static int h3_pred_mode(void) {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("H3_PRED_MODE");
        cached = env && *env && strcmp(env, "0") != 0 ? 1 : 0;
    }
    return cached;
}

enum {
    TEXT_DIM = 5120,
    HIDDEN = 5376,
    HEADS = 56,
    HEAD_DIM = 128,
    INNER = HEADS * HEAD_DIM,
    FFN = 14336,
    VIDEO_CHANNELS = 24,
    VIDEO_PATCH = 96,
    AUDIO_CHANNELS = 32,
    AUDIO_STREAMS = 2,
    ROPE_FREQS = 16,
    ROPE_HALF = 48,
    SLOTS = 6,
    FINAL_SLOTS = 2
};

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *qkv_int8;
    h3_gpu_tensor *qkv_scales;
    h3_gpu_tensor *q_norm;
    h3_gpu_tensor *k_norm;
    h3_gpu_tensor *out;
    h3_gpu_tensor *out_int8;
    h3_gpu_tensor *out_scales;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *fc2;
    h3_gpu_tensor *fc1_int8;
    h3_gpu_tensor *fc1_scales;
    h3_gpu_tensor *fc2_int8;
    h3_gpu_tensor *fc2_scales;
} h3_dit_block;

enum {
    STREAM_QKV,
    STREAM_OUT,
    STREAM_FC1,
    STREAM_FC2,
    STREAM_MATRICES
};

typedef struct {
    const char *path;
    uint64_t file_offset;
    size_t elements;
    unsigned field;
} h3_dit_stream_source;

typedef struct {
    h3_dit_stream_source sources[STREAM_MATRICES];
} h3_dit_stream_layer;

struct h3_dit {
    h3_gpu *gpu;
    h3_weight_store *weights;
    h3_dit_schedule *schedule;
    /* R5b GGUF weight binding (opt-in via H3_GGUF_MODEL; NULL on the
       default h3c-built weight path — nothing here runs when unset). */
    h3_dit_gguf *gguf;
    h3_gguf_metal_ctx *gguf_metal;
    /* R52 runtime Pika Flex adapter fold (H3_LORA); NULL keeps the
       pre-R52 load path bit-identical. */
    h3_lora *lora;
    h3_lora *packed_lora_probe;
    int packed_lora_all;
    /* Cached +-1 Hadamard matrices (transposed storage) for convrot
       int8 weight dequantization, one slot per group size. */
    h3_gpu_tensor *had_tensors[4];
    uint32_t had_sizes[4];
    int fused_mlp;
    int nax_mlp;
    int int8_mlp;
    int int8_qkv;
    int int8_attention_out;
    int keep_bf16_qkv;
    int keep_bf16_attention_out;
    int use_slower_row_major_attention_output;
    int use_slower_unfused_int8_inputs;
    int use_slower_unfused_qkv_rope;
    int use_slower_scalar_qkv_rms;
    /* Native convrot space (H3_NATIVE_INT8): attention out-proj and FC2
     * consume the checkpoint's rotated int8 payloads plus per-row F32
     * scales directly (no BF16 materialization for them), with activations
     * rotated and quantized by h3_rotate_quantize_bf16_int8_rows.  QKV,
     * FC1 and attention stay dequantized BF16 until fused rotated
     * producers land. */
    int native_int8;
    int use_slower_uncached_int8_scales;
    int use_slower_dynamic_fc1_k;
    int use_slower_grouped_quantizer;
    int use_int8_row_fc2;
    int ssd_streaming;
    int keep_bf16_mlp;
    uint32_t packed_mlp_tile;
    int activation_aliases;
    int fused_patch_projection;
    int fused_patch_pack;
    float sol_attn_tau;
    uint32_t sol_scratch_nqb;
    h3_gpu_tensor *sol_pooled, *sol_scores, *sol_thresholds,
        *sol_sel_offsets, *sol_sel_indices;
    int token_reduction;
    int token_reduction_active;
    unsigned token_reduction_begin;
    unsigned token_reduction_end;
    unsigned token_reduction_early_steps;
    unsigned token_reduction_early_end;
    float token_reduction_scale;
    float spatial_rope_scale;
    int bf16_final;
    unsigned core_reuse_interval;
    unsigned core_forward_count;
    int core_residual_ready;
    int dump_active;
    int dump_done;
    int dump_all;
    int dump_step;
    unsigned packed_gain_count;
    struct { char name[96]; float gain; } packed_gain[12];
    unsigned dump_block;
    unsigned active_block_count;
    uint8_t block_active[H3_DIT_BLOCKS];
    h3_layout layout;
    h3_sigma_schedule sigmas;
    int latent_t;
    int latent_h;
    int latent_w;
    int audio_t;
    uint32_t text_rows;
    uint32_t video_condition_rows;
    float *audit_condition_frame;
    uint32_t audio_condition_rows;
    uint32_t audio_rows;
    uint32_t video_rows;
    uint32_t video_total_rows;
    uint32_t audio_total_rows;
    uint32_t audio_target_start;
    uint32_t video_target_start;
    uint32_t sequence;
    uint32_t reduced_sequence;
    uint32_t reduced_video_rows;
    uint32_t token_baseline_rows;
    h3_gpu_tensor *refined_text;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *reduced_rope_cos;
    h3_gpu_tensor *reduced_rope_sin;
    h3_gpu_tensor **row_maps;
    h3_gpu_tensor **reduced_row_maps;
    h3_gpu_tensor **final_audio_maps;
    h3_gpu_tensor **final_video_maps;
    h3_gpu_tensor *video_patch_w;
    h3_gpu_tensor *video_patch_b;
    h3_gpu_tensor *audio_patch_w;
    h3_gpu_tensor *audio_patch_b;
    h3_dit_block blocks[H3_DIT_BLOCKS];
    h3_dit_block stream_slots[2];
    h3_dit_stream_layer stream_layers[H3_DIT_BLOCKS];
    unsigned stream_ready_layer;
    unsigned stream_ready_slot;
    uint64_t stream_bytes;
    double stream_read_seconds;
    double stream_wait_seconds;
    h3_gpu_tensor *final_norm;
    h3_gpu_tensor *final_video_w;
    h3_gpu_tensor *final_video_b;
    h3_gpu_tensor *final_audio_w;
    h3_gpu_tensor *final_audio_b;
    h3_gpu_tensor *video_input;
    h3_gpu_tensor *audio_input;
    h3_gpu_tensor *video_projected_f32;
    h3_gpu_tensor *audio_projected_f32;
    h3_gpu_tensor *video_projected;
    h3_gpu_tensor *audio_projected;
    h3_gpu_tensor *video_projection_map;
    h3_gpu_tensor *audio_projection_map;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *core_input;
    h3_gpu_tensor *core_residual;
    h3_gpu_tensor *mod_attention;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *attention_heads;
    h3_gpu_tensor *attention_output;
    h3_gpu_tensor *token_pool_pairs;
    h3_gpu_tensor *token_baseline_indices;
    h3_gpu_tensor *token_expand_parents;
    h3_gpu_tensor *token_original;
    int token_original_in_qkv;
    size_t token_original_offset;
    size_t token_baseline_offset;
    h3_gpu_tensor *mod_mlp;
    h3_gpu_tensor *fc1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *mlp_output;
    h3_gpu_tensor *int8_activation;
    h3_gpu_tensor *int8_activation_scales;
    h3_gpu_tensor *final_audio_input;
    h3_gpu_tensor *final_video_input;
    h3_gpu_tensor *final_audio_inverse;
    h3_gpu_tensor *final_video_inverse;
    h3_gpu_tensor *final_audio_norm;
    h3_gpu_tensor *final_video_norm;
    h3_gpu_tensor *final_audio_f32;
    h3_gpu_tensor *final_video_f32;
    h3_gpu_tensor *audio_output;
    h3_gpu_tensor *video_output;
    h3_gpu_tensor *audio_output_bf16;
    h3_gpu_tensor *video_output_bf16;
    h3_gpu_tensor *previous_audio_velocity;
    h3_gpu_tensor *previous_video_velocity;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static unsigned command_block_interval(const h3_dit *dit) {
    const char *value = getenv("H3_DIT_COMMAND_BLOCKS");
    if (value && *value) {
        char *end = NULL;
        long parsed = strtol(value, &end, 10);
        return end != value && !*end && parsed >= 0 &&
               parsed <= H3_DIT_BLOCKS ? (unsigned)parsed : 0;
    }
    if (h3_gpu_is_m5(dit->gpu))
        return dit->active_block_count * 3 / 5;
    return dit->active_block_count == H3_DIT_BLOCKS ? 30u : 0u;
}

static int gpu_op(h3_dit *dit, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(dit->gpu));
    return 0;
}

static void report(h3_dit_progress progress, void *opaque, const char *phase,
                   int completed, int total) {
    if (progress) progress(phase, completed, total, opaque);
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *bf1(h3_dit *dit, const char *name, uint64_t width,
                          char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 1, shape,
                               error, error_size);
}

/* Fetch (or build and cache) the transposed +-1 Hadamard matrix of a
   group size for convrot dequantization.  Entry [j*G + k] holds H[k][j]
   so the Metal kernel reads coalesced rows; the kernel applies the 1/
   sqrt(G) normalization itself, so only +-1 signs live on the GPU.
   Verified numerically against Comfy checkpoints: file rows equal the
   original weight rows rotated by this H (corr = 1.0000). */
static h3_gpu_tensor *dit_had(h3_dit *dit, uint32_t groupsize,
                              char *error, size_t error_size) {
    size_t empty = 4;
    for (size_t slot = 0; slot < 4; slot++) {
        if (dit->had_sizes[slot] == groupsize && dit->had_tensors[slot])
            return dit->had_tensors[slot];
        if (!dit->had_tensors[slot] && empty == 4) empty = slot;
    }
    if (empty == 4) {
        fail(error, error_size, "no Hadamard cache slot for group %u",
             groupsize);
        return NULL;
    }
    static const float h4[4][4] = {
        {1.0f, 1.0f, 1.0f, -1.0f}, {1.0f, 1.0f, -1.0f, 1.0f},
        {1.0f, -1.0f, 1.0f, 1.0f}, {-1.0f, 1.0f, 1.0f, 1.0f}};
    size_t width = 1;
    float *had = malloc((size_t)groupsize * groupsize * sizeof(*had));
    if (!had) {
        fail(error, error_size, "out of memory building Hadamard %u",
             groupsize);
        return NULL;
    }
    had[0] = 1.0f;
    while (width < groupsize) {
        float *grown = malloc(width * width * 16 * sizeof(*grown));
        if (!grown) {
            fail(error, error_size, "out of memory growing Hadamard %u",
                 groupsize);
            free(had);
            return NULL;
        }
        for (size_t i = 0; i < width; i++)
            for (size_t j = 0; j < width; j++)
                for (int k = 0; k < 4; k++)
                    for (int l = 0; l < 4; l++)
                        grown[(i * 4 + k) * width * 4 + j * 4 + l] =
                            had[i * width + j] * h4[k][l];
        free(had);
        had = grown;
        width *= 4;
    }
    /* had currently holds H row-major; transpose in place by pair swap
       so [j*G + k] = H[k][j]. */
    for (size_t j = 0; j < groupsize; j++)
        for (size_t k = j + 1; k < groupsize; k++) {
            float hold = had[j * groupsize + k];
            had[j * groupsize + k] = had[k * groupsize + j];
            had[k * groupsize + j] = hold;
        }
    h3_gpu_tensor *tensor = h3_gpu_tensor_from_f32(dit->gpu, had,
                                                   (size_t)groupsize *
                                                   groupsize);
    free(had);
    if (!tensor) {
        fail(error, error_size, "cannot upload Hadamard %u: %s", groupsize,
             h3_gpu_error(dit->gpu));
        return NULL;
    }
    dit->had_tensors[empty] = tensor;
    dit->had_sizes[empty] = groupsize;
    return tensor;
}

static h3_gpu_tensor *bf2_raw(h3_dit *dit, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    if (dit->gguf && h3_weights_gguf_packed_iq1s(name)) {
        /* IQ1_S matmul weights stay packed for the resident Metal GGUF
           kernel: leave the bf16 slot empty (empty error = deliberate
           skip, tolerated by LOAD2) and run_block routes this site. */
        if (error && error_size) error[0] = '\0';
        return NULL;
    }
    /* R51 GGUF-first at the main-block load point: when the bound GGUF
     * carries this engine weight in a widenable (non-IQ1S-Metal)
     * disposition — the LoRA-fold case — the folded GGUF is authoritative
     * and the native int8 convrot store must NOT shadow it.  Route through
     * the plain bf16 loader (its load_tensor embeds the GGUF-first probe;
     * dtype BF16 so the probe fires).  On any widen failure the error is
     * cleared and the native paths below run unchanged. */
    if (dit->gguf) {
        const h3_dit_gguf_entry *gguf_entry =
            h3_dit_gguf_find(dit->gguf, name);
        if (gguf_entry && gguf_entry->disp != H3_GGUF_DISP_IQ1S_METAL) {
            uint64_t shape[] = {rows, columns};
            h3_gpu_tensor *widened = h3_weight_load_bf16(
                dit->weights, dit->gpu, name, 2, shape, error, error_size);
            if (widened) return widened;
            if (error) error[0] = '\0';  /* fall through to native */
        }
    }
    if (h3_weight_is_quantized(dit->weights, name)) {
        /* Comfy int8 checkpoint: file holds I8 payload plus per-row F32
           scales plus a comfy_quant sidecar (semantics gate checked at
           registration).  Materialize BF16 on the GPU here; every
           downstream consumer, including runtime requantization, then
           behaves exactly as in the BF16 baseline. */
        char detail[512];
        char scale_name[1024];
        static int dequant_hits;
        if (++dequant_hits % 50 == 1)
            fprintf(stderr, "\n[comfy-int8 dequant #%d %s]\n",
                    dequant_hits, name);
        uint32_t groupsize = 0;
        int convrot = 0;
        if (!h3_weight_quant_info(dit->weights, name, &groupsize, &convrot,
                                  detail, sizeof detail)) {
            fail(error, error_size, "%s: %s", name, detail);
            return 0;
        }
        uint64_t weight_shape[] = {rows, columns};
        uint64_t scale_shape[] = {rows, 1};
        h3_gpu_tensor *weight, *scale, *materialized = NULL;
        if (strlen(name) > 7 && !strcmp(name + strlen(name) - 7, ".weight"))
            snprintf(scale_name, sizeof scale_name, "%.*s.weight_scale",
                     (int)(strlen(name) - 7), name);
        else
            snprintf(scale_name, sizeof scale_name, "%s.weight_scale", name);
        weight = h3_weight_load_i8(dit->weights, dit->gpu, name, 2,
                                   weight_shape, detail, sizeof detail);
        if (!weight) {
            fail(error, error_size, "%s: %s", name, detail);
            return 0;
        }
        scale = h3_weight_load_f32(dit->weights, dit->gpu, scale_name, 2,
                                   scale_shape, detail, sizeof detail);
        if (!scale) {
            free_tensor(&weight);
            fail(error, error_size, "%s: %s", scale_name, detail);
            return 0;
        }
        const h3_gpu_tensor *had = NULL;
        h3_gpu_tensor *rowmap = NULL;
        int ok = 0;
        if (convrot) {
            had = dit_had(dit, groupsize, detail, sizeof detail);
            if (!had) goto dequant_failed;
            if (strstr(name, "attn.qkv_proj.weight")) {
                /* The checkpoint stores qkv rows grouped q|k|v; the
                   engine (and the original checkpoint) use per-head
                   interleaved rows.  Map destination row -> file row. */
                if (rows % 384) {
                    fail(error, error_size,
                         "%s has %llu qkv rows, not a 384 multiple", name,
                         (unsigned long long)rows);
                    goto dequant_failed;
                }
                uint32_t heads_per_component = (uint32_t)(rows / 384);
                uint32_t *map = malloc((size_t)rows * sizeof(*map));
                if (!map) {
                    fail(error, error_size,
                         "out of memory building qkv row map");
                    goto dequant_failed;
                }
                for (uint32_t row = 0; row < rows; row++) {
                    uint32_t head = row / 128;
                    map[row] = ((head % 3) * heads_per_component +
                                head / 3) * 128 + row % 128;
                }
                rowmap = h3_gpu_tensor_from_u32(dit->gpu, map,
                                                (size_t)rows);
                free(map);
                if (!rowmap) {
                    fail(error, error_size, "qkv row map: %s",
                         h3_gpu_error(dit->gpu));
                    goto dequant_failed;
                }
            }
        }
        materialized = h3_gpu_tensor_new_bf16(dit->gpu,
                                              (size_t)rows * columns);
        if (!materialized) {
            fail(error, error_size, "out of memory materializing %s", name);
            goto dequant_failed;
        }
        ok = convrot
            ? h3_gpu_dequant_convrot(dit->gpu, materialized, weight, scale,
                                     had, rowmap, (uint32_t)rows,
                                     (uint32_t)columns, groupsize)
            : h3_gpu_dequant_int8_rows(dit->gpu, materialized, weight,
                                       scale, (uint32_t)rows,
                                       (uint32_t)columns);
        if (!ok) {
            fail(error, error_size, "%s dequant: %s", name,
                 h3_gpu_error(dit->gpu));
            goto dequant_failed;
        }
        if (rowmap) free_tensor(&rowmap);
        free_tensor(&weight);
        free_tensor(&scale);
        return materialized;
      dequant_failed:
        if (rowmap) free_tensor(&rowmap);
        if (materialized) free_tensor(&materialized);
        free_tensor(&weight);
        free_tensor(&scale);
        if (!error[0]) fail(error, error_size, "%s dequant failed", name);
        return 0;
    }
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_bf16(dit->weights, dit->gpu, name, 2, shape,
                               error, error_size);
}

/* R52: every main-block linear weight funnels through here, so the Pika
 * Flex LoRA delta lands in the BF16 copy before any int8 requantizer runs.
 * The R41 qkv layout and the W8A8 quantizers are therefore unchanged. */
static h3_gpu_tensor *bf2(h3_dit *dit, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    h3_gpu_tensor *weight = bf2_raw(dit, name, rows, columns, error,
                                    error_size);
    if (!weight || !dit->lora || !h3_lora_has(dit->lora, name)) return weight;
    /* R52 native convrot mode binds out-proj / fc2 payloads directly; their
       delta is folded into the rotated int8 payload after load_native_int8
       (a BF16 fold here would only be discarded). */
    if (dit->native_int8 &&
        (strstr(name, ".attn.out_proj.weight") || strstr(name, ".mlp.fc2.weight")))
        return weight;
    if (!h3_lora_apply(dit->lora, dit->gpu, weight, name, rows, columns,
                       error, error_size)) {
        h3_gpu_tensor_free(weight);
        return NULL;
    }
    return weight;
}


static h3_gpu_tensor *f1(h3_dit *dit, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 1, shape,
                              error, error_size);
}

static h3_gpu_tensor *f2(h3_dit *dit, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return h3_weight_load_f32(dit->weights, dit->gpu, name, 2, shape,
                              error, error_size);
}

static int copy_layout(h3_dit *dit, const h3_layout *layout,
                       char *error, size_t error_size) {
    dit->layout = *layout;
    dit->layout.segments = NULL;
    dit->layout.positions = NULL;
    if (layout->segment_count) {
        dit->layout.segments = malloc(layout->segment_count *
                                      sizeof(*layout->segments));
        if (!dit->layout.segments) goto oom;
        memcpy(dit->layout.segments, layout->segments,
               layout->segment_count * sizeof(*layout->segments));
    }
    if (layout->seq_len) {
        dit->layout.positions = malloc(layout->seq_len *
                                       sizeof(*layout->positions));
        if (!dit->layout.positions) goto oom;
        memcpy(dit->layout.positions, layout->positions,
               layout->seq_len * sizeof(*layout->positions));
    }
    return 1;
oom:
    fail(error, error_size, "out of memory copying packed H3 layout");
    h3_layout_free(&dit->layout);
    return 0;
}

static int validate_layout(h3_dit *dit, const h3_text_embedding *text,
                           char *error, size_t error_size) {
    const h3_layout *layout = &dit->layout;
    if (!text || !text->values || text->width != TEXT_DIM || !text->tokens ||
        layout->signature[0] != (int)text->tokens ||
        !layout->segments || layout->segment_count < 3 ||
        layout->segments[0].kind != H3_SEG_TEXT ||
        layout->segments[layout->segment_count - 1].kind != H3_SEG_VIDEO ||
        layout->signature[1] < 1 || layout->signature[2] < 2 ||
        layout->signature[3] < 2 || layout->signature[4] < 1 ||
        layout->signature[2] % 2 || layout->signature[3] % 2 ||
        layout->seq_len > UINT32_MAX || text->tokens > UINT32_MAX ||
        layout->img_cond_rows > UINT32_MAX ||
        layout->audio_cond_rows > UINT32_MAX ||
        layout->audio_target_rows > UINT32_MAX ||
        layout->img_target_rows > UINT32_MAX) {
        fail(error, error_size,
             "DiT requires a valid contiguous H3 packed layout");
        return 0;
    }
    size_t cursor = 0, text_rows = 0, video_condition = 0;
    size_t audio_condition = 0, video_target = 0, audio_target = 0;
    unsigned target_video_segments = 0, target_audio_segments = 0;
    for (size_t index = 0; index < layout->segment_count; index++) {
        const h3_segment *segment = &layout->segments[index];
        if (segment->start != cursor || segment->stop < segment->start ||
            segment->stop > layout->seq_len) {
            fail(error, error_size, "DiT layout segments are not contiguous");
            return 0;
        }
        size_t rows = segment->stop - segment->start;
        switch (segment->kind) {
        case H3_SEG_TEXT: text_rows += rows; break;
        case H3_SEG_COND:
        case H3_SEG_REF_IMAGE: video_condition += rows; break;
        case H3_SEG_REF_AUDIO: audio_condition += rows; break;
        case H3_SEG_AUDIO:
            audio_target += rows;
            target_audio_segments++;
            dit->audio_target_start = (uint32_t)segment->start;
            break;
        case H3_SEG_VIDEO:
            video_target += rows;
            target_video_segments++;
            dit->video_target_start = (uint32_t)segment->start;
            break;
        default:
            fail(error, error_size, "DiT layout contains an unknown segment");
            return 0;
        }
        cursor = segment->stop;
    }
    if (cursor != layout->seq_len || text_rows != text->tokens ||
        video_condition != layout->img_cond_rows ||
        audio_condition != layout->audio_cond_rows ||
        video_target != layout->img_target_rows ||
        audio_target != layout->audio_target_rows ||
        target_video_segments != 1 || target_audio_segments != 1 ||
        video_condition > UINT32_MAX - video_target ||
        audio_condition > UINT32_MAX - audio_target) {
        fail(error, error_size, "DiT layout row-source counts are inconsistent");
        return 0;
    }
    if (text->tags) {
        for (size_t index = 0; index < text->tokens; index++) {
            if (text->tags[index] >= H3_DIT_MODALITIES) {
                fail(error, error_size, "DiT text presentation has an invalid tag");
                return 0;
            }
        }
    }
    dit->latent_t = layout->signature[1];
    dit->latent_h = layout->signature[2];
    dit->latent_w = layout->signature[3];
    dit->audio_t = layout->signature[4];
    dit->text_rows = (uint32_t)text->tokens;
    dit->video_condition_rows = (uint32_t)video_condition;
    dit->audio_condition_rows = (uint32_t)audio_condition;
    dit->audio_rows = (uint32_t)layout->audio_target_rows;
    dit->video_rows = (uint32_t)layout->img_target_rows;
    dit->video_total_rows = (uint32_t)(video_condition + video_target);
    dit->audio_total_rows = (uint32_t)(audio_condition + audio_target);
    dit->sequence = (uint32_t)layout->seq_len;
    return 1;
}

static int configure_token_reduction(h3_dit *dit, int requested,
                                     char *error, size_t error_size) {
    const char *enabled = getenv("H3_TOKEN_REDUCTION");
    if (!requested &&
        (!enabled || !*enabled || !strcmp(enabled, "0"))) return 1;
    unsigned begin = 4, end = 30;
    const char *range = getenv("H3_TOKEN_REDUCTION_BLOCKS");
    if (range && *range) {
        char *middle = NULL;
        unsigned long parsed_begin = strtoul(range, &middle, 10);
        if (middle == range || *middle != ':') {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_BLOCKS must be BEGIN:END");
            return 0;
        }
        char *tail = NULL;
        unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
        if (tail == middle + 1 || *tail || parsed_begin >= parsed_end ||
            parsed_end > H3_DIT_BLOCKS) {
            fail(error, error_size,
                 "token-reduction block range must satisfy 0 <= BEGIN < END <= 50");
            return 0;
        }
        begin = (unsigned)parsed_begin;
        end = (unsigned)parsed_end;
    }
    /* Coarse structure is tolerant of a deeper reduced stack while the first
     * noisy samples form. Restore earlier once fine detail starts resolving. */
    unsigned early_steps = end < 40 ? 10 : 0;
    unsigned early_end = end < 40 ? 40 : end;
    const char *early = getenv("H3_TOKEN_REDUCTION_EARLY");
    if (early && *early) {
        if (!strcmp(early, "0")) {
            early_steps = 0;
            early_end = end;
        } else {
            char *middle = NULL;
            unsigned long parsed_steps = strtoul(early, &middle, 10);
            if (middle == early || *middle != ':') {
                fail(error, error_size,
                     "H3_TOKEN_REDUCTION_EARLY must be STEPS:END");
                return 0;
            }
            char *tail = NULL;
            unsigned long parsed_end = strtoul(middle + 1, &tail, 10);
            if (tail == middle + 1 || *tail || !parsed_steps ||
                parsed_steps > 1000 || parsed_end <= end ||
                parsed_end > H3_DIT_BLOCKS) {
                fail(error, error_size,
                     "early token reduction requires STEPS > 0 and "
                     "base END < END <= 50");
                return 0;
            }
            early_steps = (unsigned)parsed_steps;
            early_end = (unsigned)parsed_end;
        }
    }
    float scale = 1.0f;
    const char *scale_text = getenv("H3_TOKEN_REDUCTION_SCALE");
    if (scale_text && *scale_text) {
        char *tail = NULL;
        scale = strtof(scale_text, &tail);
        if (tail == scale_text || *tail || !isfinite(scale) ||
            scale < 0.0f || scale > 2.0f) {
            fail(error, error_size,
                 "H3_TOKEN_REDUCTION_SCALE must be in [0, 2]");
            return 0;
        }
    }
    uint32_t spatial_height = (uint32_t)dit->latent_h / 2;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint64_t reduced_video =
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * reduced_width;
    if (!spatial_height || !spatial_width ||
        (uint64_t)(uint32_t)dit->latent_t * spatial_height * spatial_width !=
            dit->video_rows ||
        dit->video_target_start + dit->video_rows != dit->sequence ||
        reduced_video > UINT32_MAX ||
        reduced_video > UINT32_MAX - dit->video_target_start) {
        fail(error, error_size,
             "token reduction requires the target video to end the packed layout");
        return 0;
    }
    dit->token_reduction = 1;
    dit->token_reduction_begin = begin;
    dit->token_reduction_end = end;
    dit->token_reduction_early_steps = early_steps;
    dit->token_reduction_early_end = early_end;
    dit->token_reduction_scale = scale;
    dit->reduced_video_rows = (uint32_t)reduced_video;
    dit->token_baseline_rows = dit->video_rows - dit->reduced_video_rows;
    dit->reduced_sequence = dit->video_target_start +
                            dit->reduced_video_rows;
    return 1;
}

static void token_pool_sources(const h3_dit *dit, uint32_t reduced_row,
                               uint32_t *first, uint32_t *second) {
    if (reduced_row < dit->video_target_start) {
        *first = reduced_row;
        *second = reduced_row;
        return;
    }
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = reduced_row - dit->video_target_start;
    uint32_t source = dit->video_target_start +
        (local / reduced_width) * spatial_width +
        (local % reduced_width) * 2;
    *first = source;
    *second = source + ((source - dit->video_target_start) % spatial_width + 1 <
                        spatial_width ? 1u : 0u);
}

static uint32_t token_reduced_parent(const h3_dit *dit, uint32_t full_row) {
    if (full_row < dit->video_target_start) return full_row;
    uint32_t spatial_width = (uint32_t)dit->latent_w / 2;
    uint32_t reduced_width = (spatial_width + 1) / 2;
    uint32_t local = full_row - dit->video_target_start;
    return dit->video_target_start + (local / spatial_width) * reduced_width +
           (local % spatial_width) / 2;
}

/* Native convrot space: load the checkpoint's rotated int8 payload and its
 * per-row F32 scale straight into engine tensors — no dequantization step.
 * Shapes are the same engine dimensions bf2() would request; the loaders
 * validate them against the file.  Requires comfy_quant convrot semantics
 * with group 256, matching h3_rotate_quantize_bf16_int8_rows. */
static int load_native_int8_pair(h3_dit *dit, h3_gpu_tensor **weight_out,
                                 h3_gpu_tensor **scale_out, const char *name,
                                 uint64_t rows, uint64_t columns,
                                 char *error, size_t error_size) {
    char detail[512];
    char scale_name[1024];
    uint32_t groupsize = 0;
    int convrot = 0;
    uint64_t weight_shape[] = {rows, columns};
    uint64_t scale_shape[] = {rows, 1};
    if (!h3_weight_quant_info(dit->weights, name, &groupsize, &convrot,
                              detail, sizeof detail) || !convrot ||
        groupsize != 256) {
        if (getenv("H3_DEBUG_NATIVE")) {
            fprintf(stderr, "native-debug: store=%p dir=%s name=%s\n",
                    (void *)dit->weights, getenv("H3_DEBUG_NATIVE_DIR") ?
                    getenv("H3_DEBUG_NATIVE_DIR") : "?", name);
            size_t shards = h3_weight_store_shards(dit->weights);
            for (size_t i = 0; i < shards; i++)
                fprintf(stderr, "native-debug: shard %zu\n", i);
            const h3_st_header *hd = NULL;
            char sc[1024];
            snprintf(sc, sizeof sc, "%.*s.comfy_quant",
                     (int)(strlen(name) - 7), name);
            fprintf(stderr, "native-debug: sidecar=%s found=%d\n", sc,
                    h3_weight_find(dit->weights, sc, &hd) != NULL);
        }
        fail(error, error_size,
             "%s is not convrot group-256 int8 (native mode): %s", name,
             detail);
        return 0;
    }
    if (strlen(name) > 7 && !strcmp(name + strlen(name) - 7, ".weight"))
        snprintf(scale_name, sizeof scale_name, "%.*s.weight_scale",
                 (int)(strlen(name) - 7), name);
    else
        snprintf(scale_name, sizeof scale_name, "%s.weight_scale", name);
    *weight_out = h3_weight_load_i8(dit->weights, dit->gpu, name, 2,
                                    weight_shape, detail, sizeof detail);
    if (!*weight_out) {
        fail(error, error_size, "%s: %s", name, detail);
        return 0;
    }
    *scale_out = h3_weight_load_f32(dit->weights, dit->gpu, scale_name, 2,
                                    scale_shape, detail, sizeof detail);
    if (!*scale_out) {
        free_tensor(weight_out);
        fail(error, error_size, "%s: %s", scale_name, detail);
        return 0;
    }
    return 1;
}

/* R52: fold the adapter into a native convrot payload.  The payload stores
 * W_true * H/sqrt(G) per 256-column group, so the delta is added in true
 * space (dequant -> BF16 add -> fused rotate+quantize back into the same
 * payload/scales pair the A8W8 kernel consumes). */
static int fold_native_convrot(h3_dit *dit, h3_gpu_tensor *int8,
                               h3_gpu_tensor *scales, const char *name,
                               uint64_t rows, uint64_t columns, char *error,
                               size_t error_size) {
    char detail[512];
    const h3_gpu_tensor *had = dit_had(dit, 256, detail, sizeof detail);
    if (!had) {
        fail(error, error_size, "%s: %s", name, detail);
        return 0;
    }
    h3_gpu_tensor *truth = h3_gpu_tensor_new_bf16(dit->gpu,
                                                  (size_t)(rows * columns));
    if (!truth) {
        fail(error, error_size, "out of memory folding %s", name);
        return 0;
    }
    int ok = h3_gpu_begin(dit->gpu) &&
             h3_gpu_dequant_convrot(dit->gpu, truth, int8, scales, had, NULL,
                                    (uint32_t)rows, (uint32_t)columns, 256) &&
             h3_gpu_submit(dit->gpu);
    if (ok)
        ok = h3_lora_apply(dit->lora, dit->gpu, truth, name, rows, columns,
                           error, error_size);
    if (ok)
        ok = h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_bf16_int8_rotated_rows(
                 dit->gpu, int8, scales, truth, (uint32_t)rows,
                 (uint32_t)rows, (uint32_t)columns, 0.999f) &&
             h3_gpu_submit(dit->gpu);
    if (!ok && error && error_size && !error[0])
        snprintf(error, error_size, "%s: native fold failed: %s", name,
                 h3_gpu_error(dit->gpu));
    h3_gpu_tensor_free(truth);
    return ok;
}

static int load_native_int8(h3_dit *dit, h3_dit_block *block,
                            const char *prefix, char *error,
                            size_t error_size) {
    char name[160];
    snprintf(name, sizeof name, "%sattn.out_proj.weight", prefix);
    if (!load_native_int8_pair(dit, &block->out_int8, &block->out_scales,
                               name, HIDDEN, INNER, error, error_size))
        return 0;
    if (dit->lora) {
        snprintf(name, sizeof name, "%sattn.out_proj.weight", prefix);
        if (!fold_native_convrot(dit, block->out_int8, block->out_scales,
                                 name, HIDDEN, INNER, error, error_size))
            return 0;
    }
    snprintf(name, sizeof name, "%smlp.fc2.weight", prefix);
    if (!load_native_int8_pair(dit, &block->fc2_int8, &block->fc2_scales,
                               name, HIDDEN, FFN, error, error_size))
        return 0;
    if (dit->lora &&
        !fold_native_convrot(dit, block->fc2_int8, block->fc2_scales, name,
                             HIDDEN, FFN, error, error_size))
        return 0;
    return 1;
}

static int load_block(h3_dit *dit, h3_dit_block *block, const char *prefix,
                      char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define LOAD2(field, suffix, rows, columns) do {                               \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf2(dit, name, rows, columns, error, error_size);            \
    if (!block->field && error[0]) return 0;                                   \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD2(qkv, "attn.qkv_proj.weight", INNER * 3, HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
    LOAD2(out, "attn.out_proj.weight", HIDDEN, INNER);
    LOAD2(fc1, "mlp.fc1.weight", FFN * 2, HIDDEN);
    LOAD2(fc2, "mlp.fc2.weight", HIDDEN, FFN);
#undef LOAD1
#undef LOAD2
    return 1;
}

static int load_block_norms(h3_dit *dit, h3_dit_block *block,
                            const char *prefix,
                            char *error, size_t error_size) {
    char name[160];
#define LOAD1(field, suffix, width) do {                                       \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = bf1(dit, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
    LOAD1(norm1, "norm1.weight", HIDDEN);
    LOAD1(norm2, "norm2.weight", HIDDEN);
    LOAD1(q_norm, "attn.q_norm.weight", HEAD_DIM);
    LOAD1(k_norm, "attn.k_norm.weight", HEAD_DIM);
#undef LOAD1
    return 1;
}

static void free_block(h3_dit_block *block) {
    free_tensor(&block->norm1);
    free_tensor(&block->norm2);
    free_tensor(&block->qkv);
    free_tensor(&block->qkv_int8);
    free_tensor(&block->qkv_scales);
    free_tensor(&block->q_norm);
    free_tensor(&block->k_norm);
    free_tensor(&block->out);
    free_tensor(&block->out_int8);
    free_tensor(&block->out_scales);
    free_tensor(&block->fc1);
    free_tensor(&block->fc2);
    free_tensor(&block->fc1_int8);
    free_tensor(&block->fc1_scales);
    free_tensor(&block->fc2_int8);
    free_tensor(&block->fc2_scales);
}

static double stream_now(void) {
    struct timespec value;
    if (clock_gettime(CLOCK_MONOTONIC, &value) != 0) return 0.0;
    return (double)value.tv_sec + (double)value.tv_nsec * 1e-9;
}

static int compare_stream_sources(const void *left, const void *right) {
    const h3_dit_stream_source *a = left;
    const h3_dit_stream_source *b = right;
    int path = strcmp(a->path, b->path);
    if (path) return path;
    if (a->file_offset < b->file_offset) return -1;
    return a->file_offset > b->file_offset;
}

static int prepare_stream_source(h3_dit *dit,
                                 h3_dit_stream_source *source,
                                 const char *name, uint64_t rows,
                                 uint64_t columns, unsigned field,
                                 char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(dit->weights, name, &header);
    if (!tensor) {
        fail(error, error_size, "required streaming weight is absent: %s",
             name);
        return 0;
    }
    if (!header || tensor->dtype != H3_DTYPE_BF16 || tensor->ndim != 2 ||
        tensor->shape[0] != rows || tensor->shape[1] != columns ||
        rows > SIZE_MAX / columns) {
        fail(error, error_size, "streaming weight has the wrong schema: %s",
             name);
        return 0;
    }
    source->path = header->path;
    source->file_offset = tensor->file_offset;
    source->elements = (size_t)(rows * columns);
    source->field = field;
    return 1;
}

static int prepare_stream_layer(h3_dit *dit, unsigned layer,
                                char *error, size_t error_size) {
    char name[160];
    h3_dit_stream_layer *stream = &dit->stream_layers[layer];
#define SOURCE(index, suffix, rows, columns, field) do {                        \
    snprintf(name, sizeof(name), "blocks.%u.%s", layer, suffix);              \
    if (!prepare_stream_source(dit, &stream->sources[index], name,             \
                               rows, columns, field, error, error_size))        \
        return 0;                                                               \
} while (0)
    SOURCE(0, "attn.qkv_proj.weight", INNER * 3, HIDDEN, STREAM_QKV);
    SOURCE(1, "attn.out_proj.weight", HIDDEN, INNER, STREAM_OUT);
    SOURCE(2, "mlp.fc1.weight", FFN * 2, HIDDEN, STREAM_FC1);
    SOURCE(3, "mlp.fc2.weight", HIDDEN, FFN, STREAM_FC2);
#undef SOURCE
    qsort(stream->sources, STREAM_MATRICES, sizeof(stream->sources[0]),
          compare_stream_sources);
    return 1;
}

static int allocate_stream_slot(h3_dit *dit, h3_dit_block *slot,
                                char *error, size_t error_size) {
    slot->qkv = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    slot->out = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * INNER);
    slot->fc1 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    slot->fc2 = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)HIDDEN * FFN);
    if (!slot->qkv || !slot->out || !slot->fc1 || !slot->fc2) {
        fail(error, error_size, "cannot allocate BF16 SSD layer slot: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static h3_gpu_tensor *stream_slot_target(h3_dit_block *slot,
                                         unsigned field) {
    if (field == STREAM_QKV) return slot->qkv;
    if (field == STREAM_OUT) return slot->out;
    if (field == STREAM_FC1) return slot->fc1;
    if (field == STREAM_FC2) return slot->fc2;
    return NULL;
}

typedef struct {
    h3_dit *dit;
    unsigned layer;
    unsigned slot;
    int ok;
    uint64_t bytes;
    double seconds;
    char error[512];
} h3_dit_stream_job;

static int read_stream_layer(h3_dit_stream_job *job) {
    h3_dit_stream_layer *layer = &job->dit->stream_layers[job->layer];
    h3_dit_block *slot = &job->dit->stream_slots[job->slot];
    double started = stream_now();
    job->ok = 1;
    job->bytes = 0;
    job->error[0] = '\0';
    for (unsigned index = 0; index < STREAM_MATRICES; index++) {
        const h3_dit_stream_source *source = &layer->sources[index];
        h3_gpu_tensor *target = stream_slot_target(slot, source->field);
        if (!target || !h3_gpu_tensor_stream_file_bf16(
                target, source->path, source->file_offset, source->elements,
                job->error, sizeof(job->error))) {
            if (!job->error[0])
                snprintf(job->error, sizeof(job->error),
                         "invalid BF16 streaming destination");
            job->ok = 0;
            break;
        }
        job->bytes += (uint64_t)source->elements * sizeof(uint16_t);
    }
    job->seconds = stream_now() - started;
    return job->ok;
}

static void *read_stream_layer_thread(void *opaque) {
    read_stream_layer(opaque);
    return NULL;
}

static int quantize_block_mlp(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->fc1_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)FFN * 2 * HIDDEN);
    block->fc1_scales = h3_gpu_tensor_new_f32(dit->gpu, FFN * 2);
    block->fc2_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * FFN);
    block->fc2_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->fc1_int8 && block->fc1_scales &&
             block->fc2_int8 && block->fc2_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc1_int8, block->fc1_scales, block->fc1,
                 FFN * 2, HIDDEN) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->fc2_int8, block->fc2_scales, block->fc2,
                 HIDDEN, FFN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT MLP weights: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_mlp) {
        free_tensor(&block->fc1);
        free_tensor(&block->fc2);
    }
    return 1;
}

static int quantize_block_qkv(h3_dit *dit, h3_dit_block *block,
                              char *error, size_t error_size) {
    block->qkv_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)INNER * 3 * HIDDEN);
    block->qkv_scales = h3_gpu_tensor_new_f32(dit->gpu, INNER * 3);
    int ok = block->qkv_int8 && block->qkv_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->qkv_int8, block->qkv_scales, block->qkv,
                 INNER * 3, HIDDEN) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size, "cannot quantize DiT QKV weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_qkv) free_tensor(&block->qkv);
    return 1;
}

static int quantize_block_attention_out(h3_dit *dit, h3_dit_block *block,
                                        char *error, size_t error_size) {
    block->out_int8 = h3_gpu_tensor_new_i8(
        dit->gpu, (size_t)HIDDEN * INNER);
    block->out_scales = h3_gpu_tensor_new_f32(dit->gpu, HIDDEN);
    int ok = block->out_int8 && block->out_scales &&
             h3_gpu_begin(dit->gpu) &&
             h3_gpu_quantize_weight_int8(
                 dit->gpu, block->out_int8, block->out_scales, block->out,
                 HIDDEN, INNER) &&
             h3_gpu_submit(dit->gpu);
    if (!ok) {
        fail(error, error_size,
             "cannot quantize DiT attention-output weight: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (!dit->keep_bf16_attention_out) free_tensor(&block->out);
    return 1;
}

static int dit_gguf_stage(h3_dit *dit, const char *engine_name,
                          const h3_gpu_tensor *act, h3_gpu_tensor *out,
                          uint32_t tokens, char *error, size_t error_size,
                          const char *label);

static int run_refiner_block(h3_dit *dit, const h3_dit_block *weight,
                             const char *tag,
                             h3_gpu_tensor *hidden, h3_gpu_tensor *norm,
                             h3_gpu_tensor *qkv, h3_gpu_tensor *query,
                             h3_gpu_tensor *key, h3_gpu_tensor *value,
                             h3_gpu_tensor *heads, h3_gpu_tensor *branch,
                             h3_gpu_tensor *fc1, h3_gpu_tensor *activated,
                             char *error, size_t error_size) {
    uint32_t rows = dit->text_rows;
    char gname[96];
    const char *npfx = (tag && tag[2] == '1') ? "token_refiner.blocks.1."
                                              : "token_refiner.blocks.0.";
    int subtap = dit->dump_active && getenv("H3_REFINE_SUBTAP") != NULL;
#define SUBTAP(t, nm) do {                                                      \
    if (subtap) { char dn[64];                                                  \
        snprintf(dn, sizeof dn, "%s_%s", tag, nm);                              \
        refine_dump(dit, (t), dn); }                                            \
} while (0)
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm1, rows,
                             HIDDEN, 1e-5f), "refiner attention norm");
    SUBTAP(norm, "norm1");
    snprintf(gname, sizeof gname, "%sattn.qkv_proj.weight", npfx);
    if (dit->gguf && h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
        if (!dit_gguf_stage(dit, gname, norm, qkv, rows, error, error_size,
                            "refiner GGUF QKV")) return 0;
    } else OP(h3_gpu_linear_bf16(dit->gpu, qkv, norm, weight->qkv, NULL, rows,
                           HIDDEN, INNER * 3), "refiner QKV");
    SUBTAP(qkv, "qkv");
    /* R41 ROOT-CAUSE FIX (2026-12-06): the token refiner's fused qkv tensor
     * is PLAIN-THIRDS layout [q|k|v] — validated by a numpy replay of
     * sd.cpp's view(0/1/2) thirds on the same GGUF weights, which
     * reproduces the oracle's refined_text at cos 0.9993 (the engine's own
     * grouped-path output diverged to cos 0.29).  The previous call used
     * the GROUPED per-head splitter (the main-DiT convention, grouped=1),
     * which permutes thirds into per-head groups — q/k/v became wrong-row
     * mixes.  Switch to the plain-thirds splitter (grouped=0; head-rmsnorm
     * kept; rope_half=0 keeps rope a no-op as before). */
    OP(h3_gpu_qkv_rope_bf16(
                             dit->gpu, query, key, value, qkv, weight->q_norm,
                             weight->k_norm, weight->q_norm, weight->q_norm,
                             rows, HEADS, HEAD_DIM, 0, 1e-5f),
       "refiner QK norm");
    SUBTAP(query, "q"); SUBTAP(key, "k"); SUBTAP(value, "v");
    OP(h3_gpu_sdpa_bf16(dit->gpu, heads, query, key, value, rows, HEADS,
                         HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
       "refiner attention");
    SUBTAP(heads, "sdpa");
    snprintf(gname, sizeof gname, "%sattn.out_proj.weight", npfx);
    if (dit->gguf && h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
        if (!dit_gguf_stage(dit, gname, heads, branch, rows, error,
                            error_size, "refiner GGUF attention output"))
            return 0;
    } else OP(h3_gpu_linear_bf16(dit->gpu, branch, heads, weight->out, NULL, rows,
                           INNER, HIDDEN), "refiner attention output");
    SUBTAP(branch, "outproj");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner attention residual");
    SUBTAP(hidden, "resid");
    OP(h3_gpu_rms_norm_bf16(dit->gpu, norm, hidden, weight->norm2, rows,
                             HIDDEN, 1e-5f), "refiner MLP norm");
    SUBTAP(norm, "norm2");
    snprintf(gname, sizeof gname, "%smlp.fc1.weight", npfx);
    if (dit->gguf && h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
        if (!dit_gguf_stage(dit, gname, norm, fc1, rows, error, error_size,
                            "refiner GGUF MLP input")) return 0;
    } else OP(h3_gpu_linear_bf16(dit->gpu, fc1, norm, weight->fc1, NULL, rows,
                           HIDDEN, FFN * 2), "refiner MLP input");
    SUBTAP(fc1, "fc1");
    OP(h3_gpu_swiglu_bf16(dit->gpu, activated, fc1, rows, FFN),
       "refiner SwiGLU");
    SUBTAP(activated, "activated");
    snprintf(gname, sizeof gname, "%smlp.fc2.weight", npfx);
    if (dit->gguf && h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
        if (!dit_gguf_stage(dit, gname, activated, branch, rows, error,
                            error_size, "refiner GGUF MLP output")) return 0;
    } else OP(h3_gpu_linear_bf16(dit->gpu, branch, activated, weight->fc2, NULL,
                           rows, FFN, HIDDEN), "refiner MLP output");
    SUBTAP(branch, "fc2");
    OP(h3_gpu_add_bf16(dit->gpu, hidden, hidden, branch, rows * HIDDEN),
       "refiner MLP residual");
    SUBTAP(hidden, "output");
#undef OP
    return 1;
}

static int refine_text(h3_dit *dit, const h3_text_embedding *text,
                       char *error, size_t error_size) {
    h3_gpu_tensor *source = h3_gpu_tensor_from_bf16(
        dit->gpu, text->values, text->tokens * TEXT_DIM);
    h3_gpu_tensor *condition_w = bf2(dit, "condition_proj.weight", HIDDEN,
                                     TEXT_DIM, error, error_size);
    h3_gpu_tensor *condition_b = bf1(dit, "condition_proj.bias", HIDDEN,
                                     error, error_size);
    h3_dit_block refiner[2];
    memset(refiner, 0, sizeof(refiner));
    h3_gpu_tensor *final_norm = NULL;
    h3_gpu_tensor *norm = NULL, *qkv = NULL, *query = NULL, *key = NULL;
    h3_gpu_tensor *value = NULL, *heads = NULL, *branch = NULL, *fc1 = NULL;
    h3_gpu_tensor *activated = NULL;
    int ok = source && condition_w && condition_b &&
        load_block(dit, &refiner[0], "token_refiner.blocks.0.",
                   error, error_size) &&
        load_block(dit, &refiner[1], "token_refiner.blocks.1.",
                   error, error_size);
    if (ok) final_norm = bf1(dit, "token_refiner.final_norm.weight", HIDDEN,
                             error, error_size);
    size_t rows = dit->text_rows;
    if (ok && final_norm) {
        dit->refined_text = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        norm = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        qkv = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER * 3);
        query = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        key = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        value = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        heads = h3_gpu_tensor_new_bf16(dit->gpu, rows * INNER);
        branch = h3_gpu_tensor_new_bf16(dit->gpu, rows * HIDDEN);
        fc1 = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN * 2);
        activated = h3_gpu_tensor_new_bf16(dit->gpu, rows * FFN);
        ok = dit->refined_text && norm && qkv && query && key && value &&
             heads && branch && fc1 && activated;
    }
    if (!ok) {
        if (!error || !*error)
            fail(error, error_size, "cannot allocate token-refiner tensors: %s",
                 h3_gpu_error(dit->gpu));
        goto cleanup;
    }
    if (ok && getenv("H3_COND_DEBUG")) {
        /* Sentinel experiment: pre-fill the condition-GEMM output with
         * bf16 0.5 (0x3F00). After the submit-forced completion, any
         * surviving 0x3F00 element proves the dispatch never wrote. */
        size_t n = (size_t)dit->text_rows * HIDDEN;
        uint16_t *sentinel = malloc(n * 2u);
        if (sentinel) {
            for (size_t i = 0; i < n; i++) sentinel[i] = 0x3F00u;
            if (h3_gpu_tensor_write_bf16(dit->refined_text, sentinel, n))
                fprintf(stderr, "CONDDBG sentinel prefill n=%zu ok\n", n);
            else
                fprintf(stderr, "CONDDBG sentinel prefill FAILED: %s\n",
                        h3_gpu_error(dit->gpu));
            free(sentinel);
        }
    }
    if (dit->dump_active && text->values) {
        int dump_suppress = h3_dump_quota_suppress(1);
        dit_dump_raw(dit, text->values,
                     (size_t)text->tokens * TEXT_DIM * 2u, "e1_text_source",
                     (uint32_t)text->tokens, TEXT_DIM, "bf16");
        (void)h3_dump_quota_suppress(dump_suppress);
    }
    ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                "begin token refinement") &&
         gpu_op(dit, h3_gpu_linear_bf16(
             dit->gpu, dit->refined_text, source, condition_w, condition_b,
             dit->text_rows, TEXT_DIM, HIDDEN), error, error_size,
             "condition projection");
    if (ok) refine_dump(dit, dit->refined_text, "e1_after_cond");
    if (ok && dit->dump_active) {
        refine_dump(dit, source, "e3_source_gpu");
        refine_dump(dit, condition_w, "e3_condition_w_gpu");
        refine_dump(dit, condition_b, "e3_condition_b_gpu");
    }
    if (ok && getenv("H3_COND_DEBUG"))
        cond_debug(dit, source, condition_w, condition_b, dit->refined_text,
                   "post_cond");
    ok = ok && run_refiner_block(dit, &refiner[0], "rb0", dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size);
    if (ok) refine_dump(dit, dit->refined_text, "e1_after_refiner0");
    ok = ok && run_refiner_block(dit, &refiner[1], "rb1", dit->refined_text, norm, qkv,
             query, key, value, heads, branch, fc1, activated,
             error, error_size);
    if (ok) refine_dump(dit, dit->refined_text, "e1_after_refiner1");
    ok = ok && gpu_op(dit, h3_gpu_rms_norm_bf16(
             dit->gpu, dit->refined_text, dit->refined_text, final_norm,
             dit->text_rows, HIDDEN, 1e-5f), error, error_size,
             "refiner final norm");
    if (ok) refine_dump(dit, dit->refined_text, "e1_after_finalnorm");
    ok = ok && gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                "submit token refinement");
cleanup:
    free_tensor(&source);
    free_tensor(&condition_w);
    free_tensor(&condition_b);
    free_block(&refiner[0]);
    free_block(&refiner[1]);
    free_tensor(&final_norm);
    free_tensor(&norm);
    free_tensor(&qkv);
    free_tensor(&query);
    free_tensor(&key);
    free_tensor(&value);
    free_tensor(&heads);
    free_tensor(&branch);
    free_tensor(&fc1);
    free_tensor(&activated);
    return ok;
}

static int prepare_rope(h3_dit *dit, char *error, size_t error_size) {
    h3_gpu_tensor *inverse_tensor = f1(dit, "rope.inv_freq", ROPE_FREQS,
                                       error, error_size);
    float inverse[ROPE_FREQS];
    if (!inverse_tensor ||
        !h3_gpu_tensor_read_f32(inverse_tensor, inverse, ROPE_FREQS)) {
        free_tensor(&inverse_tensor);
        if (!error || !*error) fail(error, error_size, "cannot read RoPE frequencies");
        return 0;
    }
    free_tensor(&inverse_tensor);
    float spatial_scale = dit->spatial_rope_scale;
    size_t count = (size_t)dit->sequence * ROPE_HALF;
    size_t reduced_count = dit->token_reduction ?
        (size_t)dit->reduced_sequence * ROPE_HALF : 0;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    float *reduced_cosines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_cosines)) : NULL;
    float *reduced_sines = reduced_count ?
        malloc(reduced_count * sizeof(*reduced_sines)) : NULL;
    if (!cosines || !sines ||
        (reduced_count && (!reduced_cosines || !reduced_sines))) {
        free(cosines);
        free(sines);
        free(reduced_cosines);
        free(reduced_sines);
        fail(error, error_size, "out of memory allocating DiT RoPE tables");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++) {
        float axes[] = {(float)dit->layout.positions[row].t,
                        (float)dit->layout.positions[row].h * spatial_scale,
                        (float)dit->layout.positions[row].w * spatial_scale};
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                cosines[index] = cosf(angle);
                sines[index] = sinf(angle);
            }
        }
    }
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        uint32_t first, second;
        token_pool_sources(dit, row, &first, &second);
        float axes[] = {
            (float)((dit->layout.positions[first].t +
                     dit->layout.positions[second].t) * 0.5),
            (float)((dit->layout.positions[first].h +
                     dit->layout.positions[second].h) * 0.5) * spatial_scale,
            (float)((dit->layout.positions[first].w +
                     dit->layout.positions[second].w) * 0.5) * spatial_scale
        };
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (uint32_t frequency = 0; frequency < ROPE_FREQS; frequency++) {
                size_t index = (size_t)row * ROPE_HALF +
                               axis * ROPE_FREQS + frequency;
                float angle = axes[axis] * inverse[frequency];
                reduced_cosines[index] = cosf(angle);
                reduced_sines[index] = sinf(angle);
            }
        }
    }
    if (h3_dump_dir() && !dit->dump_done) {
        int dump_suppress = h3_dump_quota_suppress(1);
        dit->dump_active = 1;
        dit_dump_raw(dit, cosines, count * sizeof(*cosines),
                     "b0_rope_cos_table", (uint32_t)dit->sequence, ROPE_HALF,
                     "f32");
        dit_dump_raw(dit, sines, count * sizeof(*sines),
                     "b0_rope_sin_table", (uint32_t)dit->sequence, ROPE_HALF,
                     "f32");
        dit_dump_raw(dit, dit->layout.positions,
                     (size_t)dit->sequence * sizeof(*dit->layout.positions),
                     "b0_layout_positions", (uint32_t)dit->sequence, 3,
                     "f64");
        (void)h3_dump_quota_suppress(dump_suppress);
        dit->dump_active = 0;
    }
    h3_gpu_tensor *cos_f32 = h3_gpu_tensor_from_f32(dit->gpu, cosines, count);
    h3_gpu_tensor *sin_f32 = h3_gpu_tensor_from_f32(dit->gpu, sines, count);
    h3_gpu_tensor *reduced_cos_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_cosines, reduced_count) : NULL;
    h3_gpu_tensor *reduced_sin_f32 = reduced_count ?
        h3_gpu_tensor_from_f32(dit->gpu, reduced_sines, reduced_count) : NULL;
    free(cosines);
    free(sines);
    free(reduced_cosines);
    free(reduced_sines);
    dit->rope_cos = h3_gpu_tensor_new_bf16(dit->gpu, count);
    dit->rope_sin = h3_gpu_tensor_new_bf16(dit->gpu, count);
    if (reduced_count) {
        dit->reduced_rope_cos = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
        dit->reduced_rope_sin = h3_gpu_tensor_new_bf16(
            dit->gpu, reduced_count);
    }
    int ok = cos_f32 && sin_f32 && dit->rope_cos && dit->rope_sin &&
        (!reduced_count || (reduced_cos_f32 && reduced_sin_f32 &&
                            dit->reduced_rope_cos &&
                            dit->reduced_rope_sin));
    if (ok) {
        ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                    "begin RoPE setup") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_cos, cos_f32, (uint32_t)count),
                 error, error_size, "RoPE cosine cast") &&
             gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                 dit->gpu, dit->rope_sin, sin_f32, (uint32_t)count),
                 error, error_size, "RoPE sine cast");
        if (ok && reduced_count) {
            ok = gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_cos, reduced_cos_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE cosine cast") &&
                 gpu_op(dit, h3_gpu_cast_f32_to_bf16(
                     dit->gpu, dit->reduced_rope_sin, reduced_sin_f32,
                     (uint32_t)reduced_count), error, error_size,
                     "reduced RoPE sine cast");
        }
        if (ok) ok =
             gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit RoPE setup");
    } else if (!error || !*error) {
        fail(error, error_size, "cannot allocate DiT RoPE buffers: %s",
             h3_gpu_error(dit->gpu));
    }
    free_tensor(&cos_f32);
    free_tensor(&sin_f32);
    free_tensor(&reduced_cos_f32);
    free_tensor(&reduced_sin_f32);
    return ok;
}

static int prepare_maps(h3_dit *dit, const h3_text_embedding *text,
                        char *error, size_t error_size) {
    int steps = h3_dit_schedule_steps(dit->schedule);
    dit->row_maps = calloc((size_t)steps, sizeof(*dit->row_maps));
    if (dit->token_reduction)
        dit->reduced_row_maps = calloc((size_t)steps,
                                       sizeof(*dit->reduced_row_maps));
    dit->final_audio_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_audio_maps));
    dit->final_video_maps = calloc((size_t)steps,
                                   sizeof(*dit->final_video_maps));
    uint32_t *rows = malloc((size_t)dit->sequence * sizeof(*rows));
    uint32_t *reduced = dit->token_reduction ?
        malloc((size_t)dit->reduced_sequence * sizeof(*reduced)) : NULL;
    uint32_t *audio = malloc((size_t)dit->audio_rows * sizeof(*audio));
    uint32_t *video = malloc((size_t)dit->video_rows * sizeof(*video));
    if (!dit->row_maps || !dit->final_audio_maps || !dit->final_video_maps ||
        (dit->token_reduction && (!dit->reduced_row_maps || !reduced)) ||
        !rows || !audio || !video) {
        fail(error, error_size, "out of memory allocating modulation row maps");
        free(rows); free(reduced); free(audio); free(video);
        return 0;
    }
    for (int step = 0; step < steps; step++) {
        if (!h3_dit_schedule_row_map(dit->schedule, step, &dit->layout,
                                     text->tags, text->tokens, rows,
                                     dit->sequence)) {
            fail(error, error_size, "cannot construct modulation row map");
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
        if (dit->token_reduction) {
            for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
                uint32_t first, second;
                token_pool_sources(dit, row, &first, &second);
                (void)second;
                reduced[row] = rows[first];
            }
            dit->reduced_row_maps[step] = h3_gpu_tensor_from_u32(
                dit->gpu, reduced, dit->reduced_sequence);
        }
        uint32_t audio_row = h3_dit_schedule_audio_row(dit->schedule, step);
        uint32_t video_row = h3_dit_schedule_video_row(dit->schedule, step);
        for (uint32_t index = 0; index < dit->audio_rows; index++)
            audio[index] = audio_row;
        for (uint32_t index = 0; index < dit->video_rows; index++)
            video[index] = video_row;
        dit->row_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, rows, dit->sequence);
        dit->final_audio_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_rows);
        dit->final_video_maps[step] = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_rows);
        if (!dit->row_maps[step] ||
            (dit->token_reduction && !dit->reduced_row_maps[step]) ||
            !dit->final_audio_maps[step] ||
            !dit->final_video_maps[step]) {
            fail(error, error_size, "cannot allocate modulation row maps: %s",
                 h3_gpu_error(dit->gpu));
            free(rows); free(reduced); free(audio); free(video);
            return 0;
        }
    }
    free(rows); free(reduced); free(audio); free(video);
    return 1;
}

static int prepare_projection_maps(h3_dit *dit, char *error,
                                   size_t error_size) {
    unsigned video_segments = 0, audio_segments = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        h3_segment_kind kind = dit->layout.segments[index].kind;
        if (kind == H3_SEG_COND || kind == H3_SEG_REF_IMAGE ||
            kind == H3_SEG_VIDEO)
            video_segments++;
        else if (kind != H3_SEG_TEXT)
            audio_segments++;
    }
    uint32_t *video = video_segments > 1 ?
        malloc((size_t)dit->video_total_rows * sizeof(*video)) : NULL;
    uint32_t *audio = audio_segments > 1 ?
        malloc((size_t)dit->audio_total_rows * sizeof(*audio)) : NULL;
    if ((video_segments > 1 && !video) || (audio_segments > 1 && !audio)) {
        free(video); free(audio);
        fail(error, error_size, "out of memory allocating projection maps");
        return 0;
    }
    size_t video_offset = 0, audio_offset = 0;
    for (size_t index = 0; index < dit->layout.segment_count; index++) {
        const h3_segment *segment = &dit->layout.segments[index];
        size_t rows = segment->stop - segment->start;
        if (segment->kind == H3_SEG_COND ||
            segment->kind == H3_SEG_REF_IMAGE ||
            segment->kind == H3_SEG_VIDEO) {
            for (size_t row = 0; video && row < rows; row++)
                video[video_offset + row] = (uint32_t)(segment->start + row);
            video_offset += rows;
        } else if (segment->kind != H3_SEG_TEXT) {
            for (size_t row = 0; audio && row < rows; row++)
                audio[audio_offset + row] = (uint32_t)(segment->start + row);
            audio_offset += rows;
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        free(video); free(audio);
        fail(error, error_size, "projection map rows are inconsistent");
        return 0;
    }
    if (video)
        dit->video_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, video, dit->video_total_rows);
    if (audio)
        dit->audio_projection_map = h3_gpu_tensor_from_u32(
            dit->gpu, audio, dit->audio_total_rows);
    free(video); free(audio);
    if ((video_segments > 1 && !dit->video_projection_map) ||
        (audio_segments > 1 && !dit->audio_projection_map)) {
        fail(error, error_size, "cannot allocate projection map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static int prepare_token_reduction_maps(h3_dit *dit, char *error,
                                        size_t error_size) {
    if (!dit->token_reduction) return 1;
    size_t pair_count = (size_t)dit->reduced_sequence * 2;
    uint32_t *pairs = malloc(pair_count * sizeof(*pairs));
    uint32_t *baseline_indices = malloc(
        (size_t)dit->reduced_sequence * sizeof(*baseline_indices));
    uint32_t *parents = malloc((size_t)dit->sequence * sizeof(*parents));
    if (!pairs || !baseline_indices || !parents) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size,
             "out of memory allocating token-reduction maps");
        return 0;
    }
    uint32_t baseline_row = 0;
    for (uint32_t row = 0; row < dit->reduced_sequence; row++) {
        token_pool_sources(dit, row, &pairs[(size_t)row * 2],
                           &pairs[(size_t)row * 2 + 1]);
        baseline_indices[row] =
            row >= dit->video_target_start &&
            pairs[(size_t)row * 2] != pairs[(size_t)row * 2 + 1] ?
                baseline_row++ : UINT32_MAX;
    }
    if (baseline_row != dit->token_baseline_rows) {
        free(pairs);
        free(baseline_indices);
        free(parents);
        fail(error, error_size, "token-reduction baseline map is inconsistent");
        return 0;
    }
    for (uint32_t row = 0; row < dit->sequence; row++)
        parents[row] = token_reduced_parent(dit, row);
    dit->token_pool_pairs = h3_gpu_tensor_from_u32(
        dit->gpu, pairs, pair_count);
    dit->token_baseline_indices = h3_gpu_tensor_from_u32(
        dit->gpu, baseline_indices, dit->reduced_sequence);
    dit->token_expand_parents = h3_gpu_tensor_from_u32(
        dit->gpu, parents, dit->sequence);
    free(pairs);
    free(baseline_indices);
    free(parents);
    if (!dit->token_pool_pairs || !dit->token_baseline_indices ||
        !dit->token_expand_parents) {
        fail(error, error_size,
             "cannot allocate token-reduction map tensors: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    return 1;
}

static void configure_active_blocks(h3_dit *dit, unsigned active) {
    memset(dit->block_active, 1, sizeof(dit->block_active));
    dit->active_block_count = active;
    unsigned skipped = H3_DIT_BLOCKS - active;
    for (unsigned index = 0; index < skipped; index++) {
        unsigned block = ((2 * index + 1) * H3_DIT_BLOCKS) / (2 * skipped);
        if (block == 0) block = 1;
        if (block >= H3_DIT_BLOCKS - 1) block = H3_DIT_BLOCKS - 2;
        dit->block_active[block] = 0;
    }
}

static unsigned first_active_block(const h3_dit *dit) {
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static unsigned next_active_block(const h3_dit *dit, unsigned current) {
    for (unsigned block = current + 1; block < H3_DIT_BLOCKS; block++)
        if (dit->block_active[block]) return block;
    return H3_DIT_BLOCKS;
}

static void configure_gate_ranked_blocks(h3_dit *dit) {
    const char *policy = getenv("H3_DIT_LAYER_POLICY");
    if ((policy && !strcmp(policy, "uniform")) ||
        dit->active_block_count == H3_DIT_BLOCKS) return;
    typedef struct { unsigned block; double score; } block_score;
    /* The first two and final blocks establish/close the residual stream.
     * Block 1 has a small gate but proved structurally essential in decoded
     * A/B renders, so magnitude ranking must not treat it as disposable. */
    block_score scores[H3_DIT_BLOCKS - 3];
    for (unsigned block = 2; block + 1 < H3_DIT_BLOCKS; block++) {
        double score = h3_dit_schedule_gate_score(dit->schedule, block);
        if (score < 0.0) return;
        scores[block - 2] = (block_score){block, score};
    }
    unsigned count = H3_DIT_BLOCKS - 3;
    for (unsigned left = 0; left < count; left++) {
        unsigned least = left;
        for (unsigned right = left + 1; right < count; right++)
            if (scores[right].score < scores[least].score) least = right;
        block_score temporary = scores[left];
        scores[left] = scores[least];
        scores[least] = temporary;
    }
    memset(dit->block_active, 1, sizeof(dit->block_active));
    unsigned skipped = H3_DIT_BLOCKS - dit->active_block_count;
    for (unsigned index = 0; index < skipped; index++)
        dit->block_active[scores[index].block] = 0;
    if (getenv("H3_PROFILE")) {
        fprintf(stderr, "h3: gate-ranked DiT skips");
        for (unsigned index = 0; index < skipped; index++)
            fprintf(stderr, " %u(%.4g)", scores[index].block,
                    scores[index].score);
        fputc('\n', stderr);
    }
}

static int load_core(h3_dit *dit, h3_dit_progress progress, void *opaque,
                     char *error, size_t error_size) {
    for (unsigned index = 0; index < H3_DIT_BLOCKS; index++) {
        if (!dit->block_active[index]) {
            report(progress, opaque, "load transformer core", (int)index + 1,
                   H3_DIT_BLOCKS);
            continue;
        }
        char prefix[64];
        snprintf(prefix, sizeof(prefix), "blocks.%u.", index);
        if (dit->ssd_streaming) {
            if (!load_block_norms(dit, &dit->blocks[index], prefix,
                                  error, error_size) ||
                !prepare_stream_layer(dit, index, error, error_size))
                return 0;
        } else {
            if (!load_block(dit, &dit->blocks[index], prefix,
                            error, error_size)) return 0;
            if (dit->native_int8 &&
                !load_native_int8(dit, &dit->blocks[index], prefix,
                                  error, error_size)) return 0;
            if (!dit->native_int8 && dit->int8_mlp &&
                !quantize_block_mlp(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (!dit->native_int8 && dit->int8_qkv &&
                !quantize_block_qkv(dit, &dit->blocks[index],
                                    error, error_size)) return 0;
            if (!dit->native_int8 && dit->int8_attention_out &&
                !quantize_block_attention_out(
                    dit, &dit->blocks[index], error, error_size)) return 0;
        }
        report(progress, opaque, "load transformer core", (int)index + 1,
               H3_DIT_BLOCKS);
    }
    if (dit->ssd_streaming) {
        if (!allocate_stream_slot(dit, &dit->stream_slots[0],
                                  error, error_size) ||
            !allocate_stream_slot(dit, &dit->stream_slots[1],
                                  error, error_size)) return 0;
        unsigned first = first_active_block(dit);
        if (first == H3_DIT_BLOCKS) {
            fail(error, error_size, "SSD stream has no active DiT block");
            return 0;
        }
        h3_dit_stream_job job = {
            .dit = dit, .layer = first, .slot = 0
        };
        if (!read_stream_layer(&job)) {
            fail(error, error_size, "cannot prime DiT SSD stream: %s",
                 job.error);
            return 0;
        }
        dit->stream_ready_layer = first;
        dit->stream_ready_slot = 0;
        dit->stream_bytes += job.bytes;
        dit->stream_read_seconds += job.seconds;
    }
    dit->video_patch_w = f2(dit, "video_patch_proj.weight", HIDDEN,
                            VIDEO_PATCH, error, error_size);
    dit->video_patch_b = f1(dit, "video_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->audio_patch_w = f2(dit, "audio_patch_proj.weight", HIDDEN,
                            AUDIO_CHANNELS, error, error_size);
    dit->audio_patch_b = f1(dit, "audio_patch_proj.bias", HIDDEN,
                            error, error_size);
    dit->final_norm = bf1(dit, "final_layer.norm.weight", HIDDEN,
                          error, error_size);
    dit->final_video_w = f2(dit, "final_layer.video_out.weight", VIDEO_PATCH,
                            HIDDEN, error, error_size);
    dit->final_video_b = f1(dit, "final_layer.video_out.bias", VIDEO_PATCH,
                            error, error_size);
    dit->final_audio_w = f2(dit, "final_layer.audio_out.weight", AUDIO_CHANNELS,
                            HIDDEN, error, error_size);
    dit->final_audio_b = f1(dit, "final_layer.audio_out.bias", AUDIO_CHANNELS,
                            error, error_size);
    if (dit->bf16_final && dit->final_video_w && dit->final_video_b &&
        dit->final_audio_w && dit->final_audio_b) {
        h3_gpu_tensor *source[4] = {
            dit->final_video_w, dit->final_video_b,
            dit->final_audio_w, dit->final_audio_b
        };
        size_t elements[4] = {
            (size_t)VIDEO_PATCH * HIDDEN, VIDEO_PATCH,
            (size_t)AUDIO_CHANNELS * HIDDEN, AUDIO_CHANNELS
        };
        h3_gpu_tensor *target[4] = {0};
        int ok = 1;
        for (unsigned index = 0; index < 4; index++) {
            target[index] = h3_gpu_tensor_new_bf16(dit->gpu,
                                                    elements[index]);
            if (!target[index]) ok = 0;
        }
        if (ok) ok = h3_gpu_begin(dit->gpu);
        for (unsigned index = 0; ok && index < 4; index++)
            ok = h3_gpu_cast_f32_to_bf16(dit->gpu, target[index],
                                         source[index],
                                         (uint32_t)elements[index]);
        if (ok) ok = h3_gpu_submit(dit->gpu);
        if (ok) {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(source[index]);
            dit->final_video_w = target[0];
            dit->final_video_b = target[1];
            dit->final_audio_w = target[2];
            dit->final_audio_b = target[3];
        } else {
            for (unsigned index = 0; index < 4; index++)
                h3_gpu_tensor_free(target[index]);
            fail(error, error_size, "cannot convert DiT final weights: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return dit->video_patch_w && dit->video_patch_b && dit->audio_patch_w &&
           dit->audio_patch_b && dit->final_norm && dit->final_video_w &&
           dit->final_video_b && dit->final_audio_w && dit->final_audio_b;
}

static int allocate_activations(h3_dit *dit, char *error, size_t error_size) {
    size_t sequence = dit->sequence;
    size_t audio = dit->audio_rows;
    size_t video = dit->video_rows;
    size_t audio_total = dit->audio_total_rows;
    size_t video_total = dit->video_total_rows;
    dit->activation_aliases = !getenv("H3_DISABLE_DIT_ACTIVATION_ALIAS");
    dit->fused_patch_projection =
        !getenv("H3_DISABLE_FUSED_PATCH_CAST") && !getenv("H3_SCALAR_PATCH");
    dit->fused_patch_pack = dit->fused_patch_projection &&
        !getenv("H3_DISABLE_FUSED_PATCH_PACK");
#define BF(field, elements) (dit->field = h3_gpu_tensor_new_bf16(dit->gpu, (elements)))
#define F32(field, elements) (dit->field = h3_gpu_tensor_new_f32(dit->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        F32(video_input, video_total * VIDEO_PATCH),
        F32(audio_input, audio_total * AUDIO_CHANNELS),
        BF(hidden, sequence * HIDDEN),
        BF(mod_attention, sequence * HIDDEN),
        BF(qkv, sequence * INNER * 3),
        BF(query, sequence * INNER),
        BF(key, sequence * INNER),
        BF(value, sequence * INNER),
        BF(attention_output, sequence * HIDDEN),
        F32(final_audio_inverse, audio),
        F32(final_video_inverse, video),
        BF(audio_output_bf16, audio * AUDIO_CHANNELS),
        BF(video_output_bf16, video * VIDEO_PATCH)
    };
#undef BF
#undef F32
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++) {
        if (!all[index]) {
            fail(error, error_size, "cannot allocate DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_pack) {
        dit->video_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected = h3_gpu_tensor_new_bf16(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected || !dit->audio_projected) {
            fail(error, error_size,
                 "cannot allocate packed patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->fused_patch_projection) {
        dit->video_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video_total * HIDDEN);
        dit->audio_projected_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio_total * HIDDEN);
        if (!dit->video_projected_f32 || !dit->audio_projected_f32) {
            fail(error, error_size,
                 "cannot allocate separate patch projections: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->activation_aliases) {
        dit->attention_heads = dit->qkv;
        dit->mod_mlp = dit->qkv;
        dit->mlp_output = NULL;
    } else {
        dit->attention_heads = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * INNER);
        dit->mod_mlp = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->mlp_output = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
    }
    if (!dit->attention_heads || !dit->mod_mlp ||
        (!dit->activation_aliases && !dit->mlp_output)) {
        fail(error, error_size,
             "cannot allocate DiT activation buffers: %s",
             h3_gpu_error(dit->gpu));
        return 0;
    }
    if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_input = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_input = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_input || !dit->final_video_input) {
            fail(error, error_size,
                 "cannot allocate separate final DiT slices: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final || getenv("H3_DISABLE_FUSED_FINAL_HEAD") ||
        getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        dit->final_audio_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, audio * HIDDEN);
        dit->final_video_norm = h3_gpu_tensor_new_bf16(
            dit->gpu, video * HIDDEN);
        if (!dit->final_audio_norm || !dit->final_video_norm) {
            fail(error, error_size,
                 "cannot allocate separate final DiT normalization: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (!dit->bf16_final) {
        dit->final_audio_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, audio * HIDDEN);
        dit->final_video_f32 = h3_gpu_tensor_new_f32(
            dit->gpu, video * HIDDEN);
        dit->audio_output = h3_gpu_tensor_new_f32(
            dit->gpu, audio * AUDIO_CHANNELS);
        dit->video_output = h3_gpu_tensor_new_f32(
            dit->gpu, video * VIDEO_PATCH);
        if (!dit->final_audio_f32 || !dit->final_video_f32 ||
            !dit->audio_output || !dit->video_output) {
            fail(error, error_size,
                 "cannot allocate F32 DiT final activations: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    const size_t mlp_rows = dit->packed_mlp_tile && dit->packed_mlp_tile < sequence ?
        dit->packed_mlp_tile : sequence;
    if (!dit->fused_mlp || dit->native_int8) {
        dit->fc1 = h3_gpu_tensor_new_bf16(dit->gpu, mlp_rows * FFN * 2);
    }
    if (!dit->fused_mlp || dit->nax_mlp || dit->int8_mlp ||
        dit->native_int8) {
        dit->activated = h3_gpu_tensor_new_bf16(dit->gpu, mlp_rows * FFN);
        if ((!dit->fused_mlp && !dit->fc1) || !dit->activated) {
            fail(error, error_size,
                 "cannot allocate diagnostic DiT MLP tensors: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->int8_mlp || dit->int8_qkv || dit->int8_attention_out ||
        dit->native_int8) {
        size_t padded_sequence = (sequence + 127) & ~(size_t)127;
        dit->int8_activation = h3_gpu_tensor_new_i8(
            dit->gpu, padded_sequence * FFN);
        dit->int8_activation_scales = h3_gpu_tensor_new_f32(
            dit->gpu, padded_sequence * (FFN / 1024));
        if (!dit->int8_activation || !dit->int8_activation_scales) {
            fail(error, error_size,
                 "cannot allocate int8 DiT activation arena: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->token_reduction) {
        size_t full_elements = sequence * HIDDEN;
        size_t qkv_capacity = sequence * INNER * 3;
        size_t qkv_used = (size_t)dit->reduced_sequence * INNER * 3;
        size_t baseline_elements =
            (size_t)dit->token_baseline_rows * HIDDEN;
        size_t attention_capacity = sequence * HIDDEN;
        size_t attention_used =
            (size_t)dit->reduced_sequence * HIDDEN;
        dit->token_original_in_qkv =
            qkv_used <= qkv_capacity &&
            full_elements <= qkv_capacity - qkv_used &&
            qkv_used <= UINT32_MAX &&
            full_elements <= UINT32_MAX - qkv_used;
        if (dit->token_original_in_qkv)
            dit->token_original_offset = qkv_used;
        else
            dit->token_original = h3_gpu_tensor_new_bf16(
                dit->gpu, full_elements);
        dit->token_baseline_offset = attention_used;
        if (attention_used > attention_capacity ||
            baseline_elements > attention_capacity - attention_used ||
            attention_used > UINT32_MAX ||
            baseline_elements > UINT32_MAX - attention_used ||
            (!dit->token_original_in_qkv && !dit->token_original)) {
            fail(error, error_size,
                 "cannot allocate token-reduction residual state: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    if (dit->core_reuse_interval > 1) {
        dit->core_input = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        dit->core_residual = h3_gpu_tensor_new_bf16(
            dit->gpu, sequence * HIDDEN);
        if (!dit->core_input || !dit->core_residual) {
            fail(error, error_size,
                 "cannot allocate DiT core residual cache: %s",
                 h3_gpu_error(dit->gpu));
            return 0;
        }
    }
    return 1;
}

typedef struct {
    h3_dit_progress callback;
    void *opaque;
} schedule_progress;

static void schedule_report(int completed, int total, void *opaque) {
    schedule_progress *state = opaque;
    report(state->callback, state->opaque, "precompute AdaLN", completed, total);
}

static h3_dit *load_dit(const char *weight_directory,
                        const char *shader_source_path,
                        const h3_text_embedding *text,
                        const h3_layout *layout,
                        const h3_sigma_schedule *sigmas,
                        unsigned active_blocks,
                        unsigned core_reuse_interval,
                        int token_reduction,
                        int ssd_streaming,
                        float spatial_rope_scale,
                        int use_slower_bf16_mlp,
                        int use_slower_bf16_qkv,
                        int use_slower_bf16_attention_output,
                        int use_slower_row_major_attention_output,
                        int use_slower_unfused_int8_inputs,
                        int use_slower_unfused_qkv_rope,
                        int use_slower_scalar_qkv_rms,
                        int use_slower_uncached_int8_scales,
                        int use_slower_dynamic_fc1_k,
                        int use_slower_grouped_quantizer,
                        int use_int8_row_fc2,
                        const float *condition_video_rows,
                        size_t condition_video_elements,
                        const float *condition_audio_rows,
                        size_t condition_audio_elements,
                        h3_dit_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !layout || !sigmas ||
        (ssd_streaming != 0 && ssd_streaming != 1) ||
        !isfinite(spatial_rope_scale) || spatial_rope_scale <= 0.0f ||
        active_blocks < H3_DIT_BLOCKS / 2 ||
        active_blocks > H3_DIT_BLOCKS || core_reuse_interval < 1 ||
        core_reuse_interval > 6) {
        fail(error, error_size, "invalid DiT load arguments");
        return NULL;
    }
    h3_dit *dit = calloc(1, sizeof(*dit));
    if (!dit) {
        fail(error, error_size, "out of memory creating DiT model");
        return NULL;
    }
    dit->fused_mlp = getenv("H3_DISABLE_FUSED_MLP") == NULL;
    /* The released final heads are F32, but their inputs are already BF16.
     * Converting these small weights once selects the Iris-derived tiled
     * linear and eliminates two full-width casts plus the scalar F32 kernel.
     * Keep the old path available for close-reference diagnosis. */
    dit->bf16_final = getenv("H3_DIT_F32_FINAL") == NULL;
    dit->core_reuse_interval = core_reuse_interval;
    dit->ssd_streaming = ssd_streaming;
    dit->spatial_rope_scale = spatial_rope_scale;
    configure_active_blocks(dit, active_blocks);
    if (!copy_layout(dit, layout, error, error_size) ||
        !validate_layout(dit, text, error, error_size) ||
        !configure_token_reduction(dit, token_reduction,
                                   error, error_size)) goto failed;
    /* Optional hard cap for conservative packed-window trials. This runs
     * before DiT weights, activation arena, or attention workspace. */
    const char *row_limit = getenv("H3_DIT_MAX_PACKED_ROWS");
    if (row_limit) {
        char *end = NULL;
        const unsigned long max_rows = strtoul(row_limit, &end, 10);
        if (*row_limit < '1' || *row_limit > '9' || !end || *end ||
            max_rows > UINT32_MAX) {
            fail(error, error_size, "H3_DIT_MAX_PACKED_ROWS must be a positive decimal uint32");
            goto failed;
        }
        fprintf(stderr, "[h3-dit-row-admission] packed=%u cap=%lu video=%u audio=%u text=%u image_cond=%u\n",
                dit->sequence, max_rows, dit->video_rows, dit->audio_rows,
                dit->text_rows, dit->video_condition_rows);
        if (dit->sequence > max_rows) {
            fail(error, error_size, "packed DiT rows %u exceed hard cap %lu",
                 dit->sequence, max_rows);
            goto failed;
        }
    }
    size_t wanted_video_condition =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio_condition =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video_condition ||
        condition_audio_elements != wanted_audio_condition ||
        (wanted_video_condition && !condition_video_rows) ||
        (wanted_audio_condition && !condition_audio_rows)) {
        fail(error, error_size,
             "condition row elements do not match the packed DiT layout");
        goto failed;
    }
    /* Observe only a real, single-frame FL2VA condition. It remains
       immutable and is never injected into the generated video. */
    const char *audit_condition = getenv("H3_PACKED_ANCHOR_AUDIT");
    const size_t frame_audit_n = (size_t)VIDEO_CHANNELS * dit->latent_h * dit->latent_w;
    if (audit_condition && !strcmp(audit_condition,"1") &&
        frame_audit_n && frame_audit_n <= 65536 &&
        wanted_video_condition == frame_audit_n && !wanted_audio_condition) {
        dit->audit_condition_frame = malloc(frame_audit_n*sizeof(float));
        if (!dit->audit_condition_frame ||
            !h3_dit_unpatchify_video(condition_video_rows,VIDEO_CHANNELS,1,
                    dit->latent_h,dit->latent_w,dit->audit_condition_frame,frame_audit_n)) {
            fail(error,error_size,"cannot prepare bounded anchor audit");
            goto failed;
        }
    }
    dit->sigmas = *sigmas;
    dit->weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!dit->weights) goto failed;
    dit->gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (!dit->gpu) goto failed;
    {
        const char *lora_path = getenv("H3_LORA");
        const char *probe = getenv("H3_PACKED_LORA_FC2_PROBE");
        const char *all = getenv("H3_PACKED_LORA_ALL");
        if (all && *all && probe && *probe) {
            fail(error,error_size,"choose either full packed adapter or one FC2 probe");
            goto failed;
        }
        if (all && *all) { dit->packed_lora_all=1; probe=all; }
        if (probe && *probe) {
            const char *packed = getenv("H3_GGUF_MODEL");
            if ((lora_path && *lora_path) || !packed || !*packed) {
                fail(error,error_size,"packed adapter probe requires GGUF and cannot use H3_LORA folding");
                goto failed;
            }
            dit->packed_lora_probe = h3_lora_open(probe,error,error_size);
            if (!dit->packed_lora_probe ||
                !h3_lora_has(dit->packed_lora_probe,"blocks.0.mlp.fc2.weight")) {
                fail(error,error_size,"packed adapter probe needs blocks.0.mlp.fc2.weight");
                goto failed;
            }
        }
        if (lora_path != NULL && lora_path[0] != '\0') {
            dit->lora = h3_lora_open(lora_path, error, error_size);
            if (!dit->lora) goto failed;
            /* Folded weights are rewritten on the CPU before quantization:
               transformer payloads must be RAM copies, never file mappings. */
            h3_gpu_disable_weight_mapping();
        }
    }
    /* R5b opt-in GGUF binding: scan + dispatch the GGUF and bind its
       IQ1_S weights resident on the Metal side.  Unset H3_GGUF_MODEL
       keeps the default path byte-for-byte identical; set means the GGUF
       must map cleanly or load fails hard.  Forward routing onto these
       bindings is R5c work (see docs/evidence/r5b_gguf_engine_wiring). */
    {
        const char *gguf_model = getenv("H3_GGUF_MODEL");
        if (gguf_model != NULL && gguf_model[0] != '\0') {
            char gguf_shaders[1024];
            const char *gguf_sh_env = getenv("H3_GGUF_IQ1S_SHADERS");
            if (gguf_sh_env != NULL && gguf_sh_env[0] != '\0') {
                snprintf(gguf_shaders, sizeof(gguf_shaders), "%s", gguf_sh_env);
            } else {
                const char *sl = strrchr(shader_source_path, '/');
                if (sl != NULL)
                    snprintf(gguf_shaders, sizeof(gguf_shaders), "%.*s/h3_shaders_iq1s.metal",
                             (int)(sl - shader_source_path), shader_source_path);
                else
                    snprintf(gguf_shaders, sizeof(gguf_shaders), "h3_shaders_iq1s.metal");
            }
            dit->gguf = h3_dit_gguf_scan(gguf_model, error, error_size);
            if (dit->gguf == NULL) goto failed;
            const char *gain_path = getenv("H3_PACKED_DIAG_GAINS");
            if (gain_path && *gain_path) {
                const char *taps = getenv("H3_DUMP_SAMPLER_ONLY");
                if (!taps || strcmp(taps,"1") || !dit->packed_lora_all ||
                    !h3_dit_gguf_identity_qkv(dit->gguf)) {
                    fail(error,error_size,"packed projection gains are a diagnostic-only mode");
                    goto failed;
                }
                FILE *f = fopen(gain_path,"r");
                int ok = f != NULL;
                char line[160];
                while (ok && fgets(line,sizeof line,f)) {
                    char name[96], extra;
                    float g;
                    const h3_dit_gguf_entry *v;
                    if (dit->packed_gain_count >= 12 || !strchr(line,'\n') ||
                        sscanf(line,"%95s %f %c",name,&g,&extra)!=2 ||
                        !(g>=.5f && g<=1.5f) || strncmp(name,"blocks.",7) ||
                        !(v=h3_dit_gguf_find(dit->gguf,name)) ||
                        v->disp != H3_GGUF_DISP_IQ1S_METAL || v->ggml_type != 19) {
                        ok=0;
                        break;
                    }
                    for (unsigned i=0; i<dit->packed_gain_count; i++)
                        if (!strcmp(dit->packed_gain[i].name,name)) ok=0;
                    if (!ok) break;
                    unsigned i=dit->packed_gain_count++;
                    memcpy(dit->packed_gain[i].name,name,strlen(name)+1);
                    dit->packed_gain[i].gain=g;
                }
                if (f && ferror(f)) ok=0;
                if (f) fclose(f);
                if (!ok || !dit->packed_gain_count) {
                    fail(error,error_size,"invalid packed diagnostic gain table");
                    goto failed;
                }
                fprintf(stderr,"[h3-packed-diag-gains] %u original-derived scalars; no weight changes\n",dit->packed_gain_count);
            }
            if (dit->packed_lora_all) {
                size_t matched=0;
                if (!h3_dit_gguf_identity_qkv(dit->gguf)) {
                    fail(error,error_size,"packed adapter identity-row layout required");
                    goto failed;
                }
                for (size_t j=0;j<h3_dit_gguf_entry_count(dit->gguf);++j) {
                    const h3_dit_gguf_entry *entry=h3_dit_gguf_entry_at(dit->gguf,j);
                    if (!entry || !h3_lora_has(dit->packed_lora_probe,entry->engine_name)) continue;
                    if (entry->disp!=H3_GGUF_DISP_IQ1S_METAL ||
                        !h3_lora_packed_shape(dit->packed_lora_probe,entry->engine_name,entry->rows,entry->cols)) {
                        fail(error,error_size,"unsupported packed adapter target: %s",entry->engine_name);
                        goto failed;
                    }
                    matched++;
                }
                if (!matched || matched!=h3_lora_targets(dit->packed_lora_probe)) {
                    fail(error,error_size,"packed adapter coverage incomplete: %zu/%zu",
                         matched,h3_lora_targets(dit->packed_lora_probe));
                    goto failed;
                }
                fprintf(stderr,"\n[h3-packed-lora-all] validated %zu adapter pairs on packed resident weights, identity rows\n",matched);
            }
            dit->gguf_metal = h3_gguf_metal_ctx_create(gguf_shaders, error, error_size);
            if (dit->gguf_metal == NULL) goto failed;
            if (!h3_dit_gguf_bind_iq1s_metal(dit->gguf, dit->gguf_metal,
                                             error, error_size)) goto failed;
            h3_weights_set_gguf_fallback(dit->gguf);
            fprintf(stderr,
                    "\n[H3_GGUF_MODEL] %s: %zu tensors mapped, %zu packed weights resident (%.2f GiB packed), %zu adaln-table basis rows; DiT forward routed through GGUF Metal matmul (R01)\n",
                    gguf_model,
                    h3_dit_gguf_entry_count(dit->gguf),
                    h3_dit_gguf_disposition_count(dit->gguf, H3_GGUF_DISP_IQ1S_METAL),
                    (double)h3_dit_gguf_disposition_bytes(dit->gguf, H3_GGUF_DISP_IQ1S_METAL)
                        / (1024.0 * 1024.0 * 1024.0),
                    h3_dit_gguf_disposition_count(dit->gguf, H3_GGUF_DISP_ADALN_TABLE));
        }
    }
    dit->nax_mlp = dit->fused_mlp && h3_gpu_has_nax_mlp(dit->gpu);
    dit->native_int8 = !dit->ssd_streaming && getenv("H3_NATIVE_INT8") != NULL;
    dit->int8_mlp = !dit->ssd_streaming && !dit->native_int8 && dit->fused_mlp &&
                    !use_slower_bf16_mlp &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_qkv = !dit->ssd_streaming && !dit->native_int8 &&
                    !use_slower_bf16_qkv &&
                    dit->sequence >= 128 &&
                    h3_gpu_has_int8_mlp(dit->gpu);
    dit->int8_attention_out = !dit->ssd_streaming &&
                              !use_slower_bf16_attention_output &&
                              dit->sequence >= 128 &&
                              h3_gpu_has_int8_mlp(dit->gpu);
    dit->use_slower_row_major_attention_output =
        use_slower_row_major_attention_output;
    dit->use_slower_unfused_int8_inputs =
        use_slower_unfused_int8_inputs;
    dit->use_slower_unfused_qkv_rope =
        use_slower_unfused_qkv_rope;
    dit->use_slower_scalar_qkv_rms = use_slower_scalar_qkv_rms;
    dit->use_slower_uncached_int8_scales =
        use_slower_uncached_int8_scales;
    dit->use_slower_dynamic_fc1_k = use_slower_dynamic_fc1_k;
    dit->keep_bf16_attention_out = dit->int8_attention_out &&
        (getenv("H3_INT8_KEEP_BF16_ATTENTION_OUT") ||
         getenv("H3_BENCH_INT8_ATTENTION_OUT_AB"));
    dit->keep_bf16_qkv = dit->int8_qkv &&
        (getenv("H3_INT8_KEEP_BF16_QKV") ||
         getenv("H3_BENCH_INT8_QKV_AB"));
    dit->use_slower_grouped_quantizer = use_slower_grouped_quantizer;
    dit->use_int8_row_fc2 = dit->int8_mlp && use_int8_row_fc2;
    if (dit->gguf) {
        /* R01 GGUF forward: IQ1_S matmul weights stay packed in resident
           Metal buffers and every linear site (qkv/out/fc1/fc2, refiners
           included) routes through the GGUF matmul stages in run_block /
           run_refiner_block.  The safetensors-only int8/convrot paths have
           no GGUF payloads, so they are forced off here. */
        dit->fused_mlp = 0;
        dit->native_int8 = 0;
        dit->int8_mlp = 0;
        dit->int8_qkv = 0;
        dit->int8_attention_out = 0;
        dit->use_int8_row_fc2 = 0;
        dit->nax_mlp = 0;
    }
    dit->keep_bf16_mlp = dit->int8_mlp &&
        (getenv("H3_INT8_KEEP_BF16_MLP") ||
         getenv("H3_BENCH_INT8_MLP_AB") ||
         getenv("H3_INT8_MLP_STAGE"));
    {
        const char *sol = getenv("H3_SOL_ATTN");
        dit->sol_attn_tau = sol ? (float)atof(sol) : 0.0f;
        if (sol && dit->sol_attn_tau == 0.0f) dit->sol_attn_tau = 1.3f;
        if (dit->sol_attn_tau != 0.0f && !dit->ssd_streaming &&
            dit->sequence >= 512u) {
            uint32_t nqb = (dit->sequence + 127u) / 128u;
            dit->sol_scratch_nqb = nqb;
            dit->sol_pooled = h3_gpu_tensor_new_bf16(
                dit->gpu, (size_t)3u * HEADS * nqb * HEAD_DIM);
            dit->sol_scores = h3_gpu_tensor_new_f32(
                dit->gpu, (size_t)HEADS * nqb * nqb);
            dit->sol_thresholds = h3_gpu_tensor_new_f32(
                dit->gpu, (size_t)HEADS * nqb);
            dit->sol_sel_offsets = h3_gpu_tensor_new_i8(
                dit->gpu, 4u * (size_t)HEADS * (nqb + 1u));
            dit->sol_sel_indices = h3_gpu_tensor_new_i8(
                dit->gpu, 4u * (size_t)HEADS * nqb * nqb);
            if (!dit->sol_pooled || !dit->sol_scores ||
                !dit->sol_thresholds || !dit->sol_sel_offsets ||
                !dit->sol_sel_indices) {
                fail(error, error_size,
                     "cannot allocate Sol-Attn scratch: %s",
                     h3_gpu_error(dit->gpu));
                return 0;
            }
        } else {
            dit->sol_attn_tau = 0.0f;
        }
    }
    h3_gpu_profile_set_label(dit->gpu, "H3 DiT");
    if (h3_dump_dir() && !dit->dump_done) {
        dit->dump_active = 1;
        dit->dump_all = getenv("H3_DUMP_ALL") != NULL && strcmp(getenv("H3_DUMP_ALL"), "0") != 0;
        dit->dump_step = -1;
        dit->dump_block = 0;
    }
    const char *bounded_mlp = getenv("H3_PACKED_MLP_TILE");
    if (bounded_mlp) {
        char *end = NULL;
        const unsigned long tile = strtoul(bounded_mlp, &end, 10);
        const char *bf_view = getenv("H3_PACKED_BF16_HOST_VIEW");
        const char *f32_view = getenv("H3_PACKED_F32_UPLOAD_VIEW");
        if (*bounded_mlp < '1' || *bounded_mlp > '9' || !end || *end ||
            tile < 32 || tile > 512 || !dit->gguf ||
            !bf_view || strcmp(bf_view,"1") || !f32_view || strcmp(f32_view,"1") ||
            dit->dump_active || getenv("H3_PACKED_ROW_AUDIT_DIR")) {
            fail(error,error_size,"packed MLP tile requires IQ1_S, 32..512, BF16/F32 host views and no full taps");
            goto failed;
        }
        for (unsigned block=0; block<H3_DIT_BLOCKS; ++block) {
            char name[160];
            for (unsigned stage=1; stage<=2; ++stage) {
                snprintf(name,sizeof name,"blocks.%u.mlp.fc%u.weight",block,stage);
                if (!h3_dit_gguf_stage_is_metal(dit->gguf,name)) {
                    fail(error,error_size,"packed MLP tile cannot route %s",name);
                    goto failed;
                }
            }
        }
        dit->packed_mlp_tile = (uint32_t)tile;
    }
    report(progress, progress_opaque, "refine text", 0, 1);
    if (!refine_text(dit, text, error, error_size)) goto failed;
    report(progress, progress_opaque, "refine text", 1, 1);
    schedule_progress schedule_state = {progress, progress_opaque};
    dit->schedule = h3_dit_schedule_precompute(
        dit->weights, dit->gpu, sigmas, dit->video_condition_rows != 0,
        dit->audio_condition_rows != 0, schedule_report, &schedule_state,
        error, error_size);
    if (dit->schedule) {
        configure_gate_ranked_blocks(dit);
        h3_dit_schedule_prune(dit->schedule, dit->block_active,
                              H3_DIT_BLOCKS);
    }
    if (!dit->schedule || !prepare_rope(dit, error, error_size) ||
        !prepare_maps(dit, text, error, error_size) ||
        !prepare_projection_maps(dit, error, error_size) ||
        !prepare_token_reduction_maps(dit, error, error_size) ||
        !load_core(dit, progress, progress_opaque, error, error_size) ||
        !allocate_activations(dit, error, error_size)) goto failed;
    const char *ablate = getenv("H3_PACKED_ANCHOR_ZERO_DIAG");
    const int zero_anchor = ablate && !strcmp(ablate,"1");
    float *zero_rows = NULL;
    if (zero_anchor) {
        if (!dit->gguf || !dit->audit_condition_frame ||
            wanted_video_condition > 65536 ||
            !(zero_rows = calloc(wanted_video_condition,sizeof(float)))) {
            fail(error,error_size,"zero-anchor diagnostic requires packed single-frame audit");
            goto failed;
        }
        fprintf(stderr,"[h3-packed-anchor-zero] DiT condition zeroed; %zu elements, mask and TE preserved\n",
                wanted_video_condition);
    }
    int video_written = !wanted_video_condition || h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, zero_rows ? zero_rows : condition_video_rows,
             wanted_video_condition);
    free(zero_rows);
    if (!video_written ||
        (wanted_audio_condition && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows,
             wanted_audio_condition))) {
        fail(error, error_size, "cannot write persistent DiT condition rows");
        goto failed;
    }
    h3_gpu_profile_mark(dit->gpu, "load");
    return dit;
failed:
    h3_dit_free(dit);
    return NULL;
}

h3_dit *h3_dit_load_t2va(const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    NULL, 0, NULL, 0, progress, progress_opaque,
                    error, error_size);
}

h3_dit *h3_dit_load_conditioned(
                         const char *weight_directory,
                         const char *shader_source_path,
                         const h3_text_embedding *text,
                         const h3_layout *layout,
                         const h3_sigma_schedule *sigmas,
                         unsigned active_blocks,
                         unsigned core_reuse_interval,
                         int token_reduction,
                         int ssd_streaming,
                         float spatial_rope_scale,
                         int use_slower_bf16_mlp,
                         int use_slower_bf16_qkv,
                         int use_slower_bf16_attention_output,
                         int use_slower_row_major_attention_output,
                         int use_slower_unfused_int8_inputs,
                         int use_slower_unfused_qkv_rope,
                         int use_slower_scalar_qkv_rms,
                         int use_slower_uncached_int8_scales,
                         int use_slower_dynamic_fc1_k,
                         int use_slower_grouped_quantizer,
                         int use_int8_row_fc2,
                         const float *condition_video_rows,
                         size_t condition_video_elements,
                         const float *condition_audio_rows,
                         size_t condition_audio_elements,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return load_dit(weight_directory, shader_source_path, text, layout, sigmas,
                    active_blocks, core_reuse_interval, token_reduction,
                    ssd_streaming,
                    spatial_rope_scale,
                    use_slower_bf16_mlp, use_slower_bf16_qkv,
                    use_slower_bf16_attention_output,
                    use_slower_row_major_attention_output,
                    use_slower_unfused_int8_inputs,
                    use_slower_unfused_qkv_rope,
                    use_slower_scalar_qkv_rms,
                    use_slower_uncached_int8_scales,
                    use_slower_dynamic_fc1_k,
                    use_slower_grouped_quantizer,
                    use_int8_row_fc2,
                    condition_video_rows, condition_video_elements,
                    condition_audio_rows, condition_audio_elements,
                    progress, progress_opaque, error, error_size);
}

static int enter_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_pool_bf16(
            dit->gpu, dit->attention_output, dit->hidden, 0,
            original, dit->token_original_offset, dit->attention_output,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_pool_pairs, dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN),
            error, error_size, "snapshot and pool video tokens")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int enter_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_pool_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            dit->hidden, 0, original, dit->token_original_offset,
            dit->attention_output, dit->token_baseline_offset,
            dit->token_baseline_indices, dit->token_pool_pairs,
            weight->norm1, modulation, dit->reduced_row_maps[step],
            dit->sequence, dit->reduced_sequence, dit->token_baseline_rows,
            HIDDEN, SLOTS, 0, 1, 1e-5f), error, error_size,
            "snapshot, pool, and apply attention AdaLN")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = swap;
    dit->token_reduction_active = 1;
    return 1;
}

static int leave_token_reduction(h3_dit *dit, char *error,
                                 size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    if (!gpu_op(dit, h3_gpu_token_expand_delta_bf16(
            dit->gpu, dit->mod_attention, original,
            dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, dit->sequence,
            dit->reduced_sequence, dit->token_baseline_rows, HIDDEN,
            dit->video_target_start,
            dit->token_reduction_scale), error, error_size,
            "restore full video-token grid")) return 0;
    h3_gpu_tensor *swap = dit->hidden;
    dit->hidden = dit->mod_attention;
    dit->mod_attention = swap;
    dit->token_reduction_active = 0;
    return 1;
}

static int leave_token_reduction_adaln(h3_dit *dit, unsigned block,
                                       int step, char *error,
                                       size_t error_size) {
    h3_gpu_tensor *original = dit->token_original_in_qkv ?
        dit->qkv : dit->token_original;
    h3_dit_block *weight = &dit->blocks[block];
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(
        dit->schedule, block);
    if (!gpu_op(dit, h3_gpu_token_expand_adaln_bf16(
            dit->gpu, dit->attention_output, dit->mod_attention,
            original, dit->token_original_offset, dit->hidden, dit->hidden,
            dit->token_baseline_offset, dit->token_baseline_indices,
            dit->token_expand_parents, weight->norm1, modulation,
            dit->row_maps[step], dit->sequence, dit->reduced_sequence,
            dit->token_baseline_rows, HIDDEN, dit->video_target_start,
            dit->token_reduction_scale, SLOTS, 0, 1, 1e-5f),
            error, error_size, "restore tokens and apply attention AdaLN"))
        return 0;
    h3_gpu_tensor *reduced = dit->hidden;
    dit->hidden = dit->attention_output;
    dit->attention_output = reduced;
    dit->token_reduction_active = 0;
    return 1;
}

/* Env-gated intermediate dumps for forward-level numerics bisection.
 * Everything below is dead unless H3_DUMP_DIR is set: the tap helper checks
 * dit->dump_active first and returns with no GPU work when unset. Dumps only
 * fire on step 0, block 0, and only once (dit->dump_done latch). */
static const char *h3_dump_dir(void) {
    static const char *cached;
    static int probed;
    if (!probed) {
        probed = 1;
        const char *value = getenv("H3_DUMP_DIR");
        if (value && *value) cached = value;
    }
    return cached;
}

/* Selective dump plumbing (P3-F): with H3_DUMP_TAPS set, taps outside the
 * comma-separated glob list emit only a manifest statistics row (dtype, shape,
 * min/max, NaN/Inf, RMS, FNV-1a hash of raw bytes); full tensors land only for
 * matching taps, gated by H3_DUMP_STEPS / H3_DUMP_BLOCKS. Infrastructure taps
 * (layout/rope/latents/refine chain) always dump full so a stats-only run
 * stays comparable against Golden. Byte quota (H3_DUMP_QUOTA_GB, default 30)
 * and a free-space floor (H3_DUMP_MIN_FREE_GB, default 50) prevent the
 * 2026-11-26 disk-full cascade: over quota or under floor, full writes degrade
 * to stats rows with a one-time stderr warning. Golden baselines are never
 * touched. */
static long long h3_dump_env_bytes(const char *name, long long fallback) {
    const char *value = getenv(name);
    if (!value || !*value) return fallback;
    char *end = NULL;
    double parsed = strtod(value, &end);
    if (end == value || parsed <= 0.0) return fallback;
    return (long long)(parsed * 1024.0 * 1024.0 * 1024.0);
}

static int h3_glob_match(const char *pattern, const char *name) {
    while (*pattern) {
        if (*pattern == '*') {
            pattern++;
            if (!*pattern) return 1;
            while (*name) {
                if (h3_glob_match(pattern, name)) return 1;
                name++;
            }
            return 0;
        }
        if (*pattern != *name) return 0;
        pattern++;
        name++;
    }
    return !*name;
}

static int h3_list_match(const char *patterns, const char *name) {
    const char *cursor = patterns;
    while (cursor && *cursor) {
        const char *comma = strchr(cursor, ',');
        size_t length = comma ? (size_t)(comma - cursor) : strlen(cursor);
        char item[256];
        if (length && length < sizeof(item)) {
            memcpy(item, cursor, length);
            item[length] = '\0';
            if (h3_glob_match(item, name)) return 1;
        }
        cursor = comma ? comma + 1 : cursor + strlen(cursor);
    }
    return 0;
}

static unsigned long long h3_fnv1a(const unsigned char *bytes, size_t length) {
    unsigned long long hash = 1469598103934665603ULL;
    for (size_t i = 0; i < length; i++) {
        hash ^= bytes[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

struct h3_dump_stats {
    unsigned long long hash;
    double minimum, maximum, rms;
    size_t nan_inf, elements;
};

static double h3_dump_element(const unsigned char *bytes, size_t index,
                              const char *dtype) {
    if (strcmp(dtype, "f32") == 0) {
        float value;
        memcpy(&value, bytes + index * 4u, sizeof(value));
        return (double)value;
    }
    if (strcmp(dtype, "bf16") == 0) {
        unsigned short bits;
        unsigned int wide;
        float value;
        memcpy(&bits, bytes + index * 2u, sizeof(bits));
        wide = (unsigned int)bits << 16;
        memcpy(&value, &wide, sizeof(value));
        return (double)value;
    }
    if (strcmp(dtype, "i8") == 0)
        return (double)(signed char)bytes[index];
    if (strcmp(dtype, "u32") == 0) {
        unsigned int value;
        memcpy(&value, bytes + index * 4u, sizeof(value));
        return (double)value;
    }
    if (strcmp(dtype, "f64") == 0) {
        double value;
        memcpy(&value, bytes + index * 8u, sizeof(value));
        return value;
    }
    return 0.0;
}

static int h3_dump_element_count(const char *dtype) {
    if (strcmp(dtype, "f32") == 0 || strcmp(dtype, "u32") == 0) return 4;
    if (strcmp(dtype, "bf16") == 0) return 2;
    if (strcmp(dtype, "i8") == 0) return 1;
    if (strcmp(dtype, "f64") == 0) return 8;
    return 0;
}

static int h3_dump_stats_of(const unsigned char *bytes, size_t bytes_length,
                            const char *dtype, struct h3_dump_stats *stats) {
    int element_size = h3_dump_element_count(dtype);
    stats->hash = h3_fnv1a(bytes, bytes_length);
    stats->minimum = stats->maximum = stats->rms = 0.0;
    stats->nan_inf = stats->elements = 0;
    if (!element_size) return 0;
    size_t count = bytes_length / (size_t)element_size;
    double sum_square = 0.0;
    int seen = 0;
    for (size_t i = 0; i < count; i++) {
        double value = h3_dump_element(bytes, i, dtype);
        if (!isfinite(value)) { stats->nan_inf++; continue; }
        if (!seen) { stats->minimum = stats->maximum = value; seen = 1; }
        if (value < stats->minimum) stats->minimum = value;
        if (value > stats->maximum) stats->maximum = value;
        sum_square += value * value;
    }
    stats->elements = count - stats->nan_inf;
    if (stats->elements)
        stats->rms = sqrt(sum_square / (double)stats->elements);
    return 1;
}

struct h3_dump_state {
    long long quota_bytes, floor_bytes, written_bytes;
    long long steps[8], step_ranges[8];
    unsigned step_items;
    int selective, steps_forced, quota_warned, floor_warned, quota_suppress;
    const char *taps;
};

static struct h3_dump_state *h3_dump_state_p(void) {
    static struct h3_dump_state cached;
    static int probed;
    if (!probed) {
        struct h3_dump_state fresh;
        probed = 1;
        memset(&fresh, 0, sizeof(fresh));
        const char *taps = getenv("H3_DUMP_TAPS");
        fresh.selective = taps && *taps;
        fresh.taps = fresh.selective ? taps : NULL;
        fresh.quota_bytes = h3_dump_env_bytes("H3_DUMP_QUOTA_GB", 30);
        fresh.floor_bytes = h3_dump_env_bytes("H3_DUMP_MIN_FREE_GB", 50);
        const char *steps = getenv("H3_DUMP_STEPS");
        if (steps && *steps) {
            fresh.steps_forced = 1;
            const char *cursor = steps;
            while (cursor && *cursor && fresh.step_items < 8) {
                char *end = NULL;
                fresh.steps[fresh.step_items] = strtoll(cursor, &end, 10);
                if (end == cursor) break;
                fresh.step_ranges[fresh.step_items] =
                    fresh.steps[fresh.step_items];
                cursor = end;
                if (*cursor == '-') {
                    fresh.step_ranges[fresh.step_items] =
                        strtoll(cursor + 1, &end, 10);
                    cursor = end;
                }
                fresh.step_items++;
                while (*cursor && *cursor != ',') cursor++;
                cursor++;
            }
        }
        cached = fresh;
    }
    return &cached;
}

static int h3_dump_selective_mode(void) { return h3_dump_state_p()->selective; }

static int h3_dump_quota_suppress(int suppress) {
    struct h3_dump_state *state = h3_dump_state_p();
    int previous = state->quota_suppress;
    state->quota_suppress = suppress;
    return previous;
}

static long long h3_dump_free_bytes(const char *dir) {
    struct statvfs probe;
    if (statvfs(dir, &probe) != 0) return (long long)1 << 60;
    return (long long)probe.f_bavail * (long long)probe.f_frsize;
}

static int h3_dump_blocks_allowed(const h3_dit *dit);
static int h3_dump_steps_allowed(const h3_dit *dit);

/* Policy for one tap name: 1 = write the complete tensor (quota permitting),
 * 0 = stats row only. Legacy mode (no H3_DUMP_TAPS) keeps writing everything. */
static int h3_dump_tap_allowed(const h3_dit *dit, const char *name) {
    struct h3_dump_state *state = h3_dump_state_p();
    if (!state->selective) return 1;
    if (strncmp(name, "e", 1) == 0 || strncmp(name, "step0_", 6) == 0)
        return 1;
    /* Refiner subtaps (rb0 / rb1 prefixed) emit during prep (dump_step < 0)
     * and are gated solely by H3_REFINE_SUBTAP - allow them explicitly. */
    if (strncmp(name, "rb", 2) == 0) return 1;
    if (strncmp(name, "b0_", 3) == 0 && dit->dump_step < 0) return 1;
    if (strncmp(name, "b0_", 3) != 0 && !h3_dump_steps_allowed(dit))
        return 0;
    if (!h3_dump_blocks_allowed(dit)) return 0;
    return state->taps && h3_list_match(state->taps, name);
}

static int h3_dump_blocks_allowed(const h3_dit *dit) {
    const char *blocks = getenv("H3_DUMP_BLOCKS");
    if (!blocks || !*blocks) return 1;
    const char *cursor = blocks;
    while (cursor && *cursor) {
        char *end = NULL;
        long long first = strtoll(cursor, &end, 10);
        if (end == cursor) break;
        long long last = first;
        cursor = end;
        if (*cursor == '-') {
            last = strtoll(cursor + 1, &end, 10);
            cursor = end;
        }
        if ((long long)dit->dump_block >= first &&
            (long long)dit->dump_block <= last)
            return 1;
        while (*cursor && *cursor != ',') cursor++;
        cursor++;
    }
    return 0;
}

static int h3_dump_steps_allowed(const h3_dit *dit) {
    struct h3_dump_state *state = h3_dump_state_p();
    if (dit->dump_step < 0) return 0;
    if (!state->steps_forced) return dit->dump_step == 0;
    for (unsigned i = 0; i < state->step_items; i++)
        if (dit->dump_step >= state->steps[i] &&
            dit->dump_step <= state->step_ranges[i])
            return 1;
    return 0;
}

/* Pause gate: in selective mode the drain window opens for any step/block
 * covered by the filters; each tap then decides full-vs-stats inside
 * dit_dump_raw. */
static int h3_dump_gate_open(const h3_dit *dit) {
    return h3_dump_selective_mode() && h3_dump_steps_allowed(dit) &&
           h3_dump_blocks_allowed(dit);
}

static void dit_dump_raw(h3_dit *dit, const void *values, size_t bytes,
                         const char *tag, uint32_t rows, uint32_t cols,
                         const char *dtype) {    if (!dit->dump_active || !values || !bytes) return;
    const char *name = tag;
    char prefixed[256];
    if (dit->dump_step >= 0 && strncmp(tag, "b0_", 3) == 0) {
        snprintf(prefixed, sizeof(prefixed), "b%u_s%d_%s", dit->dump_block,
                 dit->dump_step, tag + 3);
        name = prefixed;
    }
    struct h3_dump_state *state = h3_dump_state_p();
    int infrastructure = !strncmp(name, "e", 1) ||
        strncmp(name, "step0_", 6) == 0 ||
        strncmp(name, "rb", 2) == 0 ||
        (strncmp(name, "b0_", 3) == 0 && dit->dump_step < 0);
    int matches = infrastructure || h3_dump_tap_allowed(dit, name);
    int quota_ok = 1;
    if (state->selective && !infrastructure && !state->quota_suppress) {
        if (state->written_bytes + (long long)bytes > state->quota_bytes) {
            if (!state->quota_warned) {
                fprintf(stderr,
                        "h3 dump: quota %lld GiB reached at tap %s; "
                        "later full tensors fall back to stats rows\n",
                        (long long)(state->quota_bytes >> 30), name);
                state->quota_warned = 1;
            }
            quota_ok = 0;
        } else if (h3_dump_free_bytes(h3_dump_dir()) < state->floor_bytes) {
            if (!state->floor_warned) {
                fprintf(stderr,
                        "h3 dump: free space under %lld GiB floor at tap %s; "
                        "later full tensors fall back to stats rows\n",
                        (long long)(state->floor_bytes >> 30), name);
                state->floor_warned = 1;
            }
            quota_ok = 0;
        }
    } else if (!state->selective &&
               h3_dump_free_bytes(h3_dump_dir()) < state->floor_bytes) {
        static int legacy_warned;
        if (!legacy_warned) {
            legacy_warned = 1;
            fprintf(stderr, "h3 dump: free space under floor; legacy full "
                            "dump continuing\n");
        }
    }
    if (matches && quota_ok) {
        char path[1200];
        snprintf(path, sizeof(path), "%s/%s_%ux%u_%s.raw", h3_dump_dir(), name,
                 rows, cols, dtype);
        FILE *file = fopen(path, "wb");
        if (!file) {
            fprintf(stderr, "h3 dump: cannot write %s\n", path);
        } else {
            fwrite(values, 1, bytes, file);
            if (fclose(file) != 0)
                fprintf(stderr, "h3 dump: write error on %s\n", path);
            if (state->selective && !infrastructure && !state->quota_suppress)
                state->written_bytes += (long long)bytes;
        }
    }
    char manifest[1024];
    snprintf(manifest, sizeof(manifest), "%s/manifest.tsv", h3_dump_dir());
    FILE *list = fopen(manifest, "a");
    if (list) {
        if (!state->selective) {
            fprintf(list, "%s\t%u\t%u\t%s\t%zu\n", name, rows, cols, dtype,
                    bytes);
        } else {
            struct h3_dump_stats stats;
            if (h3_dump_stats_of((const unsigned char *)values, bytes, dtype,
                                 &stats))
                fprintf(list,
                        "%s\t%u\t%u\t%s\t%zu\t%llu\t%.9g\t%.9g\t%zu\t%.9g\n",
                        name, rows, cols, dtype, bytes, stats.hash,
                        stats.minimum, stats.maximum, stats.nan_inf, stats.rms);
            else
                fprintf(list, "%s\t%u\t%u\t%s\t%zu\tstats-unavailable\n",
                        name, rows, cols, dtype, bytes);
        }
        fclose(list);
    }
}

/* GPU tensors are shared-storage, so byte contents read exactly what the
 * GPU last wrote, provided the command chain is drained. Pause submits and
 * waits; resume reopens the chain the caller had begun. */
static int dit_dump_pause(h3_dit *dit) {
    if (!h3_gpu_submit(dit->gpu)) return 0;
    return 1;
}

static int dit_dump_resume(h3_dit *dit) {
    if (!h3_gpu_begin(dit->gpu)) return 0;
    return 1;
}

static void dit_dump_gpu(h3_dit *dit, const h3_gpu_tensor *tensor,
                         const char *tag, uint32_t rows, uint32_t cols) {
    if (!dit->dump_active || !tensor) return;
    static const char *names[] = {"f32", "bf16", "i8", "u32"};
    h3_gpu_dtype dtype = h3_gpu_tensor_dtype((h3_gpu_tensor *)tensor);
    if (dtype > H3_GPU_U32) return;
    size_t length = 0;
    const unsigned char *bytes =
        h3_gpu_tensor_bytes((h3_gpu_tensor *)tensor, &length);
    if (!bytes || !length) return;
    size_t elem_bytes = dtype == H3_GPU_I8 ? 1u : (dtype == H3_GPU_BF16 ? 2u : 4u);
    if (rows && cols && rows * cols * elem_bytes != length)
        fprintf(stderr, "h3 dump: shape mismatch for %s (%zu bytes)\n",
                tag, length);
    int suppress = h3_dump_quota_suppress(1);
    dit_dump_raw(dit, bytes, length, tag, rows, cols, names[dtype]);
    (void)h3_dump_quota_suppress(suppress);
}

static void refine_dump(h3_dit *dit, const h3_gpu_tensor *tensor,
                        const char *tag) {
    if (!dit->dump_active || !tensor) return;
    if (!h3_gpu_submit(dit->gpu)) return;
    size_t n = h3_gpu_tensor_elements(tensor);
    uint32_t rows = (uint32_t)dit->text_rows;
    uint32_t cols = HIDDEN;
    if (tag[0] == 'r' && tag[1] == 'b' && rows && n % rows == 0)
        cols = (uint32_t)(n / rows);
    dit_dump_gpu(dit, tensor, tag, rows, cols);
    (void)h3_gpu_begin(dit->gpu);
}

/* H3_COND_DEBUG=1: synchronous NaN audit of the condition-projection GEMM
 * operands using the engine's own tensor handles (not a raw upload). */
static void cond_debug(h3_dit *dit, const h3_gpu_tensor *input,
                       const h3_gpu_tensor *weight,
                       const h3_gpu_tensor *bias,
                       const h3_gpu_tensor *output, const char *phase) {
    static const char *tags[4] = {"source", "cond_w", "cond_b", "out"};
    const h3_gpu_tensor *tensors[4] = {input, weight, bias, output};
    (void)h3_gpu_submit(dit->gpu);
    for (int i = 0; i < 4; i++) {
        const h3_gpu_tensor *t = tensors[i];
        size_t n = t ? h3_gpu_tensor_elements(t) : 0;
        if (!n) {
            fprintf(stderr, "CONDDBG phase=%s %s missing\n", phase, tags[i]);
            continue;
        }
        uint16_t *buf = malloc(n * 2u);
        if (!buf || !h3_gpu_tensor_read_bf16(t, buf, n)) {
            fprintf(stderr, "CONDDBG phase=%s %s read_fail n=%zu err=%s\n",
                    phase, tags[i], n, h3_gpu_error(dit->gpu));
            free(buf);
            continue;
        }
        size_t nan = 0, inf = 0, sentinel = 0; double maxabs = 0;
        for (size_t j = 0; j < n; j++) {
            uint32_t u = (uint32_t)buf[j] << 16; float f;
            memcpy(&f, &u, 4);
            if (isnan(f)) nan++;
            else if (isinf(f)) inf++;
            else { double a = fabs((double)f); if (a > maxabs) maxabs = a; }
            if (buf[j] == 0x3F00u) sentinel++;
        }
        fprintf(stderr, "CONDDBG phase=%s %s n=%zu nan=%zu inf=%zu sentinel=%zu maxabs=%.4g\n",
                phase, tags[i], n, nan, inf, sentinel, maxabs);
        fflush(stderr);
        free(buf);
    }
    (void)h3_gpu_begin(dit->gpu);
}

/* R01 GGUF forward stage: drive one IQ1_S matmul site through the
   resident GGUF Metal kernel.  The engine command chain is drained so the
   bf16 activation can be read back, widened to f32, multiplied on the
   packed weight (act @ W-transpose -> f32), rounded RNE back to bf16 and
   written into the output slot, then the chain is reopened.  Correctness
   first: this host round-trip costs more than the fused kernels, and the
   ggml-metal simdgroup port is tracked as a separate milestone. */
/* Sample rows already in the packed bridge: no extra GPU drain, activation
 * or weight allocations. One selected step, four linears and three blocks. */
static int h3_capture_packed_rows(const h3_dit *dit, const char *name,
                                  const float *input, const float *base,
                                  const uint16_t *output, uint32_t tokens,
                                  uint32_t first, uint32_t tile,
                                  uint64_t in_size, uint64_t out_size) {
    const char *dir = getenv("H3_PACKED_ROW_AUDIT_DIR");
    if (!dir || !*dir) return 1;
    const char *step_text = getenv("H3_PACKED_ROW_AUDIT_STEP");
    char *end = NULL;
    long capture_step = step_text ? strtol(step_text, &end, 10) : 0;
    if (capture_step < 0 || capture_step >= dit->sigmas.steps ||
        (step_text && (step_text == end || !end || *end))) return 0;
    if (dit->dump_step != capture_step) return 1;
    const char *kinds[] = {"attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"};
    unsigned block; char stem[32];
    if (sscanf(name, "blocks.%u.%31s", &block, stem) != 2 ||
        (block != 0 && block != 25 && block != 49)) return 1;
    unsigned kind;
    for (kind=0; kind<4; kind++) {
        char expected[64];
        snprintf(expected, sizeof expected, "%s.weight", kinds[kind]);
        if (!strcmp(stem, expected)) break;
    }
    if (kind == 4) return 1;
    const uint32_t groups = kind == 0 ? 3 : 1;
    if (tokens < 8 || in_size > 16384 || out_size > 65536 ||
        out_size % groups || out_size / groups < 16) return 0;
    const uint32_t in = (uint32_t)in_size, out = (uint32_t)out_size;
    char path[1024];
    int n = snprintf(path, sizeof path, "%s/b%u_k%u.rows", dir, block, kind);
    if (n < 0 || (size_t)n >= sizeof path) return 0;
    FILE *f = fopen(path, first ? "ab" : "wbx");
    if (!f) return 0;
    const uint32_t header[] = {block,kind,tokens,in,out,groups,8};
    const uint32_t fixed_rows[] = {0,62,118,119,182,183,257,tokens-1};
    int ok = first || (fwrite("H3A1", 1, 4, f) == 4 &&
             fwrite(header, sizeof(uint32_t), 7, f) == 7);
    for (unsigned i=0; i<8 && ok; i++) {
        const uint32_t t = tokens==705 ? fixed_rows[i] : i*(tokens-1)/7;
        if (t < first || t-first >= tile) continue;
        const size_t local = t-first;
        ok = fwrite(&t, sizeof t, 1, f) == 1 &&
             fwrite(input+local*in, sizeof(float), in, f) == in;
        for (uint32_t g=0; g<groups && ok; g++) for (uint32_t j=0; j<16 && ok; j++) {
            const uint32_t k = g*(out/groups)+j*((out/groups)-1)/15;
            const size_t at = local*out+k;
            ok = fwrite(base+at, sizeof(float), 1, f) == 1 &&
                 fwrite(output+at, sizeof(uint16_t), 1, f) == 1;
        }
    }
    if (fclose(f)) ok = 0;
    return ok;
}

static int dit_gguf_stage_tile(h3_dit *dit, const char *engine_name,
                          const h3_gpu_tensor *act, h3_gpu_tensor *out,
                          uint32_t tokens, uint32_t first, uint32_t total,
                          uint32_t src_first, uint32_t src_rows,
                          uint32_t dst_first, uint32_t dst_rows,
                          int drain_before, int reopen_after,
                          h3_lora_projection *prepared, int shared_projection_input,
                          char *error, size_t error_size,
                          const char *label) {
    const h3_dit_gguf_entry *entry = h3_dit_gguf_find(dit->gguf, engine_name);
    if (!entry || entry->disp != H3_GGUF_DISP_IQ1S_METAL) {
        fail(error, error_size, "GGUF stage %s: registry entry missing",
             engine_name);
        return 0;
    }
    const h3_gguf_metal_weight *weight =
        h3_dit_gguf_metal_weight(dit->gguf, engine_name);
    if (!weight) {
        fail(error, error_size, "GGUF stage %s: metal weight not bound",
             engine_name);
        return 0;
    }
    if (!tokens || src_first > src_rows || tokens > src_rows-src_first ||
        dst_first > dst_rows || tokens > dst_rows-dst_first) {
        fail(error,error_size,"%s: invalid packed projection span",label);
        return 0;
    }
    const size_t in_count = (size_t)tokens * (size_t)entry->cols;
    const size_t out_count = (size_t)tokens * (size_t)entry->rows;
    /* The input BF16 is dead once widened. Reuse its allocation for the
       rounded output; read the completed shared Metal output directly. */
    const size_t bf16_count = in_count > out_count ? in_count : out_count;
    const char *view = getenv("H3_PACKED_BF16_HOST_VIEW");
    const int direct = view && !strcmp(view, "1");
    uint16_t *owned = direct ? NULL : malloc(bf16_count * sizeof *owned);
    uint16_t *bf16 = owned;
    const char *in_view = getenv("H3_PACKED_F32_UPLOAD_VIEW");
    const int stage_input = in_view && !strcmp(in_view, "1");
    float *act_f32 = shared_projection_input ?
        h3_gguf_metal_retarget_stage_input(dit->gguf_metal, in_count) : stage_input ?
        h3_gguf_metal_stage_input(dit->gguf_metal, in_count) :
        malloc(in_count * sizeof *act_f32);
    if ((!direct && !owned) || !act_f32) {
        fail(error, error_size, "GGUF stage %s: out of memory", label);
        free(owned);
        if (!shared_projection_input && stage_input && act_f32)
            h3_gguf_metal_release_stage_input(dit->gguf_metal);
        else if (!shared_projection_input && !stage_input) free(act_f32);
        return 0;
    }
    const int timing = dit->dump_step==0 && !strncmp(engine_name,"blocks.0.",9) &&
                       getenv("H3_PACKED_STAGE_TIMING") != NULL;
    const double stage_start=timing ? stream_now() : 0;
    int ok = 0;
    if (drain_before && !h3_gpu_submit(dit->gpu)) {
        fail(error, error_size, "%s: chain drain failed: %s", label,
             h3_gpu_error(dit->gpu));
        goto done;
    }
    const double stage_drained=timing ? stream_now() : 0;
    const uint16_t *source = direct ?
        h3_gpu_tensor_bf16_host_view(act, (size_t)src_rows*entry->cols) : owned;
    if (direct && source) source += (size_t)src_first*entry->cols;
    if (!source || (!direct && !h3_gpu_tensor_read_bf16(act, owned, in_count))) {
        fail(error, error_size, "%s: activation readback failed: %s", label,
             h3_gpu_error(dit->gpu));
        goto done;
    }
    if (direct) {
        bf16 = h3_gpu_tensor_bf16_host_view(out, (size_t)dst_rows*entry->rows);
        if (bf16) bf16 += (size_t)dst_first*entry->rows;
        if (!bf16) {
            fail(error, error_size, "%s: output BF16 view failed", label);
            goto done;
        }
        if (first == 0 && dit->dump_step == 0 && !strcmp(engine_name,"blocks.0.mlp.fc1.weight"))
            fprintf(stderr, "[h3-packed-bf16-view] sample FC1 scratch_elided=%zu "
                    "input_copy_elided=%zu output_copy_elided=%zu bytes\n",
                    bf16_count*sizeof(uint16_t),in_count*sizeof(uint16_t),
                    out_count*sizeof(uint16_t));
    }
    for (size_t index = 0; index < in_count; index++) {
        uint32_t bits = (uint32_t)source[index] << 16;
        memcpy(&act_f32[index], &bits, sizeof bits);
    }
    if (stage_input && first == 0 && dit->dump_step == 0 &&
        !strcmp(engine_name,"blocks.0.mlp.fc1.weight"))
        fprintf(stderr, "[h3-packed-f32-view] sample FC1 "
                "separate_host_alloc_elided=%zu upload_copy_elided=%zu bytes\n",
                in_count*sizeof(float), in_count*sizeof(float));
    const double stage_packed=timing ? stream_now() : 0;
    if (!h3_dit_mm_gguf(dit->gguf_metal, weight, act_f32, (int)tokens,
                        NULL, error, error_size)) {
        if (error && error_size && !error[0])
            fail(error, error_size, "%s: GGUF matmul failed", label);
        goto done;
    }
    /* Dispatch waits for completion; no next dispatch can overwrite these
       shared results before this synchronous rounding loop finishes. */
    const double stage_multiplied=timing ? stream_now() : 0;
    const float *out_f32 = h3_gguf_metal_last_output(dit->gguf_metal);
    if (!out_f32) {
        fail(error, error_size, "%s: no completed GGUF output", label);
        goto done;
    }
    if (reopen_after && !h3_gpu_begin(dit->gpu)) {
        fail(error, error_size, "%s: chain reopen failed: %s", label,
             h3_gpu_error(dit->gpu));
        goto done;
    }
    if (dit->packed_lora_probe &&
        (dit->packed_lora_all ? h3_lora_has(dit->packed_lora_probe,engine_name) :
                               strcmp(engine_name,"blocks.0.mlp.fc2.weight")==0)) {
        const int adapted = prepared ?
            h3_lora_projection_apply(prepared,engine_name,act_f32,out_f32,bf16,
                                      tokens,error,error_size) :
            h3_lora_add_activation_bf16(dit->packed_lora_probe,engine_name,act_f32,
                   out_f32,bf16,tokens,entry->rows,entry->cols,error,error_size);
        if (!adapted)
            goto done;
    } else for (size_t index = 0; index < out_count; index++) {
        uint32_t bits;
        memcpy(&bits, &out_f32[index], sizeof bits);
        bits += 0x7fffu + ((bits >> 16) & 1u);  /* RNE, kernel parity */
        bf16[index] = (uint16_t)(bits >> 16);
    }
    for (unsigned g=0; g<dit->packed_gain_count; g++) {
        if (strcmp(engine_name,dit->packed_gain[g].name)) continue;
        for (size_t index=0; index<out_count; index++) {
            uint32_t bits=(uint32_t)bf16[index]<<16;
            float value;
            memcpy(&value,&bits,sizeof value);
            value *= dit->packed_gain[g].gain;
            memcpy(&bits,&value,sizeof bits);
            bits+=0x7fffu+((bits>>16)&1u);
            bf16[index]=(uint16_t)(bits>>16);
        }
        break;
    }
    if (!h3_capture_packed_rows(dit, engine_name, act_f32, out_f32, bf16,
                                total, first, tokens, entry->cols, entry->rows)) {
        fail(error, error_size, "packed audit write failed for %s", engine_name);
        goto done;
    }
    if (!direct && !h3_gpu_tensor_write_bf16(out, bf16, out_count)) {
        fail(error, error_size, "%s: output write failed: %s", label,
             h3_gpu_error(dit->gpu));
        goto done;
    }
    if (timing) {
        const h3_gguf_metal_dispatch_time t=h3_gguf_metal_last_dispatch_time(dit->gguf_metal);
        fprintf(stderr,"[h3-packed-stage-timing] %s first=%u tokens=%u drain=%.8f pack=%.8f mm=%.8f setup=%.8f wait=%.8f device=%.8f valid=%d post=%.8f\n",
                engine_name,first,tokens,stage_drained-stage_start,stage_packed-stage_drained,
                stage_multiplied-stage_packed,t.setup_s,t.wait_s,t.device_s,t.device_valid,
                stream_now()-stage_multiplied);
    }
    ok = 1;
done:
    free(owned);
    if (!shared_projection_input) {
        if (stage_input) h3_gguf_metal_release_stage_input(dit->gguf_metal);
        else free(act_f32);
    }
    return ok;
}

/* Keep temporary packed GEMM input/output below a token-row budget. BF16
 * activations stay in their existing shared tensors; only disjoint row spans
 * are produced, and the GPU producer/consumer chain brackets all tiles. */
static int dit_gguf_stage(h3_dit *dit, const char *engine_name,
                         const h3_gpu_tensor *act, h3_gpu_tensor *out,
                         uint32_t tokens, char *error, size_t error_size,
                         const char *label) {
    if (!tokens) return 0;
    const char *tile_text = getenv("H3_PACKED_TOKEN_TILE");
    uint32_t tile = tokens;
    if (tile_text && *tile_text) {
        char *end;
        const unsigned long n = strtoul(tile_text, &end, 10);
        const char *view = getenv("H3_PACKED_BF16_HOST_VIEW");
        if (*end || n < 32 || n > 16384 || !view || strcmp(view,"1")) {
            fail(error, error_size, "packed token tile needs 32..16384 and the BF16 host view");
            return 0;
        }
        if (tile > n) tile = (uint32_t)n;
        if (dit->dump_step == 0 && !strcmp(engine_name,"blocks.0.mlp.fc1.weight"))
            fprintf(stderr, "[h3-packed-token-tile] FC1 total=%u tile=%u "
                    "max_base_output=%zu full_base_output=%zu bytes\n", tokens,
                    tile, (size_t)tile*FFN*2*sizeof(float),
                    (size_t)tokens*FFN*2*sizeof(float));
    }
    h3_lora_projection *prepared = NULL;
    const char *reuse = getenv("H3_PACKED_LORA_STAGE_REUSE");
    if (tile < tokens && reuse && !strcmp(reuse,"1") &&
        dit->packed_lora_probe &&
        (dit->packed_lora_all ? h3_lora_has(dit->packed_lora_probe,engine_name) :
                                !strcmp(engine_name,"blocks.0.mlp.fc2.weight"))) {
        const h3_dit_gguf_entry *entry = h3_dit_gguf_find(dit->gguf,engine_name);
        if (!entry || entry->disp != H3_GGUF_DISP_IQ1S_METAL) {
            fail(error,error_size,"%s: packed adapter registry entry missing",engine_name);
            return 0;
        }
        prepared = h3_lora_projection_open(dit->packed_lora_probe,engine_name,
                                 entry->rows,entry->cols,error,error_size);
        if (!prepared) return 0;
        if (dit->dump_step == 0 && !strcmp(engine_name,"blocks.0.mlp.fc1.weight"))
            fprintf(stderr,"[h3-packed-lora-reuse] FC1 loads=1 previous=%u tokens=%u tile=%u\n",
                    1+(tokens-1)/tile,tokens,tile);
    }
    const char *in_view = getenv("H3_PACKED_F32_UPLOAD_VIEW");
    const char *reuse_in = getenv("H3_PACKED_F32_STAGE_REUSE");
    const int shared_input = tile < tokens && reuse_in && !strcmp(reuse_in,"1")
                                             && in_view && !strcmp(in_view,"1");
    if (shared_input) {
        const h3_dit_gguf_entry *entry = h3_dit_gguf_find(dit->gguf,engine_name);
        if (!entry || entry->disp != H3_GGUF_DISP_IQ1S_METAL ||
            entry->cols > SIZE_MAX/tile/sizeof(float) ||
            !h3_gguf_metal_stage_input(dit->gguf_metal,(size_t)tile*entry->cols)) {
            fail(error,error_size,"%s: cannot stage projection F32 input",label);
            h3_lora_projection_free(prepared);
            return 0;
        }
        if (dit->dump_step == 0 && !strcmp(engine_name,"blocks.0.mlp.fc1.weight"))
            fprintf(stderr,"[h3-packed-f32-stage-reuse] FC1 allocations=1 previous=%u capacity_bytes=%zu\n",
                    1+(tokens-1)/tile,(size_t)tile*entry->cols*sizeof(float));
    }
    int ok = 1;
    for (uint32_t first = 0; first < tokens;) {
        const uint32_t n = tokens-first < tile ? tokens-first : tile;
        if (!dit_gguf_stage_tile(dit, engine_name, act, out, n, first, tokens,
                                  first, tokens, first, tokens,
                                  first == 0, first+n == tokens,
                                  prepared, shared_input, error, error_size, label)) {
            ok = 0;
            break;
        }
        first += n;
    }
    if (shared_input) h3_gguf_metal_release_stage_input(dit->gguf_metal);
    h3_lora_projection_free(prepared);
    return ok;
}

/* FC1 and SwiGLU write only per-token intermediates, so their two
 * BF16 buffers can be reused once the matching FC2 span has completed. */
static int dit_gguf_mlp_bounded(h3_dit *dit, unsigned block, uint32_t rows,
                                h3_gpu_tensor *output,
                                char *error, size_t error_size) {
    const uint32_t tile = dit->packed_mlp_tile < rows ? dit->packed_mlp_tile : rows;
    char name[2][160];
    h3_lora_projection *lora[2] = {NULL,NULL};
    int ok = 0, staged = 0;
    if (!tile) return 0;
    for (unsigned s=0; s<2; ++s) {
        snprintf(name[s],sizeof name[s],"blocks.%u.mlp.fc%u.weight",block,s+1);
        if (dit->packed_lora_probe && h3_lora_has(dit->packed_lora_probe,name[s]) &&
            (dit->packed_lora_all || (!block && s==1))) {
            lora[s] = h3_lora_projection_open(dit->packed_lora_probe,name[s],
                         s ? HIDDEN : FFN*2, s ? FFN : HIDDEN,error,error_size);
            if (!lora[s]) goto done;
        }
    }
    const size_t max_cols = FFN > HIDDEN ? FFN : HIDDEN;
    if (!h3_gguf_metal_stage_input(dit->gguf_metal,(size_t)tile*max_cols)) {
        fail(error,error_size,"packed MLP cannot allocate shared projection tile");
        goto done;
    }
    staged = 1;
    if (!block && !dit->dump_step)
        fprintf(stderr,"[h3-packed-mlp-tile] rows=%u tile=%u bf16_tmp=%zu untiled=%zu bytes\n",
                rows,tile,(size_t)tile*FFN*6,(size_t)rows*FFN*6);
    for (uint32_t first=0; first<rows;) {
        const uint32_t n = rows-first < tile ? rows-first : tile;
        if (!dit_gguf_stage_tile(dit,name[0],dit->mod_mlp,dit->fc1,n,first,rows,
                                  first,rows,0,tile,first==0,1,lora[0],1,
                                  error,error_size,"packed MLP tiled FC1") ||
            !gpu_op(dit,h3_gpu_swiglu_bf16(dit->gpu,dit->activated,dit->fc1,n,FFN),
                    error,error_size,"packed MLP tiled SwiGLU") ||
            !dit_gguf_stage_tile(dit,name[1],dit->activated,output,n,first,rows,
                                  0,tile,first,rows,1,first+n==rows,lora[1],1,
                                  error,error_size,"packed MLP tiled FC2")) goto done;
        first += n;
    }
    ok = 1;
done:
    if (staged) h3_gguf_metal_release_stage_input(dit->gguf_metal);
    for (unsigned s=0; s<2; ++s) h3_lora_projection_free(lora[s]);
    return ok;
}

/* Same-input A/B on the first diagnostic block at a small canvas.
 * The legacy residual still receives the legacy result. */
static int dit_compare_packed_mlp(h3_dit *dit, unsigned block, uint32_t rows,
                                  h3_gpu_tensor *reference,
                                  char *error, size_t error_size) {
    const char *bf_view = getenv("H3_PACKED_BF16_HOST_VIEW");
    const char *f32_view = getenv("H3_PACKED_F32_UPLOAD_VIEW");
    if (!dit->gguf || dit->packed_mlp_tile || rows > 2048 ||
        !bf_view || strcmp(bf_view,"1") || !f32_view || strcmp(f32_view,"1") ||
        dit->dump_active || getenv("H3_PACKED_ROW_AUDIT_DIR")) {
        fail(error,error_size,"packed MLP A/B requires stock packed input, no dumps and <=2048 rows");
        return 0;
    }
    const size_t count = (size_t)rows*HIDDEN;
    h3_gpu_tensor *gold_fc1 = dit->fc1, *gold_act = dit->activated;
    h3_gpu_tensor *y = h3_gpu_tensor_new_bf16(dit->gpu,count);
    h3_gpu_tensor *x1 = h3_gpu_tensor_new_bf16(dit->gpu,192u*FFN*2);
    h3_gpu_tensor *x2 = h3_gpu_tensor_new_bf16(dit->gpu,192u*FFN);
    int ok = 0;
    if (!y || !x1 || !x2) {
        fail(error,error_size,"packed MLP A/B scratch could not be allocated");
        goto done;
    }
    dit->fc1=x1; dit->activated=x2; dit->packed_mlp_tile=192;
    ok = dit_gguf_mlp_bounded(dit,block,rows,y,error,error_size) &&
         gpu_op(dit,h3_gpu_submit(dit->gpu),error,error_size,"submit packed MLP A/B");
    dit->fc1=gold_fc1; dit->activated=gold_act; dit->packed_mlp_tile=0;
    if (!ok) goto done;
    const uint16_t *a = h3_gpu_tensor_bf16_host_view(reference,count);
    const uint16_t *b = h3_gpu_tensor_bf16_host_view(y,count);
    if (!a || !b) {
        fail(error,error_size,"packed MLP A/B output view missing");
        ok=0;
        goto done;
    }
    size_t mismatches=0;
    double err2=0, ref2=0, max_abs=0;
    for (size_t i=0;i<count;++i) {
        uint32_t ab=(uint32_t)a[i]<<16, bb=(uint32_t)b[i]<<16;
        float av,bv;
        memcpy(&av,&ab,sizeof av); memcpy(&bv,&bb,sizeof bv);
        if (!isfinite(av) || !isfinite(bv)) {
            fail(error,error_size,"packed MLP A/B nonfinite output");
            ok=0;
            goto done;
        }
        double d=(double)av-bv;
        err2+=d*d; ref2+=(double)av*av;
        if (fabs(d)>max_abs) max_abs=fabs(d);
        mismatches+=a[i]!=b[i];
    }
    fprintf(stderr,"[h3-packed-mlp-ab] count=%zu mismatches=%zu rel_l2=%.9g max_abs=%.9g\n",
            count,mismatches,sqrt(err2/fmax(ref2,1e-30)),max_abs);
    ok=gpu_op(dit,h3_gpu_begin(dit->gpu),error,error_size,"begin after packed MLP A/B");
done:
    h3_gpu_tensor_free(y); h3_gpu_tensor_free(x1); h3_gpu_tensor_free(x2);
    return ok;
}

/* Diagnostic only: synchronize at real block boundaries so allocator
 * measurements refer to work already executed rather than enqueued. */
static void block_resource_log(const char *stage, uint32_t rows) {
#if defined(__APPLE__)
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  (task_info_t)&info, &count) == KERN_SUCCESS)
        fprintf(stderr, "[h3-packed-block-probe] stage=%s rows=%u rss=%llu footprint=%llu\n",
                stage, rows, (unsigned long long)info.resident_size,
                (unsigned long long)info.phys_footprint);
#else
    (void)stage; (void)rows;
#endif
}
static int run_block(h3_dit *dit, unsigned index, int step,
                     h3_dit_block *weight,
                     int attention_adaln_ready,
                     int attention_input_quantized,
                     int fuse_next_attention, unsigned next_index,
                     int *next_attention_adaln_ready,
                     int *next_attention_input_quantized,
                     char *error, size_t error_size) {
    const h3_gpu_tensor *modulation = h3_dit_schedule_block(dit->schedule,
                                                            index);
    h3_gpu_tensor *row_map = dit->token_reduction_active ?
        dit->reduced_row_maps[step] : dit->row_maps[step];
    h3_gpu_tensor *rope_cos = dit->token_reduction_active ?
        dit->reduced_rope_cos : dit->rope_cos;
    h3_gpu_tensor *rope_sin = dit->token_reduction_active ?
        dit->reduced_rope_sin : dit->rope_sin;
    uint32_t rows = dit->token_reduction_active ?
        dit->reduced_sequence : dit->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    const int first_probe = dit->gguf && !index && !step &&
        getenv("H3_PACKED_BLOCK_PROBE") != NULL;
#define BLOCK_MARK(label) do {                                                   \
    if (first_probe) {                                                          \
        OP(h3_gpu_submit(dit->gpu), "submit " label " probe");                  \
        block_resource_log(label, rows);                                        \
        OP(h3_gpu_begin(dit->gpu), "begin after " label " probe");             \
    }                                                                           \
} while (0)
    BLOCK_MARK("input");
    dit->dump_block = index;
    dit->dump_step = step;
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->hidden, "b0_hidden_in", rows, HIDDEN);
            dit_dump_gpu(dit, row_map, "b0_row_map", rows, 1);
            if (dit->dump_all || step == 0) {
                dit_dump_gpu(dit, modulation, "b0_adaln_mod_table", 0,
                             SLOTS * HIDDEN);
            }
            if (!dit->dump_all || step == 0) {
                dit_dump_gpu(dit, rope_cos, "b0_rope_cos_bf16", rows, ROPE_HALF);
                dit_dump_gpu(dit, rope_sin, "b0_rope_sin_bf16", rows, ROPE_HALF);
                dit_dump_gpu(dit, weight->norm1, "b0_norm1_w", 1, HIDDEN);
                dit_dump_gpu(dit, weight->q_norm, "b0_q_norm_w", 1, HEAD_DIM);
                dit_dump_gpu(dit, weight->k_norm, "b0_k_norm_w", 1, HEAD_DIM);
                dit_dump_gpu(dit, weight->norm2, "b0_norm2_w", 1, HIDDEN);
            }
            if (index == 0 && (!dit->dump_all || step == 0)) {
                dit_dump_gpu(dit, weight->qkv, "b0_qkv_w", 0, HIDDEN);
                dit_dump_gpu(dit, weight->out, "b0_out_w", 0, INNER);
                dit_dump_gpu(dit, weight->fc1, "b0_fc1_w", 0, HIDDEN);
                dit_dump_gpu(dit, weight->fc2, "b0_fc2_w", 0, FFN);
            }
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at b0 input\n");
        } else
            fprintf(stderr, "h3 dump: pause failed at b0 input\n");
    }
    if (!attention_adaln_ready)
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->mod_attention, dit->hidden,
            weight->norm1, modulation, row_map, rows, HIDDEN, SLOTS,
            0, 1, 1e-5f), "DiT attention AdaLN");
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->mod_attention, "b0_attn_adaln_out",
                         rows, HIDDEN);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at attn adaln\n");
        }
    }
    if (dit->gguf) {
        char gname[160];
        snprintf(gname, sizeof gname,
                 "blocks.%u.attn.qkv_proj.weight", index);
        /* R51 mixed-type routing: packed Metal kernel only when the GGUF
         * stores this tensor as IQ1_S; F16/BF16 folds widened through the
         * weight store use the normal linear (weight->qkv is resident). */
        if (h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
            if (!dit_gguf_stage(dit, gname, dit->mod_attention, dit->qkv,
                                rows, error, error_size, "DiT GGUF QKV"))
                return 0;
        } else {
            OP(h3_gpu_linear_bf16(dit->gpu, dit->qkv, dit->mod_attention,
                                  weight->qkv, NULL, rows, HIDDEN,
                                  3u * INNER),
               "DiT bf16 QKV projection");
        }
        /* R41 ROOT-CAUSE FIX #2 (2026-12-06): the GGUF's fused qkv tensors are
         * PLAIN-THIRDS [q|k|v] layout (same convention as sd.cpp's
         * view(0/1/2)), validated twice by controlled replay against the
         * oracle on the same weights: the token refiner (refined_text
         * cos 0.29 -> 0.9992 after fix #1) and the MAIN DiT blocks (a numpy
         * replay of sd.cpp's block-0 attention with plain-thirds + the
         * engine's own adaln/rope reproduces the oracle's block0_attn_out
         * at cos 0.987, while the engine's grouped-reader output sat at
         * cos 0.186).  The previous grouped per-head reader permuted the
         * thirds into per-head groups in all 50 blocks.  The r06-era
         * "identity beats gather" verdict compared two WRONG pairings
         * (grouped reader x {identity, gathered} rows) and never tried the
         * plain-thirds reader. */
        OP(h3_gpu_qkv_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f),
           "DiT GGUF QKV norm/RoPE");
    } else if (dit->int8_qkv && !getenv("H3_DISABLE_INT8_QKV")) {
        OP(h3_gpu_grouped_qkv_linear_rope_int8(
            dit->gpu, dit->query, dit->key, dit->value,
            dit->int8_activation, dit->int8_activation_scales,
            dit->mod_attention, weight->qkv_int8, weight->qkv_scales,
            weight->q_norm, weight->k_norm, rope_cos, rope_sin,
            rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF, 1e-5f,
            attention_input_quantized,
            dit->use_slower_unfused_qkv_rope,
            dit->use_slower_scalar_qkv_rms,
            dit->use_slower_uncached_int8_scales),
           "DiT int8 QKV projection/norm/RoPE");
    } else {
        OP(h3_gpu_grouped_qkv_linear_rope_bf16(
            dit->gpu, dit->query, dit->key, dit->value, dit->qkv,
            dit->mod_attention, weight->qkv, weight->q_norm, weight->k_norm,
            rope_cos, rope_sin, rows, HIDDEN, HEADS, HEAD_DIM, ROPE_HALF,
            1e-5f), "DiT QKV projection/norm/RoPE");
    }
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->qkv, "b0_qkv_pre_norm", rows, 3u * INNER);
            dit_dump_gpu(dit, dit->query, "b0_q_post_qknorm_rope",
                         rows, INNER);
            dit_dump_gpu(dit, dit->key, "b0_k_post_qknorm_rope", rows, INNER);
            dit_dump_gpu(dit, dit->value, "b0_v_after_qkv", rows, INNER);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at qkv taps\n");
        }
    }
    BLOCK_MARK("qkv");
    int int8_attention_output = dit->int8_attention_out &&
        !getenv("H3_DISABLE_INT8_ATTENTION_OUT");
    int head_major_attention_output = int8_attention_output &&
        !dit->use_slower_row_major_attention_output &&
        !dit->use_slower_uncached_int8_scales &&
        !getenv("H3_DISABLE_HEAD_MAJOR_ATTENTION_OUTPUT");
    const char *tile_env = dit->gguf ? getenv("H3_DIT_EXACT_SDPA_TILE") : NULL;
    unsigned long query_tile = 0;
    if (tile_env) {
        char *end = NULL;
        query_tile = strtoul(tile_env, &end, 10);
        if (*tile_env < '1' || *tile_env > '9' || !end || *end ||
            query_tile > 2048) {
            fail(error, error_size, "H3_DIT_EXACT_SDPA_TILE must be 1..2048");
            return 0;
        }
        if (head_major_attention_output || dit->sol_attn_tau != 0.0f) {
            fail(error, error_size, "bounded exact SDPA requires row-major non-Sol attention");
            return 0;
        }
    }
    if (query_tile) {
        if (!index && !step)
            fprintf(stderr, "[h3-bounded-exact-sdpa] Q tile=%lu K/V=%u staging=%zu bytes\n",
                    query_tile, rows, (size_t)query_tile * INNER * 4u);
        OP(h3_gpu_sdpa_bf16_bounded(dit->gpu, dit->attention_heads,
            dit->query, dit->key, dit->value, rows, HEADS, HEAD_DIM,
            1.0f / sqrtf((float)HEAD_DIM), (uint32_t)query_tile),
            "DiT bounded exact attention");
    } else if (head_major_attention_output)
        OP(h3_gpu_sdpa_bf16_head_major_output(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT head-major full attention");
    else if (dit->sol_attn_tau != 0.0f && dit->sol_scratch_nqb &&
             !dit->token_reduction_active && rows == dit->sequence &&
             index >= 2u) {
        if (!getenv("H3_SOL_ZERO_OUT"))
            OP(h3_gpu_sol_sdpa_bf16(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM), 128u,
            dit->video_target_start, dit->video_target_start + dit->video_rows,
            dit->sol_attn_tau, dit->sol_pooled, dit->sol_scores,
            dit->sol_thresholds, dit->sol_sel_offsets,
            dit->sol_sel_indices),
           "DiT Sol-Attn block-sparse attention");
        else
            OP(h3_gpu_zero_bf16(dit->gpu, dit->attention_heads, rows, INNER),
               "DiT Sol-Attn zero-out probe");
    } else
        OP(h3_gpu_sdpa_bf16(
            dit->gpu, dit->attention_heads, dit->query, dit->key, dit->value,
            rows, HEADS, HEAD_DIM, 1.0f / sqrtf((float)HEAD_DIM)),
           "DiT full attention");
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->attention_heads, "b0_attention_out",
                         rows, INNER);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at attn out\n");
        }
    }
    {
        static const char *dump_dir = NULL;
        static int dump_done = 0;
        if (!dump_done) {
            if (!dump_dir) dump_dir = getenv("H3_DUMP_DIR");
            if (dump_dir && *dump_dir && index == 2u) {
                dump_done = 1;
                if (!h3_gpu_submit(dit->gpu) || !h3_gpu_begin(dit->gpu)) {
                    fprintf(stderr, "h3 dump: sol dump submit/begin failed\n");
                } else {
                    static const char *names[9] = {"q", "k", "v", "heads",
                        "pooled", "scores", "thresholds", "sel_offsets",
                        "sel_indices"};
                    h3_gpu_tensor *tensors[9] = {dit->query, dit->key,
                        dit->value, dit->attention_heads, dit->sol_pooled,
                        dit->sol_scores, dit->sol_thresholds,
                        dit->sol_sel_offsets, dit->sol_sel_indices};
                    for (int d = 0; d < 9; d++) {
                        size_t len = 0;
                        const unsigned char *bytes =
                            h3_gpu_tensor_bytes(tensors[d], &len);
                        if (!bytes || !len) continue;
                        char path[512];
                        snprintf(path, sizeof(path), "%s/%s.bin", dump_dir,
                                 names[d]);
                        FILE *f = fopen(path, "wb");
                        if (f) {
                            fwrite(bytes, 1, len, f);
                            fclose(f);
                        }
                    }
                    fprintf(stderr, "h3: sol dump complete rows=%u\n", rows);
                }
            }
        }
    }
    BLOCK_MARK("sdpa");
    if (int8_attention_output) {
        if (head_major_attention_output)
            OP(h3_gpu_linear_int8_head_major_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, HEADS, HEAD_DIM,
                HIDDEN), "DiT head-major int8 attention output");
        else
            OP(h3_gpu_linear_int8_bf16(
                dit->gpu, dit->attention_output, dit->int8_activation,
                dit->int8_activation_scales, dit->attention_heads,
                weight->out_int8, weight->out_scales, rows, INNER, HIDDEN,
                dit->use_slower_uncached_int8_scales),
               "DiT int8 attention output");
    } else if (dit->gguf) {
        /* R51 mixed-type routing: packed Metal kernel only for IQ1_S-stored
         * tensors; F16/BF16 folds widen through the weight store and use
         * the normal linear (weight->out is resident). */
        char gname[160];
        snprintf(gname, sizeof gname, "blocks.%u.attn.out_proj.weight",
                 index);
        if (!h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
            OP(h3_gpu_linear_bf16(dit->gpu, dit->attention_output,
                dit->attention_heads, weight->out, NULL, rows, INNER,
                HIDDEN), "DiT bf16 attention output");
        } else if (!dit_gguf_stage(dit, gname, dit->attention_heads,
                            dit->attention_output, rows, error, error_size,
                            "DiT GGUF attention output"))
            return 0;
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->attention_output,
            dit->attention_heads, weight->out, NULL, rows, INNER, HIDDEN),
           "DiT attention output");
    }
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->attention_output, "b0_out_proj_out",
                         dit->ssd_streaming ? rows + 1u : rows, HIDDEN);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at out proj\n");
        }
    }
    BLOCK_MARK("out_proj");
    int fused_int8_mlp_input = dit->int8_mlp &&
        !dit->use_slower_unfused_int8_inputs &&
        !getenv("H3_DISABLE_FUSED_INT8_MLP_INPUT") &&
        !getenv("H3_INT8_MLP_STAGE");
    if (fused_int8_mlp_input) {
        uint32_t padded_rows = (rows + 127u) & ~127u;
        OP(h3_gpu_gate_adaln_quantize_int8(
            dit->gpu, dit->hidden, dit->int8_activation,
            dit->int8_activation_scales, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map, rows, padded_rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate, MLP AdaLN and int8 quantization");
    } else if (!getenv("H3_DISABLE_FUSED_GATE_ADALN")) {
        OP(h3_gpu_gate_adaln_bf16(
            dit->gpu, dit->hidden, dit->mod_mlp, dit->hidden,
            dit->attention_output, weight->norm2, modulation, modulation,
            row_map,
            rows, HIDDEN, SLOTS, 2, 3, 4, 1e-5f),
           "DiT fused attention gate and MLP AdaLN");
    } else {
        OP(h3_gpu_gate_bf16(dit->gpu, dit->hidden, dit->hidden,
            dit->attention_output, modulation, row_map, rows, HIDDEN,
            SLOTS, 2), "DiT attention gate");
        OP(h3_gpu_adaln_bf16(
            dit->gpu, dit->mod_mlp, dit->hidden, weight->norm2,
            modulation, row_map, rows, HIDDEN, SLOTS, 3, 4, 1e-5f),
           "DiT MLP AdaLN");
    }
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->hidden, "b0_post_attn_hidden", rows,
                         HIDDEN);
            dit_dump_gpu(dit, dit->mod_mlp, "b0_mlp_adaln_in", rows, HIDDEN);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at post-attn\n");
        }
    }
    h3_gpu_tensor *mlp_output = dit->activation_aliases ?
        dit->attention_output : dit->mlp_output;
    if (dit->packed_mlp_tile) {
        if (!dit_gguf_mlp_bounded(dit,index,rows,mlp_output,error,error_size))
            return 0;
        BLOCK_MARK("fc1_swiglu_fc2_tiled");
    } else if (dit->gguf) {
        /* R51 mixed-type routing (same predicate as QKV/out_proj). */
        char gname[160];
        snprintf(gname, sizeof gname, "blocks.%u.mlp.fc1.weight", index);
        if (!h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
            OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, dit->mod_mlp,
                weight->fc1, NULL, rows, HIDDEN, FFN * 2),
               "DiT bf16 MLP input");
        } else if (!dit_gguf_stage(dit, gname, dit->mod_mlp, dit->fc1, rows,
                            error, error_size, "DiT GGUF MLP input"))
            return 0;
        OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        BLOCK_MARK("fc1_swiglu");
        snprintf(gname, sizeof gname, "blocks.%u.mlp.fc2.weight", index);
        if (!h3_dit_gguf_stage_is_metal(dit->gguf, gname)) {
            OP(h3_gpu_linear_bf16(dit->gpu, mlp_output, dit->activated,
                weight->fc2, NULL, rows, FFN, HIDDEN),
               "DiT bf16 MLP output");
        } else if (!dit_gguf_stage(dit, gname, dit->activated, mlp_output, rows,
                            error, error_size, "DiT GGUF MLP output"))
            return 0;
    } else if (dit->native_int8 && weight->fc2_int8) {
        /* Native convrot space: FC1 stays BF16; its SwiGLU output is
         * rotated and quantized by the linear_int8 layout wrapper, and the
         * file's rotated FC2 int8 consumes it in the same Hadamard basis. */
        OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, dit->mod_mlp, weight->fc1,
            NULL, rows, HIDDEN, FFN * 2), "DiT MLP input");
        OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        OP(h3_gpu_linear_int8_bf16(
            dit->gpu, mlp_output, dit->int8_activation,
            dit->int8_activation_scales, dit->activated,
            weight->fc2_int8, weight->fc2_scales, rows, FFN, HIDDEN,
            dit->use_slower_uncached_int8_scales),
           "DiT native convrot int8 FC2");
    } else if (dit->int8_mlp &&
        (!getenv("H3_DISABLE_INT8_MLP") ||
         !weight->fc1 || !weight->fc2)) {
        OP(h3_gpu_mlp_int8_bf16(
            dit->gpu, mlp_output, dit->activated, dit->int8_activation,
            dit->int8_activation_scales, dit->mod_mlp,
            weight->fc1_int8, weight->fc1_scales,
            weight->fc2_int8, weight->fc2_scales,
            weight->fc1, weight->fc2,
            rows, HIDDEN, FFN, HIDDEN,
            dit->use_slower_grouped_quantizer,
            dit->use_slower_dynamic_fc1_k, dit->use_int8_row_fc2,
            fused_int8_mlp_input),
           "DiT int8 fused MLP");
    } else if (dit->nax_mlp && !getenv("H3_DISABLE_NAX_MLP")) {
        OP(h3_gpu_mlp_nax_bf16(dit->gpu, mlp_output, dit->activated,
            dit->mod_mlp, weight->fc1, weight->fc2, rows, HIDDEN, FFN,
            HIDDEN), "DiT NAX fused MLP");
    } else if (dit->fused_mlp) {
        OP(h3_gpu_mlp_bf16(dit->gpu, mlp_output, dit->mod_mlp,
            weight->fc1, weight->fc2, rows, HIDDEN, FFN, HIDDEN),
           "DiT fused MLP");
    } else {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->fc1, dit->mod_mlp, weight->fc1,
            NULL, rows, HIDDEN, FFN * 2), "DiT MLP input");
        OP(h3_gpu_swiglu_bf16(dit->gpu, dit->activated, dit->fc1, rows, FFN),
           "DiT SwiGLU");
        OP(h3_gpu_linear_bf16(dit->gpu, mlp_output, dit->activated,
            weight->fc2, NULL, rows, FFN, HIDDEN), "DiT MLP output");
    }
    if (first_probe && getenv("H3_PACKED_MLP_AB") &&
        !dit_compare_packed_mlp(dit,index,rows,mlp_output,error,error_size))
        return 0;
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->fc1, "b0_fc1_out", rows, FFN * 2);
            dit_dump_gpu(dit, dit->activated, "b0_swiglu_out", rows, FFN);
            dit_dump_gpu(dit, mlp_output, "b0_fc2_out", rows, HIDDEN);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at mlp taps\n");
        }
    }
    if (fuse_next_attention) {
        h3_dit_block *next_weight = &dit->blocks[next_index];
        const h3_gpu_tensor *next_modulation = h3_dit_schedule_block(
            dit->schedule, next_index);
        int fuse_int8_qkv_input = dit->int8_qkv &&
            !dit->use_slower_unfused_int8_inputs &&
            !getenv("H3_DISABLE_INT8_QKV") &&
            !getenv("H3_DISABLE_FUSED_INT8_QKV_INPUT");
        if (fuse_int8_qkv_input) {
            uint32_t padded_rows = (rows + 127u) & ~127u;
            OP(h3_gpu_gate_adaln_quantize_int8(
                dit->gpu, dit->hidden, dit->int8_activation,
                dit->int8_activation_scales, dit->hidden, mlp_output,
                next_weight->norm1, modulation, next_modulation, row_map,
                rows, padded_rows, HIDDEN, SLOTS, 5, 0, 1, 1e-5f),
               "DiT fused MLP gate, next attention AdaLN and int8 quantization");
            *next_attention_input_quantized = 1;
        } else {
            OP(h3_gpu_gate_adaln_bf16(
                dit->gpu, dit->hidden, dit->mod_attention, dit->hidden,
                mlp_output, next_weight->norm1, modulation,
                next_modulation, row_map, rows, HIDDEN, SLOTS, 5, 0, 1,
                1e-5f), "DiT fused MLP gate and next attention AdaLN");
            *next_attention_input_quantized = 0;
        }
        *next_attention_adaln_ready = 1;
    } else {
        OP(h3_gpu_gate_bf16(
            dit->gpu, dit->hidden, dit->hidden, mlp_output,
            modulation, row_map, rows, HIDDEN, SLOTS, 5), "DiT MLP gate");
    }
    if (dit->dump_active &&
        (dit->dump_all || (index == 0 && step == 0) || h3_dump_gate_open(dit))) {
        if (!h3_dump_selective_mode())
            dit->dump_done = 1;
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->hidden, "b0_block_out", rows, HIDDEN);
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at block out\n");
        }
    }
    if (first_probe) {
        OP(h3_gpu_submit(dit->gpu), "submit final block probe");
        block_resource_log("residual", rows);
        const uint16_t *hidden = h3_gpu_tensor_bf16_host_view(
            dit->hidden, (size_t)rows*HIDDEN);
        if (!hidden) {
            fail(error,error_size,"packed block BF16 output view failed");
            return 0;
        }
        const uint32_t checks[] = {0, rows/2, rows-1};
        for (size_t i=0; i<sizeof checks/sizeof *checks; ++i) {
            double sq = 0;
            uint64_t hash = UINT64_C(14695981039346656037);
            for (unsigned j=0; j<HIDDEN; ++j) {
                const uint16_t word = hidden[(size_t)checks[i]*HIDDEN+j];
                hash ^= word & 255u; hash *= UINT64_C(1099511628211);
                hash ^= word >> 8; hash *= UINT64_C(1099511628211);
                uint32_t bits = (uint32_t)word << 16;
                float x;
                memcpy(&x,&bits,sizeof x);
                if (!isfinite(x)) {
                    fail(error,error_size,"packed block output is not finite");
                    return 0;
                }
                sq += (double)x*x;
            }
            fprintf(stderr,"[h3-packed-block-probe] row=%u rms=%.8g fnv64=%016llx\n",
                    checks[i],sqrt(sq/(double)HIDDEN),(unsigned long long)hash);
        }
        fprintf(stderr,"[h3-packed-block-probe] complete; stopped before block 1\n");
        fail(error,error_size,"intentional packed block diagnostic stop; no video");
        return 0;
    }
#undef BLOCK_MARK
#undef OP
    return 1;
}

static int encode_forward(h3_dit *dit, int step, int begin, int submit,
                          int disable_command_split, char *error,
                          size_t error_size) {
#define OP(call, label) do {                                                    \
    if (!gpu_op(dit, (call), error, error_size, label)) return 0;               \
} while (0)
    if (begin) OP(h3_gpu_begin(dit->gpu), "begin DiT forward");
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (dit->fused_patch_pack) {
        if (dit->video_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->video_input, dit->video_patch_w,
                dit->video_patch_b, dit->video_projection_map, dit->sequence,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "project mapped video sources");
        if (dit->audio_projection_map)
            OP(h3_gpu_patch_linear_bf16_map(
                dit->gpu, dit->hidden, dit->audio_input, dit->audio_patch_w,
                dit->audio_patch_b, dit->audio_projection_map, dit->sequence,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "project mapped audio sources");
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                if (!dit->video_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->video_input,
                        video_offset * VIDEO_PATCH, dit->video_patch_w,
                        dit->video_patch_b, (uint32_t)segment_rows,
                        VIDEO_PATCH, HIDDEN), "project packed video source");
                video_offset += segment_rows;
            } else {
                if (!dit->audio_projection_map)
                    OP(h3_gpu_patch_linear_bf16_offset(
                        dit->gpu, dit->hidden, destination, dit->audio_input,
                        audio_offset * AUDIO_CHANNELS, dit->audio_patch_w,
                        dit->audio_patch_b, (uint32_t)segment_rows,
                        AUDIO_CHANNELS, HIDDEN),
                       "project packed audio source");
                audio_offset += segment_rows;
            }
        }
    } else {
        if (dit->fused_patch_projection) {
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->video_projected, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "fused video patch projection");
            OP(h3_gpu_patch_linear_bf16(
                dit->gpu, dit->audio_projected, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "fused audio patch projection");
        } else {
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->video_projected_f32, dit->video_input,
                dit->video_patch_w, dit->video_patch_b,
                dit->video_total_rows, VIDEO_PATCH, HIDDEN),
               "video patch projection");
            OP(h3_gpu_linear_f32(
                dit->gpu, dit->audio_projected_f32, dit->audio_input,
                dit->audio_patch_w, dit->audio_patch_b,
                dit->audio_total_rows, AUDIO_CHANNELS, HIDDEN),
               "audio patch projection");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->video_projected, dit->video_projected_f32,
                dit->video_total_rows * HIDDEN), "video BF16 cast");
            OP(h3_gpu_cast_f32_to_bf16(
                dit->gpu, dit->audio_projected, dit->audio_projected_f32,
                dit->audio_total_rows * HIDDEN), "audio BF16 cast");
        }
        for (size_t index = 0; index < dit->layout.segment_count; index++) {
            const h3_segment *segment = &dit->layout.segments[index];
            size_t segment_rows = segment->stop - segment->start;
            size_t destination = segment->start * HIDDEN;
            if (segment->kind == H3_SEG_TEXT) {
                OP(h3_gpu_copy_bf16(dit->gpu, dit->hidden, destination,
                    dit->refined_text, 0, segment_rows * HIDDEN),
                   "pack refined text");
            } else if (segment->kind == H3_SEG_COND ||
                       segment->kind == H3_SEG_REF_IMAGE ||
                       segment->kind == H3_SEG_VIDEO) {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->video_projected,
                    video_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack video source");
                video_offset += segment_rows;
            } else {
                OP(h3_gpu_copy_bf16(
                    dit->gpu, dit->hidden, destination, dit->audio_projected,
                    audio_offset * HIDDEN, segment_rows * HIDDEN),
                   "pack audio source");
                audio_offset += segment_rows;
            }
        }
    }
    if (dit->dump_active && step == 0) {
        if (dit_dump_pause(dit)) {
            dit_dump_gpu(dit, dit->refined_text, "e0_refined_text", 0, HIDDEN);
            dit_dump_gpu(dit, dit->video_input, "e0_video_input", 0,
                         VIDEO_PATCH);
            dit_dump_gpu(dit, dit->audio_input, "e0_audio_input", 0,
                         AUDIO_CHANNELS);
            dit_dump_gpu(dit, dit->video_patch_w, "e2_video_patch_w", 0,
                         VIDEO_PATCH);
            dit_dump_gpu(dit, dit->video_patch_b, "e2_video_patch_b", 1,
                         HIDDEN);
            dit_dump_gpu(dit, dit->audio_patch_b, "e2_audio_patch_b", 1,
                         HIDDEN);
            dit_dump_gpu(dit, dit->audio_patch_w, "e2_audio_patch_w", 0,
                         AUDIO_CHANNELS);
            dit_dump_gpu(dit, dit->video_projected, "e0_video_projected", 0,
                         HIDDEN);
            dit_dump_gpu(dit, dit->audio_projected, "e0_audio_projected", 0,
                         HIDDEN);
            dit_dump_gpu(dit, dit->hidden, "e0_hidden_packed", dit->sequence,
                         HIDDEN);
            (void)dit_dump_resume(dit);
        }
    }
    if (video_offset != dit->video_total_rows ||
        audio_offset != dit->audio_total_rows) {
        fail(error, error_size, "DiT segment packing did not consume row sources");
        return 0;
    }
    int evaluate_core = dit->core_reuse_interval == 1 ||
        !dit->core_residual_ready ||
        dit->core_forward_count % dit->core_reuse_interval == 0 ||
        step == h3_dit_schedule_steps(dit->schedule) - 1;
    int use_token_reduction = evaluate_core && dit->token_reduction &&
        !getenv("H3_DISABLE_TOKEN_REDUCTION");
    unsigned token_reduction_end =
        dit->token_reduction_early_steps &&
        (unsigned)step < dit->token_reduction_early_steps ?
            dit->token_reduction_early_end : dit->token_reduction_end;
    uint32_t hidden_elements = dit->sequence * HIDDEN;
    if (evaluate_core && dit->core_reuse_interval > 1)
        OP(h3_gpu_copy_bf16(dit->gpu, dit->core_input, 0, dit->hidden, 0,
                            hidden_elements), "save DiT core input");
    if (evaluate_core) {
        unsigned command_blocks = disable_command_split
            ? 0 : command_block_interval(dit);
        if (dit->ssd_streaming) command_blocks = 0;
        unsigned completed_blocks = 0;
        int carried_attention_adaln = 0;
        int carried_attention_input_quantized = 0;
        for (unsigned block = 0; block < H3_DIT_BLOCKS; block++) {
            int fused_token_adaln = carried_attention_adaln;
            int fused_attention_input_quantized =
                carried_attention_input_quantized;
            carried_attention_adaln = 0;
            carried_attention_input_quantized = 0;
            if (use_token_reduction &&
                block == dit->token_reduction_begin) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_POOL_ADALN");
                if (fused_token_adaln) {
                    if (!enter_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!enter_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (use_token_reduction && block == token_reduction_end) {
                fused_token_adaln = dit->block_active[block] &&
                    !getenv("H3_DISABLE_FUSED_TOKEN_ADALN");
                if (fused_token_adaln) {
                    if (!leave_token_reduction_adaln(
                            dit, block, step, error, error_size)) return 0;
                    fused_attention_input_quantized = 0;
                } else if (!leave_token_reduction(
                               dit, error, error_size)) return 0;
            }
            if (!dit->block_active[block]) continue;
            unsigned next_block = block + 1;
            int next_is_token_boundary = use_token_reduction &&
                (next_block == dit->token_reduction_begin ||
                 next_block == token_reduction_end);
            int fuse_next_attention =
                !getenv("H3_DISABLE_FUSED_CROSS_BLOCK_ADALN") &&
                next_block < H3_DIT_BLOCKS &&
                dit->block_active[next_block] && !next_is_token_boundary;
            h3_dit_block streamed_weight;
            h3_dit_block *weight = &dit->blocks[block];
            h3_dit_stream_job stream_job;
            pthread_t stream_thread;
            int stream_started = 0;
            if (dit->ssd_streaming) {
                if (dit->stream_ready_layer != block ||
                    dit->stream_ready_slot > 1) {
                    fail(error, error_size,
                         "DiT SSD stream expected block %u, has block %u",
                         block, dit->stream_ready_layer);
                    return 0;
                }
                h3_dit_block *slot =
                    &dit->stream_slots[dit->stream_ready_slot];
                streamed_weight = dit->blocks[block];
                streamed_weight.qkv = slot->qkv;
                streamed_weight.out = slot->out;
                streamed_weight.fc1 = slot->fc1;
                streamed_weight.fc2 = slot->fc2;
                weight = &streamed_weight;

                unsigned future = next_active_block(dit, block);
                if (future == H3_DIT_BLOCKS)
                    future = first_active_block(dit);
                stream_job = (h3_dit_stream_job){
                    .dit = dit,
                    .layer = future,
                    .slot = dit->stream_ready_slot ^ 1u
                };
                int thread_error = pthread_create(
                    &stream_thread, NULL, read_stream_layer_thread,
                    &stream_job);
                if (thread_error) {
                    fail(error, error_size,
                         "cannot start DiT SSD prefetch for block %u: %s",
                         future, strerror(thread_error));
                    return 0;
                }
                stream_started = 1;
            }
            int block_ok = run_block(
                dit, block, step, weight, fused_token_adaln,
                fused_attention_input_quantized,
                fuse_next_attention, next_block,
                &carried_attention_adaln,
                &carried_attention_input_quantized,
                error, error_size);
            if (!block_ok) {
                if (stream_started) (void)pthread_join(stream_thread, NULL);
                return 0;
            }
            completed_blocks++;
            if (command_blocks &&
                completed_blocks < dit->active_block_count &&
                completed_blocks % command_blocks == 0)
                OP(h3_gpu_continue(dit->gpu), "continue DiT command chain");
            if (stream_started) {
                int gpu_ok = gpu_op(dit, h3_gpu_submit(dit->gpu),
                                    error, error_size,
                                    "submit streamed DiT block");
                double wait_started = stream_now();
                int join_error = pthread_join(stream_thread, NULL);
                dit->stream_wait_seconds += stream_now() - wait_started;
                if (!gpu_ok) return 0;
                if (join_error) {
                    fail(error, error_size,
                         "cannot join DiT SSD prefetch: %s",
                         strerror(join_error));
                    return 0;
                }
                dit->stream_bytes += stream_job.bytes;
                dit->stream_read_seconds += stream_job.seconds;
                if (!stream_job.ok) {
                    fail(error, error_size,
                         "cannot stream DiT block %u: %s",
                         stream_job.layer, stream_job.error);
                    return 0;
                }
                dit->stream_ready_layer = stream_job.layer;
                dit->stream_ready_slot = stream_job.slot;
                OP(h3_gpu_begin(dit->gpu),
                   "continue after streamed DiT block");
            }
        }
        if (use_token_reduction &&
            token_reduction_end == H3_DIT_BLOCKS &&
            !leave_token_reduction(dit, error, error_size)) return 0;
        if (dit->core_reuse_interval > 1) {
            OP(h3_gpu_sub_bf16(dit->gpu, dit->core_residual, dit->hidden,
                               dit->core_input, hidden_elements),
               "cache DiT core residual");
            dit->core_residual_ready = 1;
        }
    } else {
        OP(h3_gpu_add_bf16(dit->gpu, dit->hidden, dit->hidden,
                           dit->core_residual, hidden_elements),
           "reuse DiT core residual");
    }
    dit->core_forward_count++;
    const h3_gpu_tensor *final = h3_dit_schedule_final(dit->schedule);
    int fused_final_head = dit->bf16_final &&
        !getenv("H3_DISABLE_FUSED_FINAL_HEAD") &&
        !getenv("H3_DISABLE_FUSED_FINAL_SLICE");
    if (fused_final_head) {
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->audio_output_bf16, dit->final_audio_inverse,
            dit->hidden, (size_t)dit->audio_target_start * HIDDEN,
            dit->final_norm, final, dit->final_audio_maps[step],
            dit->final_audio_w, dit->final_audio_b, dit->audio_rows, HIDDEN,
            AUDIO_CHANNELS, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final audio AdaLN/head");
        OP(h3_gpu_adaln_linear_bf16(
            dit->gpu, dit->video_output_bf16, dit->final_video_inverse,
            dit->hidden, (size_t)dit->video_target_start * HIDDEN,
            dit->final_norm, final, dit->final_video_maps[step],
            dit->final_video_w, dit->final_video_b, dit->video_rows, HIDDEN,
            VIDEO_PATCH, FINAL_SLOTS, 0, 1, 1e-5f),
           "fused final video AdaLN/head");
    } else if (getenv("H3_DISABLE_FUSED_FINAL_SLICE")) {
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_audio_input, 0, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN,
            (size_t)dit->audio_rows * HIDDEN), "slice final audio");
        OP(h3_gpu_copy_bf16(dit->gpu, dit->final_video_input, 0, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN,
            (size_t)dit->video_rows * HIDDEN), "slice final video");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_audio_norm,
            dit->final_audio_input, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final audio AdaLN");
        OP(h3_gpu_adaln_bf16(dit->gpu, dit->final_video_norm,
            dit->final_video_input, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "final video AdaLN");
    } else {
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_audio_norm, dit->hidden,
            (size_t)dit->audio_target_start * HIDDEN, dit->final_norm, final,
            dit->final_audio_maps[step], dit->audio_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final audio slice/AdaLN");
        OP(h3_gpu_adaln_bf16_offset(
            dit->gpu, dit->final_video_norm, dit->hidden,
            (size_t)dit->video_target_start * HIDDEN, dit->final_norm, final,
            dit->final_video_maps[step], dit->video_rows, HIDDEN, FINAL_SLOTS,
            0, 1, 1e-5f), "fused final video slice/AdaLN");
    }
    if (dit->bf16_final && !fused_final_head) {
        OP(h3_gpu_linear_bf16(dit->gpu, dit->audio_output_bf16,
            dit->final_audio_norm, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS),
           "BF16 final audio head");
        OP(h3_gpu_linear_bf16(dit->gpu, dit->video_output_bf16,
            dit->final_video_norm, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH),
           "BF16 final video head");
    } else if (!dit->bf16_final) {
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_audio_f32,
            dit->final_audio_norm, dit->audio_rows * HIDDEN),
           "final audio F32 cast");
        OP(h3_gpu_cast_bf16_to_f32(dit->gpu, dit->final_video_f32,
            dit->final_video_norm, dit->video_rows * HIDDEN),
           "final video F32 cast");
        OP(h3_gpu_linear_f32(dit->gpu, dit->audio_output,
            dit->final_audio_f32, dit->final_audio_w, dit->final_audio_b,
            dit->audio_rows, HIDDEN, AUDIO_CHANNELS), "final audio head");
        OP(h3_gpu_linear_f32(dit->gpu, dit->video_output,
            dit->final_video_f32, dit->final_video_w, dit->final_video_b,
            dit->video_rows, HIDDEN, VIDEO_PATCH), "final video head");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->audio_output_bf16,
            dit->audio_output, dit->audio_rows * AUDIO_CHANNELS),
           "final audio output cast");
        OP(h3_gpu_cast_f32_to_bf16(dit->gpu, dit->video_output_bf16,
            dit->video_output, dit->video_rows * VIDEO_PATCH),
           "final video output cast");
    }
    if (dit->dump_active && dit->dump_all &&
        (!fused_final_head || getenv("H3_DUMP_FINAL_HEAD"))) {
        if (dit_dump_pause(dit)) {
            char tag[96];
            snprintf(tag, sizeof(tag), "s%d_final_video_norm_bf16", step);
            dit_dump_gpu(dit, dit->final_video_norm, tag,
                         (uint32_t)dit->video_rows, HIDDEN);
            snprintf(tag, sizeof(tag), "s%d_final_video_map_u32", step);
            dit_dump_gpu(dit, dit->final_video_maps[step], tag,
                         (uint32_t)dit->video_rows, 1);
            snprintf(tag, sizeof(tag), "s%d_final_mod_bf16", step);
            dit_dump_gpu(dit, final, tag, 0, FINAL_SLOTS * HIDDEN);
            if (step == 0) {
                dit_dump_gpu(dit, dit->final_video_w, "s0_final_video_w", 0,
                             HIDDEN);
                dit_dump_gpu(dit, dit->final_video_b, "s0_final_video_b", 1,
                             VIDEO_PATCH);
                dit_dump_gpu(dit, dit->final_norm, "s0_final_norm_w", 1,
                             HIDDEN);
            }
            if (!dit_dump_resume(dit))
                fprintf(stderr, "h3 dump: resume failed at final head taps\n");
        } else {
            fprintf(stderr, "h3 dump: pause failed at final head taps\n");
        }
    }
    if (submit) OP(h3_gpu_submit(dit->gpu), "submit DiT forward");
#undef OP
    return 1;
}

size_t h3_dit_video_elements(const h3_dit *dit) {
    return dit ? (size_t)VIDEO_CHANNELS * (size_t)dit->latent_t *
        (size_t)dit->latent_h * (size_t)dit->latent_w : 0;
}

size_t h3_dit_audio_elements(const h3_dit *dit) {
    return dit ? (size_t)AUDIO_CHANNELS * AUDIO_STREAMS *
        (size_t)dit->audio_t : 0;
}

int h3_dit_reset_run(h3_dit *dit,
                     const float *condition_video_rows,
                     size_t condition_video_elements,
                     const float *condition_audio_rows,
                     size_t condition_audio_elements,
                     char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit) {
        fail(error, error_size, "prepared DiT is absent");
        return 0;
    }
    size_t wanted_video =
        (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t wanted_audio =
        (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (condition_video_elements != wanted_video ||
        condition_audio_elements != wanted_audio ||
        (wanted_video && !condition_video_rows) ||
        (wanted_audio && !condition_audio_rows)) {
        fail(error, error_size, "prepared DiT condition rows do not match");
        return 0;
    }
    if ((wanted_video && !h3_gpu_tensor_write_f32_range(
             dit->video_input, 0, condition_video_rows, wanted_video)) ||
        (wanted_audio && !h3_gpu_tensor_write_f32_range(
             dit->audio_input, 0, condition_audio_rows, wanted_audio))) {
        fail(error, error_size, "cannot refresh prepared DiT conditions");
        return 0;
    }
    /* A reused DiT may have new references. Do not report against the
       immutable one-shot capture from the original preload. */
    free(dit->audit_condition_frame);
    dit->audit_condition_frame = NULL;
    dit->core_forward_count = 0;
    dit->core_residual_ready = 0;
    return 1;
}

int h3_dit_forward(h3_dit *dit, int step,
                   const float *video_latent, const float *audio_latent,
                   float *video_velocity, float *audio_velocity,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || step < 0 || step >= h3_dit_schedule_steps(dit->schedule) ||
        !video_latent || !audio_latent || !video_velocity || !audio_velocity) {
        fail(error, error_size, "invalid DiT forward arguments");
        return 0;
    }
    const char *raw_env = getenv("H3_PIKA_RAW_HEAD_F32");
    int raw_f32 = raw_env && strcmp(raw_env, "1") == 0;
    if (raw_f32 && (dit->bf16_final || !dit->gguf)) {
        fail(error, error_size, "raw FP32 host velocity requires packed DiT and H3_DIT_F32_FINAL");
        return 0;
    }
    const char *audit_env = getenv("H3_PIKA_RAW_HEAD_AUDIT");
    int audit = raw_f32 && audit_env && strcmp(audit_env, "1") == 0;
    size_t video_row_elements = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_row_elements = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    float *video_rows = malloc(video_row_elements * sizeof(*video_rows));
    float *audio_rows = malloc(audio_row_elements * sizeof(*audio_rows));
    uint16_t *video_out = NULL, *audio_out = NULL;
    if (!raw_f32 || audit) {
        video_out = malloc(video_row_elements * sizeof(*video_out));
        audio_out = malloc(audio_row_elements * sizeof(*audio_out));
    }
    /* The host packing buffers are reused after submitting the Metal forward. */
    if (!video_rows || !audio_rows || ((!raw_f32 || audit) &&
        (!video_out || !audio_out))) {
        fail(error, error_size, "out of memory packing DiT latents");
        free(video_rows); free(audio_rows); free(video_out); free(audio_out);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows,
        video_row_elements) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->video_input,
            (size_t)dit->video_condition_rows * VIDEO_PATCH,
            video_rows, video_row_elements) &&
        h3_gpu_tensor_write_f32_range(
            dit->audio_input,
            (size_t)dit->audio_condition_rows * AUDIO_CHANNELS,
            audio_rows, audio_row_elements);
    if (!ok) fail(error, error_size, "cannot pack/write DiT input latents");
    if (ok) ok = encode_forward(dit, step, 1, 1, 0, error, error_size);
    if (ok && raw_f32)
        ok = h3_gpu_tensor_read_f32(dit->video_output, video_rows,
                                     video_row_elements) &&
             h3_gpu_tensor_read_f32(dit->audio_output, audio_rows,
                                     audio_row_elements);
    if (ok && (!raw_f32 || audit))
        ok = h3_gpu_tensor_read_bf16(dit->video_output_bf16, video_out,
                                      video_row_elements) &&
             h3_gpu_tensor_read_bf16(dit->audio_output_bf16, audio_out,
                                      audio_row_elements);
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot read DiT output");
    if (ok && (!raw_f32 || audit)) {
        for (unsigned modality = 0; modality < 2; modality++) {
            const size_t count = modality ? audio_row_elements : video_row_elements;
            const uint16_t *packed = modality ? audio_out : video_out;
            float *values = modality ? audio_rows : video_rows;
            size_t changed = 0, wrong_rounding = 0;
            double sum_sq = 0.0, err_sq = 0.0;
            for (size_t i = 0; i < count; i++) {
                uint32_t bits = (uint32_t)packed[i] << 16;
                float rounded;
                memcpy(&rounded, &bits, sizeof(rounded));
                if (!audit) {
                    values[i] = rounded;
                } else {
                    uint32_t original;
                    memcpy(&original, &values[i], sizeof(original));
                    uint32_t expected = (original + 0x7fffu + ((original >> 16) & 1u)) >> 16;
                    if (!isfinite(values[i]) || expected != packed[i]) wrong_rounding++;
                    if (rounded != values[i]) changed++;
                    double delta = (double)rounded - values[i];
                    err_sq += delta*delta;
                    sum_sq += (double)values[i]*values[i];
                }
            }
            if (audit) {
                fprintf(stderr, "[h3-pika-raw-head] step=%d modality=%s lanes=%zu "
                        "changed_by_cast=%zu mismatched_bf16=%zu rel_l2=%.9g\n",
                        step, modality ? "audio" : "video", count, changed,
                        wrong_rounding, sqrt(err_sq/fmax(sum_sq, 1e-30)));
                if (wrong_rounding) {
                    fail(error, error_size, "raw FP32 head audit failed BF16 roundtrip");
                    ok = 0;
                }
            }
        }
    }
    if (ok) ok = h3_dit_unpatchify_video(video_rows, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_velocity,
        h3_dit_video_elements(dit)) &&
        h3_dit_unpack_audio(audio_rows, AUDIO_CHANNELS, dit->audio_t,
                            audio_velocity, h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error)) fail(error, error_size, "cannot unpack DiT output");
    free(video_rows); free(audio_rows); free(video_out); free(audio_out);
    return ok;
}

int h3_dit_get_gpu_stats(const h3_dit *dit, h3_gpu_stats *stats) {
    return dit && h3_gpu_get_stats(dit->gpu, stats);
}

static float extrapolation_ratio(float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) return 0.0f;
    float denominator = last_sigma - previous_sigma;
    float ratio = denominator != 0.0f
        ? (current_sigma - last_sigma) / denominator : 0.0f;
    /* Reuse intervals are deliberately small. This guard prevents malformed
     * custom schedules from turning one cached evaluation into an explosion. */
    if (ratio < -2.0f) ratio = -2.0f;
    if (ratio > 2.0f) ratio = 2.0f;
    return ratio;
}

static void extrapolate_velocity(float *output, const float *last,
                                 const float *previous, size_t count,
                                 float current_sigma, float last_sigma,
                                 float previous_sigma, int have_previous) {
    if (!have_previous) {
        memcpy(output, last, count * sizeof(*output));
        return;
    }
    float ratio = extrapolation_ratio(current_sigma, last_sigma,
                                      previous_sigma, have_previous);
    for (size_t index = 0; index < count; index++)
        output[index] = last[index] +
                        ratio * (last[index] - previous[index]);
}

int h3_dit_reuse_schedule(int steps, int reuse_interval, uint8_t *selected,
                          size_t selected_count) {
    if (steps < 1 || reuse_interval < 1 || reuse_interval > 32 || !selected ||
        selected_count < (size_t)steps) return -1;
    memset(selected, 0, (size_t)steps);

    int count = 0;
    for (int step = 0; step < steps; step++) {
        if (reuse_interval == 1 || step == 0 || step == steps - 1 ||
            step % reuse_interval == 0) {
            selected[step] = 1;
            count++;
        }
    }
    return count;
}

static int parse_reuse_steps(int steps, uint8_t *selected) {
    const char *text = getenv("H3_REUSE_STEPS");
    if (!text || !*text) return 0;
    memset(selected, 0, (size_t)steps);
    int count = 0;
    int previous = -1;
    while (*text) {
        char *end = NULL;
        long value = strtol(text, &end, 10);
        if (end == text || value < 0 || value >= steps ||
            value <= previous) return -1;
        selected[value] = 1;
        previous = (int)value;
        count++;
        if (!*end) break;
        if (*end != ',') return -1;
        text = end + 1;
        if (!*text) return -1;
    }
    return selected[0] && selected[steps - 1] ? count : -1;
}

static int gpu_sampler_requested(const h3_dit *dit) {
    const char *cpu = getenv("H3_CPU_SAMPLER");
    if (cpu && *cpu && strcmp(cpu, "0")) return 0;
    const char *value = getenv("H3_GPU_SAMPLER");
    if (value) return *value && strcmp(value, "0");
    return h3_gpu_is_m5(dit->gpu);
}

static unsigned gpu_sampler_window(void) {
    const char *value = getenv("H3_GPU_SAMPLER_WINDOW");
    if (!value || !*value) return 1;
    char *end = NULL;
    long parsed = strtol(value, &end, 10);
    return end != value && !*end && parsed >= 0 && parsed <= H3_MAX_STEPS
        ? (unsigned)parsed : 1;
}

static int ensure_previous_velocities(h3_dit *dit, char *error,
                                      size_t error_size) {
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    dit->previous_video_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->video_rows * VIDEO_PATCH);
    dit->previous_audio_velocity = h3_gpu_tensor_new_bf16(
        dit->gpu, (size_t)dit->audio_rows * AUDIO_CHANNELS);
    if (dit->previous_video_velocity && dit->previous_audio_velocity) return 1;
    free_tensor(&dit->previous_video_velocity);
    free_tensor(&dit->previous_audio_velocity);
    fail(error, error_size, "cannot allocate GPU Euler velocity cache: %s",
         h3_gpu_error(dit->gpu));
    return 0;
}

static int denoise_euler_gpu(h3_dit *dit, float *video_latent,
                             float *audio_latent, int reuse_interval,
                             h3_dit_progress progress, void *progress_opaque,
                             h3_dit_preview preview, void *preview_opaque,
                             char *error, size_t error_size) {
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s GPU reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    unsigned window = gpu_sampler_window();
    int disable_command_split = window == 1 &&
                                getenv("H3_DIT_COMMAND_BLOCKS") == NULL;
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: GPU sampler encode window is %s; internal split "
                "%s\n", window ? "bounded" : "unbounded",
                disable_command_split ? "disabled" : "enabled");

    size_t video_count = (size_t)dit->video_rows * VIDEO_PATCH;
    size_t audio_count = (size_t)dit->audio_rows * AUDIO_CHANNELS;
    size_t video_offset = (size_t)dit->video_condition_rows * VIDEO_PATCH;
    size_t audio_offset = (size_t)dit->audio_condition_rows * AUDIO_CHANNELS;
    if (video_count > UINT32_MAX || audio_count > UINT32_MAX ||
        video_offset > UINT32_MAX - video_count ||
        audio_offset > UINT32_MAX - audio_count ||
        (reuse_interval > 1 &&
         !ensure_previous_velocities(dit, error, error_size))) return 0;

    float *video_rows = malloc(video_count * sizeof(*video_rows));
    float *audio_rows = malloc(audio_count * sizeof(*audio_rows));
    if (!video_rows || !audio_rows) {
        fail(error, error_size, "out of memory packing GPU Euler latents");
        free(video_rows);
        free(audio_rows);
        return 0;
    }
    int ok = h3_dit_patchify_video(video_latent, VIDEO_CHANNELS,
        dit->latent_t, dit->latent_h, dit->latent_w, video_rows, video_count) &&
        h3_dit_pack_audio(audio_latent, AUDIO_CHANNELS, dit->audio_t,
                          audio_rows, audio_count) &&
        h3_gpu_tensor_write_f32_range(dit->video_input, video_offset,
                                      video_rows, video_count) &&
        h3_gpu_tensor_write_f32_range(dit->audio_input, audio_offset,
                                      audio_rows, audio_count);
    if (!ok) fail(error, error_size, "cannot pack/write GPU Euler latents");
    if (ok && h3_dump_dir() && !dit->dump_done) {
        int dump_suppress = h3_dump_quota_suppress(1);
        dit->dump_active = 1;
        dit->dump_all = getenv("H3_DUMP_ALL") != NULL && strcmp(getenv("H3_DUMP_ALL"), "0") != 0;
        dit->dump_step = -1;
        dit->dump_block = 0;
        dit_dump_raw(dit, video_rows,
                     (size_t)dit->video_rows * VIDEO_PATCH *
                         sizeof(*video_rows),
                     "step0_denoise_input_latents",
                     (uint32_t)dit->video_rows, VIDEO_PATCH, "f32");
        (void)h3_dump_quota_suppress(dump_suppress);
        char meta[1024];
        snprintf(meta, sizeof(meta), "%s/meta.txt", h3_dump_dir());
        FILE *meta_file = fopen(meta, "wb");
        if (meta_file) {
            fprintf(meta_file, "steps %d\nsequence %u\nvideo_rows %u\n"
                            "video_total_rows %u\nvideo_condition_rows %u\n"
                            "video_target_start %u\naudio_rows %u\n"
                            "audio_total_rows %u\naudio_target_start %u\n"
                            "latent_t %d\nlatent_h %d\nlatent_w %d\n"
                            "audio_t %d\ntoken_reduction %d\n"
                            "core_reuse_interval %u\nactive_block_count %u\n"
                            "dump_all %d\nspatial_rope_scale %.9g\n",
                    dit->sigmas.steps, dit->sequence, dit->video_rows,
                    dit->video_total_rows, dit->video_condition_rows,
                    dit->video_target_start, dit->audio_rows,
                    dit->audio_total_rows, dit->audio_target_start,
                    dit->latent_t, dit->latent_h, dit->latent_w,
                    dit->audio_t, dit->token_reduction,
                    dit->core_reuse_interval, dit->active_block_count,
                    dit->dump_all, dit->spatial_rope_scale);
            for (int i = 0; i <= dit->sigmas.steps; i++) {
                fprintf(meta_file, "sigma_video %d %.9g\n", i,
                        dit->sigmas.video[i]);
                fprintf(meta_file, "sigma_audio %d %.9g\n", i,
                        dit->sigmas.audio[i]);
            }
            fclose(meta_file);
        }
    }

    int last_evaluated = -1;
    int previous_evaluated = -1;
    unsigned pending_evaluations = 0;
    int command_active = 0;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise enqueue", step,
               dit->sigmas.steps);
        if (!command_active) {
            ok = gpu_op(dit, h3_gpu_begin(dit->gpu), error, error_size,
                        "begin GPU Euler command chain");
            command_active = ok;
        }
        if (!ok) break;
        int evaluate = selected[step];
        if (evaluate) {
            if (last_evaluated >= 0 && reuse_interval > 1) {
                ok = gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_video_velocity, 0,
                    dit->video_output_bf16, 0, video_count),
                    error, error_size, "cache previous video velocity") &&
                    gpu_op(dit, h3_gpu_copy_bf16(
                    dit->gpu, dit->previous_audio_velocity, 0,
                    dit->audio_output_bf16, 0, audio_count),
                    error, error_size, "cache previous audio velocity");
                if (ok) previous_evaluated = last_evaluated;
            }
            if (ok) ok = encode_forward(dit, step, 0, 0,
                                        disable_command_split,
                                        error, error_size);
            if (ok) {
                last_evaluated = step;
                pending_evaluations++;
            }
        }
        if (!ok) break;

        int pred_mode = h3_pred_mode();
        float video_ratio = (evaluate || pred_mode) ? 0.0f : extrapolation_ratio(
            dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.video[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        float audio_ratio = (evaluate || pred_mode) ? 0.0f : extrapolation_ratio(
            dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
            previous_evaluated >= 0
                ? dit->sigmas.audio[previous_evaluated] : 0.0f,
            previous_evaluated >= 0);
        /* eps mode: model output is noise for the reference engine, so the
         * Euler delta is (sigma_next - sigma), not (sigma - sigma_next). */
        float video_delta = pred_mode
            ? dit->sigmas.video[step + 1] - dit->sigmas.video[step]
            : dit->sigmas.video[step] - dit->sigmas.video[step + 1];
        float audio_delta = pred_mode
            ? dit->sigmas.audio[step + 1] - dit->sigmas.audio[step]
            : dit->sigmas.audio[step] - dit->sigmas.audio[step + 1];
        const h3_gpu_tensor *previous_video = previous_evaluated >= 0
            ? dit->previous_video_velocity : dit->video_output_bf16;
        const h3_gpu_tensor *previous_audio = previous_evaluated >= 0
            ? dit->previous_audio_velocity : dit->audio_output_bf16;
        ok = gpu_op(dit, h3_gpu_euler_bf16(
                dit->gpu, dit->video_input, video_offset,
                dit->video_output_bf16, previous_video, (uint32_t)video_count,
                video_delta,
                video_ratio), error, error_size, "GPU video Euler step") &&
             gpu_op(dit, h3_gpu_euler_bf16(
                dit->gpu, dit->audio_input, audio_offset,
                dit->audio_output_bf16, previous_audio, (uint32_t)audio_count,
                audio_delta,
                audio_ratio), error, error_size, "GPU audio Euler step");
        if (ok && (evaluate || preview)) {
            int finish = preview || step + 1 == dit->sigmas.steps ||
                         (window && pending_evaluations >= window) ||
                         dit->dump_all;
            ok = gpu_op(dit, finish ? h3_gpu_submit(dit->gpu)
                                    : h3_gpu_continue(dit->gpu),
                        error, error_size,
                        finish ? "submit GPU Euler window"
                               : "continue GPU Euler command chain");
            if (ok && finish) {
                command_active = 0;
                pending_evaluations = 0;
            }
        }
        if (ok && preview) {
            ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent,
                     h3_dit_video_elements(dit));
            if (!ok) {
                fail(error, error_size,
                     "cannot read GPU Euler preview latent at step %d", step);
            } else if (preview(step + 1, dit->sigmas.steps, video_latent,
                               h3_dit_video_elements(dit), preview_opaque)) {
                fail(error, error_size,
                     "denoising preview stopped at step %d", step + 1);
                ok = 0;
            }
        }
        if (ok && dit->dump_active && dit->dump_all && (evaluate || preview)) {
            char tag[96];
            snprintf(tag, sizeof(tag), "s%d_velocity_bf16", step);
            dit_dump_gpu(dit, dit->video_output_bf16, tag,
                         (uint32_t)dit->video_rows, VIDEO_PATCH);
            snprintf(tag, sizeof(tag), "s%d_video_latent_f32", step);
            dit_dump_gpu(dit, dit->video_input, tag,
                         dit->video_total_rows, VIDEO_PATCH);
        }
        if (ok) report(progress, progress_opaque, "denoise enqueue", step + 1,
                       dit->sigmas.steps);
    }
    if (ok && command_active)
        ok = gpu_op(dit, h3_gpu_submit(dit->gpu), error, error_size,
                    "submit GPU Euler denoise");
    if (ok && dit->dump_active) {
        uint32_t velocity_rows = dit->token_reduction
            ? dit->reduced_sequence : (uint32_t)dit->video_rows;
        dit_dump_gpu(dit, dit->video_output_bf16, "step0_velocity_bf16",
                     velocity_rows, VIDEO_PATCH);
    }
    if (ok) ok = h3_gpu_tensor_read_f32_range(
                     dit->video_input, video_offset, video_rows, video_count) &&
                 h3_gpu_tensor_read_f32_range(
                     dit->audio_input, audio_offset, audio_rows, audio_count);
    if (ok && dit->dump_active) {
        if (dit->dump_all)
            dit_dump_raw(dit, video_rows,
                         (size_t)dit->video_rows * VIDEO_PATCH *
                             sizeof(*video_rows),
                         "video_latent_final_f32",
                         (uint32_t)dit->video_rows, VIDEO_PATCH, "f32");
        dit->dump_active = 0;
    }
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot read GPU Euler latents");
    if (ok) ok = h3_dit_unpatchify_video(
                     video_rows, VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                     dit->latent_w, video_latent, h3_dit_video_elements(dit)) &&
                 h3_dit_unpack_audio(audio_rows, AUDIO_CHANNELS, dit->audio_t,
                                     audio_latent,
                                     h3_dit_audio_elements(dit));
    if (!ok && (!error || !*error))
        fail(error, error_size, "cannot unpack GPU Euler latents");
    free(video_rows);
    free(audio_rows);
    if (ok) report(progress, progress_opaque, "denoise", dit->sigmas.steps,
                   dit->sigmas.steps);
    h3_gpu_profile_mark(dit->gpu, "GPU Euler denoise");
    return ok;
}

int h3_dit_denoise(h3_dit *dit, float *video_latent, float *audio_latent,
                   h3_dit_progress progress, void *progress_opaque,
                   char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid DiT denoising arguments");
        return 0;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *video_denoised = malloc(video_count * sizeof(*video_denoised));
    float *audio_denoised = malloc(audio_count * sizeof(*audio_denoised));
    float *old_video = malloc(video_count * sizeof(*old_video));
    float *old_audio = malloc(audio_count * sizeof(*old_audio));
    float *video_next = malloc(video_count * sizeof(*video_next));
    float *audio_next = malloc(audio_count * sizeof(*audio_next));
    if (!video_velocity || !audio_velocity || !video_denoised ||
        !audio_denoised || !old_video || !old_audio || !video_next ||
        !audio_next) {
        fail(error, error_size, "out of memory allocating RES solver state");
        free(video_velocity); free(audio_velocity); free(video_denoised);
        free(audio_denoised); free(old_video); free(old_audio);
        free(video_next); free(audio_next);
        return 0;
    }
    int ok = 1;
    for (int step = 0; step < dit->sigmas.steps && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                            video_velocity, audio_velocity,
                            error, error_size);
        float sigma = dit->sigmas.video[step];
        float timestep = 1.0f - sigma;
        float sigma_from_timestep = 1.0f - timestep;
        float velocity_sign = h3_pred_mode() ? -1.0f : 1.0f;
        float audio_slope = (float)h3_time_shift_slope(
            sigma, H3_VIDEO_SIGMA_SHIFT, H3_AUDIO_SIGMA_SHIFT);
        if (ok) {
            for (size_t index = 0; index < video_count; index++)
                video_denoised[index] = video_latent[index] +
                    sigma_from_timestep * velocity_sign * video_velocity[index];
            for (size_t index = 0; index < audio_count; index++)
                audio_denoised[index] = audio_latent[index] +
                    sigma_from_timestep * velocity_sign *
                    audio_velocity[index] * audio_slope;
            ok = h3_res_step(video_next, video_latent, video_denoised,
                             step ? old_video : NULL, video_count,
                             dit->sigmas.video, step, dit->sigmas.steps) &&
                 h3_res_step(audio_next, audio_latent, audio_denoised,
                             step ? old_audio : NULL, audio_count,
                             dit->sigmas.video, step, dit->sigmas.steps);
            if (!ok) fail(error, error_size, "RES solver rejected step %d", step);
        }
        if (ok) {
            memcpy(video_latent, video_next,
                   video_count * sizeof(*video_latent));
            memcpy(audio_latent, audio_next,
                   audio_count * sizeof(*audio_latent));
            memcpy(old_video, video_denoised,
                   video_count * sizeof(*old_video));
            memcpy(old_audio, audio_denoised,
                   audio_count * sizeof(*old_audio));
            report(progress, progress_opaque, "denoise", step + 1,
                   dit->sigmas.steps);
        }
    }
    free(video_velocity); free(audio_velocity); free(video_denoised);
    free(audio_denoised); free(old_video); free(old_audio);
    free(video_next); free(audio_next);
    h3_gpu_profile_mark(dit->gpu, "RES denoise");
    return ok;
}

/* Held-out spatial/frame controls use the same channel scale. This measures
 * latent association, not identity or an absolute visual quality metric. */
static int audit_anchor_ab_slice(const h3_dit *dit, int step,
                                const float *sample, const float *velocity) {
    const char *dir = getenv("H3_PACKED_ANCHOR_AB_DIR");
    if (!dir || !*dir) return 1;
    char name[1024];
    const int z = snprintf(name,sizeof name,"%s/first-s%d.f32",dir,step);
    if (z<0 || (size_t)z>=sizeof name) return 0;
    FILE *f=fopen(name,"wbx");
    if (!f) return 0;
    const size_t hw=(size_t)dit->latent_h*dit->latent_w;
    const size_t tc=(size_t)dit->latent_t;
    int ok=1;
    for (size_t c=0; c<(size_t)VIDEO_CHANNELS && ok; ++c) {
        for (size_t j=0; j<hw && ok; ++j) {
            const size_t at=c*tc*hw+j;
            const float x=sample[at], v=velocity[at];
            const float data[3]={x,v,x-dit->sigmas.video[step]*v};
            ok=fwrite(data,sizeof(float),3,f)==3;
        }
    }
    if (fclose(f)) ok=0;
    return ok;
}
static void audit_predicted_anchor(const h3_dit *dit, int step,
                                  const float *sample, const float *velocity) {
    const size_t hw=(size_t)dit->latent_h*dit->latent_w;
    const size_t tc=(size_t)dit->latent_t;
    const size_t n=(size_t)VIDEO_CHANNELS*hw;
    const float sigma=dit->sigmas.video[step];
    const float *reference=dit->audit_condition_frame;
    double rr=0, xx=0, vv=0, clean0=0, cleanlast=0;
    double pre=0, post=0, last=0, shuffled=0;
    size_t finite=0;
    for (size_t c=0; c<(size_t)VIDEO_CHANNELS; ++c) {
        for (size_t j=0; j<hw; ++j) {
            const size_t first=c*tc*hw+j, end=first+(tc-1)*hw;
            const double ref=reference[c*hw+j], s=sample[first], v=velocity[first];
            const double x=s-sigma*v, z=sample[end]-sigma*velocity[end];
            const double wrong=reference[c*hw+(j+hw/2)%hw];
            if (!isfinite(x) || !isfinite(z) || !isfinite(ref)) continue;
            ++finite;
            rr+=ref*ref; xx+=s*s; vv+=v*v;
            clean0+=x*x; cleanlast+=z*z;
            pre+=s*ref; post+=x*ref; shuffled+=x*wrong; last+=z*ref;
        }
    }
    if (finite!=n || rr<=0 || xx<=0 || clean0<=0 || cleanlast<=0) {
        fprintf(stderr,"[h3-packed-anchor-audit] step=%d invalid finite=%zu total=%zu\n",
                step,finite,n);
        return;
    }
    fprintf(stderr,"[h3-packed-anchor-audit] step=%d sigma=%.9g n=%zu "
            "rms_ref=%.9g rms_in=%.9g rms_velocity=%.9g rms_x0=%.9g "
            "cos_input=%.9g cos_x0_first=%.9g cos_x0_shifted_ref=%.9g "
            "cos_x0_last=%.9g rel_x0_l2=%.9g\n",
            step,sigma,n,sqrt(rr/(double)n),sqrt(xx/(double)n),
            sqrt(vv/(double)n),sqrt(clean0/(double)n),
            pre/sqrt(xx*rr),post/sqrt(clean0*rr),shuffled/sqrt(clean0*rr),
            last/sqrt(cleanlast*rr),sqrt(fmax(clean0+rr-2*post,0.0)/rr));
}

int h3_dit_denoise_flow_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         h3_rng *video_rng, h3_rng *audio_rng,
                         char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!dit || !video_latent || !audio_latent || reuse_interval < 1 ||
        reuse_interval > 32 ||
        dit->sigmas.steps != h3_dit_schedule_steps(dit->schedule)) {
        fail(error, error_size, "invalid Euler denoising arguments");
        return 0;
    }
    const int renoise = video_rng && audio_rng;
    const char *raw_head = getenv("H3_PIKA_RAW_HEAD_F32");
    if (raw_head && !strcmp(raw_head, "1") && !renoise) {
        fail(error, error_size, "raw FP32 head requires packed host re-noise");
        return 0;
    }
    if ((video_rng != NULL) != (audio_rng != NULL) ||
        (renoise && (reuse_interval != 1 || h3_pred_mode()))) {
        fail(error, error_size, "Pika re-noising requires both RNGs, native velocity and all DiT evaluations");
        return 0;
    }
    const char *sign = getenv("H3_PIKA_NATIVE_CLEAN_VELOCITY");
    const int clean_velocity = sign && !strcmp(sign,"1");
    if (clean_velocity && (!renoise || !dit->gguf)) {
        fail(error,error_size,"Pika clean velocity is only supported with packed re-noise");
        return 0;
    }
    const char *control = getenv("H3_PIKA_MATCHED_EULER");
    const int euler_control = control && !strcmp(control, "1");
    if (euler_control && (!renoise || !clean_velocity || !raw_head ||
                          strcmp(raw_head, "1"))) {
        fail(error, error_size, "matched Pika Euler requires packed FP32 clean velocity and both RNG streams");
        return 0;
    }
    const int apply_renoise = renoise && !euler_control;
    if (euler_control)
        fprintf(stderr, "[h3-pika-matched-euler] preserve input setup and use Euler updates only\n");
    if (clean_velocity)
        fprintf(stderr,"[h3-pika-clean-velocity] x0 = sample + sigma * raw; both modalities\n");
    if (apply_renoise)
        fprintf(stderr, "h3: sampler=Pika flow re-noise, %d fresh intermediate draws per modality\n",
                dit->sigmas.steps - 1);
    if (!renoise && gpu_sampler_requested(dit))
        return denoise_euler_gpu(dit, video_latent, audio_latent,
                                 reuse_interval, progress, progress_opaque,
                                 preview, preview_opaque,
                                 error, error_size);
    uint8_t selected[H3_MAX_STEPS] = {0};
    int selected_count = h3_dit_reuse_schedule(
        dit->sigmas.steps, reuse_interval, selected, sizeof(selected));
    int custom_count = reuse_interval > 1 ?
        parse_reuse_steps(dit->sigmas.steps, selected) : 0;
    if (selected_count < 0 || custom_count < 0) {
        fail(error, error_size,
             "H3_REUSE_STEPS must be increasing and include 0 and %d",
             dit->sigmas.steps - 1);
        return 0;
    }
    if (custom_count > 0) selected_count = custom_count;
    if (reuse_interval > 1 && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: %s reuse schedule has %d evaluations\n",
                custom_count > 0 ? "custom" : "selected", selected_count);
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    if (h3_dump_dir() && !dit->dump_done) {
        /* CPU Euler sampler: host-side ladder taps. All taps in this mode
         * use the unpatched [c][t][h][w] element order (count x 1 shape). */
        dit->dump_active = 1;
        dit->dump_all = getenv("H3_DUMP_ALL") != NULL && strcmp(getenv("H3_DUMP_ALL"), "0") != 0;
        dit->dump_step = -1;
        dit->dump_block = 0;
        dit_dump_raw(dit, video_latent, video_count * sizeof(*video_latent),
                     "step0_denoise_input_latents",
                     (uint32_t)video_count, 1, "f32");
        /* R41 controlled comparison: the audio init participates in the
         * joint attention, so the oracle injection needs it too. */
        dit_dump_raw(dit, audio_latent, audio_count * sizeof(*audio_latent),
                     "step0_denoise_input_audio",
                     (uint32_t)audio_count, 1, "f32");
        char cpu_meta[512];
        snprintf(cpu_meta, sizeof(cpu_meta), "%s/meta.txt", h3_dump_dir());
        FILE *cpu_meta_file = fopen(cpu_meta, "wb");
        if (cpu_meta_file) {
            fprintf(cpu_meta_file, "cpu_sampler 1\nsteps %d\nlatent_c %d\n"
                    "latent_t %d\nlatent_h %d\nlatent_w %d\n"
                    "tap_order unpatched_c_t_h_w\n", dit->sigmas.steps,
                    VIDEO_CHANNELS, dit->latent_t, dit->latent_h,
                    dit->latent_w);
            for (int step = 0; step <= dit->sigmas.steps; step++) {
                fprintf(cpu_meta_file, "sigma_video %d %.10g\n", step,
                        dit->sigmas.video[step]);
                fprintf(cpu_meta_file, "sigma_audio %d %.10g\n", step,
                        dit->sigmas.audio[step]);
            }
            fclose(cpu_meta_file);
        }
    }
    float *video_velocity = malloc(video_count * sizeof(*video_velocity));
    float *audio_velocity = malloc(audio_count * sizeof(*audio_velocity));
    float *last_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*last_video)) : NULL;
    float *previous_video = reuse_interval > 1
        ? malloc(video_count * sizeof(*previous_video)) : NULL;
    float *last_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*last_audio)) : NULL;
    float *previous_audio = reuse_interval > 1
        ? malloc(audio_count * sizeof(*previous_audio)) : NULL;
    if (!video_velocity || !audio_velocity ||
        (reuse_interval > 1 &&
         (!last_video || !previous_video || !last_audio || !previous_audio))) {
        fail(error, error_size, "out of memory allocating Euler velocities");
        free(video_velocity);
        free(audio_velocity);
        free(last_video);
        free(previous_video);
        free(last_audio);
        free(previous_audio);
        return 0;
    }
    int ok = 1;
    int last_evaluated = -1;
    int previous_evaluated = -1;
    /* Ladder taps (s*_*) dump outside h3_dit_forward(); set dump_step per
     * sampler step so the selective H3_DUMP_STEPS gate sees the right step. */
    const char *sampler_taps = getenv("H3_DUMP_SAMPLER_ONLY");
    const int ladder_taps = dit->dump_active &&
        (dit->dump_all || (sampler_taps && !strcmp(sampler_taps, "1")));
    const char *teacher = getenv("H3_PIKA_TEACHER_LAST_STEP");
    int first_eval = 0, stop_eval = dit->sigmas.steps, teacher_clean = 0;
    if (teacher && !strcmp(teacher,"1")) {
        const char *video_file = getenv("H3_INIT_VIDEO_BIN");
        const char *audio_file = getenv("H3_PIKA_TEACHER_AUDIO_F32");
        if (!apply_renoise || !clean_velocity || !ladder_taps ||
            !video_file || !*video_file || !audio_file || !*audio_file) {
            fail(error,error_size,"teacher evaluation requires both diagnostic streams and real head taps");
            ok=0;
        } else {
            const char *idx = getenv("H3_PIKA_TEACHER_INDEX");
            char *end = NULL;
            long requested = idx ? strtol(idx, &end, 10) : dit->sigmas.steps - 1;
            if (requested < 0 || requested >= dit->sigmas.steps ||
                (idx && (idx == end || !end || *end))) {
                fail(error,error_size,"teacher index must name an existing evaluation knot");
                ok=0;
            } else {
                first_eval = (int)requested;
                stop_eval = first_eval + 1;
                teacher_clean = 1;
                fprintf(stderr,"[h3-pika-teacher] evaluation knot %d only, video %.9g audio %.9g; force clean output\n",
                        first_eval, dit->sigmas.video[first_eval], dit->sigmas.audio[first_eval]);
            }
        }
    }
    for (int step = first_eval; step < stop_eval && ok; step++) {
        report(progress, progress_opaque, "denoise", step, dit->sigmas.steps);
        dit->dump_step = step;
        int evaluate = selected[step];
        if (evaluate) {
            ok = h3_dit_forward(dit, step, video_latent, audio_latent,
                                video_velocity, audio_velocity,
                                error, error_size);
            if (ok && ladder_taps) {
                /* Ladder tap 1: raw DiT/model output before any
                 * prediction-mode conversion. */
                char tag[96];
                snprintf(tag, sizeof(tag), "s%d_model_raw_f32", step);
                dit_dump_raw(dit, video_velocity,
                             video_count * sizeof(*video_velocity),
                             tag, (uint32_t)video_count, 1, "f32");
            snprintf(tag, sizeof(tag), "s%d_audio_raw_f32", step);
            dit_dump_raw(dit, audio_velocity, audio_count * sizeof(*audio_velocity),
                         tag, (uint32_t)audio_count, 1, "f32");
            }
            if (ok && reuse_interval > 1) {
                if (last_evaluated >= 0) {
                    memcpy(previous_video, last_video,
                           video_count * sizeof(*previous_video));
                    memcpy(previous_audio, last_audio,
                           audio_count * sizeof(*previous_audio));
                    previous_evaluated = last_evaluated;
                }
                memcpy(last_video, video_velocity,
                       video_count * sizeof(*last_video));
                memcpy(last_audio, audio_velocity,
                       audio_count * sizeof(*last_audio));
                last_evaluated = step;
            }
        } else if (h3_pred_mode()) {
            /* eps mode: reuse the last evaluated output unchanged;
             * the extrapolation term models native velocity only. */
            memcpy(video_velocity, last_video,
                   video_count * sizeof(*video_velocity));
            memcpy(audio_velocity, last_audio,
                   audio_count * sizeof(*audio_velocity));
        } else {
            extrapolate_velocity(
                video_velocity, last_video, previous_video, video_count,
                dit->sigmas.video[step], dit->sigmas.video[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.video[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
            extrapolate_velocity(
                audio_velocity, last_audio, previous_audio, audio_count,
                dit->sigmas.audio[step], dit->sigmas.audio[last_evaluated],
                previous_evaluated >= 0
                    ? dit->sigmas.audio[previous_evaluated] : 0.0f,
                previous_evaluated >= 0);
        }
        if (ok && h3_pred_mode()) {
            /* eps mode: sample += (sigma_next - sigma) * output. */
            for (size_t index = 0; index < video_count; index++)
                video_velocity[index] = -video_velocity[index];
            for (size_t index = 0; index < audio_count; index++)
                audio_velocity[index] = -audio_velocity[index];
        }
        if (ok && ladder_taps) {
            /* Ladder tap 2: prediction after mode conversion (the exact
             * quantity Euler consumes). */
            char tag[96];
            snprintf(tag, sizeof(tag), "s%d_pred_f32", step);
            dit_dump_raw(dit, video_velocity,
                         video_count * sizeof(*video_velocity),
                         tag, (uint32_t)video_count, 1, "f32");
        }
        /* Pika raw FL2VA predicts x0-eps. Convert once for the native
           solver/audit contract, which uses eps-x0 and subtracts it. */
        if (ok && clean_velocity && !euler_control) {
            for (size_t j=0; j<video_count; ++j) video_velocity[j]=-video_velocity[j];
            for (size_t j=0; j<audio_count; ++j) audio_velocity[j]=-audio_velocity[j];
        }
        if (ok && apply_renoise && dit->audit_condition_frame) {
            audit_predicted_anchor(dit,step,video_latent,video_velocity);
            if (!audit_anchor_ab_slice(dit,step,video_latent,video_velocity)) {
                fail(error,error_size,"cannot write bounded anchor A/B slice");
                ok=0;
            }
        }
        if (ok) {
            ok = apply_renoise ? (
                 h3_flow_renoise_step(video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], teacher_clean ? 0.0f : dit->sigmas.video[step + 1], video_rng) &&
                 h3_flow_renoise_step(audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], teacher_clean ? 0.0f : dit->sigmas.audio[step + 1], audio_rng)) :
                 h3_euler_velocity_step(
                     video_latent, video_velocity, video_count,
                     dit->sigmas.video[step], dit->sigmas.video[step + 1]) &&
                 h3_euler_velocity_step(
                     audio_latent, audio_velocity, audio_count,
                     dit->sigmas.audio[step], dit->sigmas.audio[step + 1]);
            if (!ok) fail(error, error_size,
                          "%s solver rejected step %d", apply_renoise ? "Pika" : "Euler", step);
        }
        if (ok && ladder_taps) {
            /* Ladder tap 3: updated latent after the Euler step. */
            char tag[96];
            snprintf(tag, sizeof(tag), "s%d_latent_after_%s_f32", step, apply_renoise ? "renoise" : "euler");
            dit_dump_raw(dit, video_latent,
                         video_count * sizeof(*video_latent),
                         tag, (uint32_t)video_count, 1, "f32");
            snprintf(tag, sizeof(tag), "s%d_audio_after_%s_f32", step,
                     apply_renoise ? "renoise" : "euler");
            dit_dump_raw(dit, audio_latent, audio_count * sizeof(*audio_latent),
                         tag, (uint32_t)audio_count, 1, "f32");
        }
        if (ok && preview &&
            preview(step + 1, dit->sigmas.steps, video_latent, video_count,
                    preview_opaque)) {
            fail(error, error_size, "denoising preview stopped at step %d",
                 step + 1);
            ok = 0;
        }
        if (ok) report(progress, progress_opaque, "denoise", step + 1,
                       dit->sigmas.steps);
    }
    if (dit->dump_active) {
        if (ladder_taps)
            dit_dump_raw(dit, video_latent,
                         video_count * sizeof(*video_latent),
                         "video_latent_final_f32",
                         (uint32_t)video_count, 1, "f32");
        dit->dump_active = 0;
    }
    free(video_velocity);
    free(audio_velocity);
    free(last_video);
    free(previous_video);
    free(last_audio);
    free(previous_audio);
    h3_gpu_profile_mark(dit->gpu, apply_renoise ? "Pika renoise denoise" : "Euler denoise");
    return ok;
}

int h3_dit_denoise_euler_preview(
                         h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         h3_dit_preview preview, void *preview_opaque,
                         char *error, size_t error_size) {
    return h3_dit_denoise_flow_preview(dit, video_latent, audio_latent,
            reuse_interval, progress, progress_opaque, preview, preview_opaque,
            NULL, NULL, error, error_size);
}

int h3_dit_denoise_euler(h3_dit *dit, float *video_latent,
                         float *audio_latent, int reuse_interval,
                         h3_dit_progress progress, void *progress_opaque,
                         char *error, size_t error_size) {
    return h3_dit_denoise_euler_preview(
        dit, video_latent, audio_latent, reuse_interval,
        progress, progress_opaque, NULL, NULL, error, error_size);
}

void h3_dit_free(h3_dit *dit) {
    if (!dit) return;
    int steps = h3_dit_schedule_steps(dit->schedule);
    if (dit->row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->row_maps[step]);
    if (dit->reduced_row_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->reduced_row_maps[step]);
    if (dit->final_audio_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_audio_maps[step]);
    if (dit->final_video_maps) for (int step = 0; step < steps; step++)
        h3_gpu_tensor_free(dit->final_video_maps[step]);
    free(dit->row_maps);
    free(dit->reduced_row_maps);
    free(dit->final_audio_maps);
    free(dit->final_video_maps);
    for (size_t slot = 0; slot < 4; slot++)
        free_tensor(&dit->had_tensors[slot]);
    free_tensor(&dit->refined_text);
    free_tensor(&dit->rope_cos);
    free_tensor(&dit->rope_sin);
    free_tensor(&dit->reduced_rope_cos);
    free_tensor(&dit->reduced_rope_sin);
    free_tensor(&dit->video_patch_w); free_tensor(&dit->video_patch_b);
    free_tensor(&dit->audio_patch_w); free_tensor(&dit->audio_patch_b);
    for (unsigned block = 0; block < H3_DIT_BLOCKS; block++)
        free_block(&dit->blocks[block]);
    free_block(&dit->stream_slots[0]);
    free_block(&dit->stream_slots[1]);
    free_tensor(&dit->final_norm);
    free_tensor(&dit->final_video_w); free_tensor(&dit->final_video_b);
    free_tensor(&dit->final_audio_w); free_tensor(&dit->final_audio_b);
#define FREE(field) free_tensor(&dit->field)
    if (dit->activation_aliases) {
        dit->attention_heads = NULL;
        dit->mod_mlp = NULL;
    }
    FREE(video_input); FREE(audio_input);
    FREE(video_projected_f32); FREE(audio_projected_f32);
    FREE(video_projected); FREE(audio_projected);
    FREE(video_projection_map); FREE(audio_projection_map); FREE(hidden);
    FREE(core_input); FREE(core_residual);
    FREE(mod_attention); FREE(qkv); FREE(query); FREE(key); FREE(value);
    FREE(attention_heads); FREE(attention_output);
    FREE(sol_pooled); FREE(sol_scores); FREE(sol_thresholds);
    FREE(sol_sel_offsets); FREE(sol_sel_indices);
    FREE(token_pool_pairs); FREE(token_baseline_indices);
    FREE(token_expand_parents); FREE(token_original); FREE(mod_mlp); FREE(fc1);
    FREE(activated); FREE(mlp_output); FREE(int8_activation);
    FREE(int8_activation_scales); FREE(final_audio_input);
    FREE(final_video_input); FREE(final_audio_inverse);
    FREE(final_video_inverse); FREE(final_audio_norm); FREE(final_video_norm);
    FREE(final_audio_f32); FREE(final_video_f32); FREE(audio_output);
    FREE(video_output);
    FREE(audio_output_bf16); FREE(video_output_bf16);
    FREE(previous_audio_velocity); FREE(previous_video_velocity);
#undef FREE
    if (dit->gguf != NULL) {
        h3_weights_set_gguf_fallback(NULL);
        h3_dit_gguf_free(dit->gguf);
        dit->gguf = NULL;
    }
    if (dit->gguf_metal != NULL) {
        h3_gguf_metal_ctx_destroy(dit->gguf_metal);
        dit->gguf_metal = NULL;
    }
    h3_dit_schedule_free(dit->schedule);
    if (dit->ssd_streaming && getenv("H3_PROFILE")) {
        double gib = (double)dit->stream_bytes / (1024.0 * 1024.0 * 1024.0);
        fprintf(stderr,
                "h3: BF16 SSD stream %.3f GiB read in %.3fs (%.3f GiB/s), "
                "unhidden wait %.3fs\n",
                gib, dit->stream_read_seconds,
                dit->stream_read_seconds > 0.0
                    ? gib / dit->stream_read_seconds : 0.0,
                dit->stream_wait_seconds);
    }
    h3_lora_free(dit->lora);
    h3_lora_free(dit->packed_lora_probe);
    h3_gpu_free(dit->gpu);
    h3_weight_store_free(dit->weights);
    h3_layout_free(&dit->layout);
    free(dit->audit_condition_frame);
    free(dit);
}

static int video_shape(int channels, int time, int height, int width,
                       size_t *latent_count, size_t *row_count) {
    if (channels < 1 || time < 1 || height < 2 || width < 2 ||
        height % 2 || width % 2) return 0;
    size_t c = (size_t)channels, t = (size_t)time;
    size_t h = (size_t)height, w = (size_t)width;
    if (c > SIZE_MAX / t || c * t > SIZE_MAX / h ||
        c * t * h > SIZE_MAX / w) return 0;
    *latent_count = c * t * h * w;
    *row_count = t * (h / 2) * (w / 2) * c * 4;
    return 1;
}

int h3_dit_patchify_video(const float *latent, int channels, int time,
                          int height, int width, float *rows,
                          size_t row_elements) {
    size_t latent_count, expected;
    if (!latent || !rows ||
        !video_shape(channels, time, height, width, &latent_count, &expected) ||
        row_elements != expected || latent_count != expected) return 0;
    size_t output = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t input = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            rows[output++] = latent[input];
                        }
    return output == row_elements;
}

int h3_dit_unpatchify_video(const float *rows, int channels, int time,
                            int height, int width, float *latent,
                            size_t latent_elements) {
    size_t expected, row_count;
    if (!rows || !latent ||
        !video_shape(channels, time, height, width, &expected, &row_count) ||
        latent_elements != expected || row_count != expected) return 0;
    size_t input = 0;
    for (int t = 0; t < time; t++)
        for (int h = 0; h < height; h += 2)
            for (int w = 0; w < width; w += 2)
                for (int c = 0; c < channels; c++)
                    for (int dh = 0; dh < 2; dh++)
                        for (int dw = 0; dw < 2; dw++) {
                            size_t output = (((size_t)c * (size_t)time +
                                (size_t)t) * (size_t)height + (size_t)(h + dh)) *
                                (size_t)width + (size_t)(w + dw);
                            latent[output] = rows[input++];
                        }
    return input == row_count;
}

int h3_dit_pack_audio(const float *latent, int channels, int time,
                      float *rows, size_t row_elements) {
    if (!latent || !rows || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        row_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t output = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t input = ((size_t)channel * 2 + (size_t)stream) *
                               (size_t)time + (size_t)t;
                rows[output++] = latent[input];
            }
    return output == row_elements;
}

int h3_dit_unpack_audio(const float *rows, int channels, int time,
                        float *latent, size_t latent_elements) {
    if (!rows || !latent || channels < 1 || time < 1 ||
        (size_t)channels > SIZE_MAX / (2 * (size_t)time) ||
        latent_elements != (size_t)channels * 2 * (size_t)time) return 0;
    size_t input = 0;
    for (int stream = 0; stream < 2; stream++)
        for (int t = 0; t < time; t++)
            for (int channel = 0; channel < channels; channel++) {
                size_t output = ((size_t)channel * 2 + (size_t)stream) *
                                (size_t)time + (size_t)t;
                latent[output] = rows[input++];
            }
    return input == latent_elements;
}
