#include "h3_weights.h"

#include <dirent.h>
#include <math.h>
#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3_dit_gguf.h"
#include "h3_te_gguf.h"

struct h3_weight_store {
    h3_st_header *headers;
    size_t count;
};

static void fail(char *error, size_t error_size, const char *format, ...);

/* Unified loader fallback (R01): when a GGUF binding is registered, a
   tensor the safetensors store cannot answer widens from the GGUF file
   instead of failing, so TE/VAE/DiT share one load interface.  IQ1_S
   matmul weights deliberately refuse to widen: they stay packed and the
   engine forward routes them through the resident Metal GGUF kernel. */
static const h3_dit_gguf *g_gguf_fallback;

void h3_weights_set_gguf_fallback(const void *gguf) {
    g_gguf_fallback = (const h3_dit_gguf *)gguf;
}

static int gguf_fallback_iq1s(const char *name) {
    const h3_dit_gguf_entry *entry =
        g_gguf_fallback ? h3_dit_gguf_find(g_gguf_fallback, name) : NULL;
    return entry && entry->disp == H3_GGUF_DISP_IQ1S_METAL;
}

int h3_weights_gguf_packed_iq1s(const char *name) {
    return gguf_fallback_iq1s(name);
}

/* R10-iter: second GGUF binding for the text encoder (H3_TE_GGUF_DIR
   path in h3.c).  The DiT fallback above answers engine-registry names;
   this one answers the HF-style TE names after aliasing. */
static const h3_dit_gguf *g_te_gguf_fallback;

void h3_weights_set_te_gguf_fallback(const void *binding) {
    g_te_gguf_fallback = (const h3_dit_gguf *)binding;
}

/* HF(Qwen-style) -> GGUF(llama-style) tensor-name alias for the TE
   adapter.  Mirrors convert_hf_to_gguf's mapping, including the swap:
   the pre-attention norm lives in attn_norm, the post-attention one in
   ffn_norm.  Returns 1 with *out filled, 0 when there is no TE alias. */
int h3_te_gguf_map_name(const char *engine_name, char *out, size_t cap) {
    static const struct {
        const char *hf_tail;
        const char *gguf_tail;
    } tails[] = {
        {"self_attn.q_proj.weight", "attn_q.weight"},
        {"self_attn.k_proj.weight", "attn_k.weight"},
        {"self_attn.v_proj.weight", "attn_v.weight"},
        {"self_attn.o_proj.weight", "attn_output.weight"},
        {"self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"input_layernorm.weight", "attn_norm.weight"},
        {"post_attention_layernorm.weight", "ffn_norm.weight"},
        {"mlp.gate_proj.weight", "ffn_gate.weight"},
        {"mlp.up_proj.weight", "ffn_up.weight"},
        {"mlp.down_proj.weight", "ffn_down.weight"},
    };
    if (!engine_name || !out || cap == 0u) return 0;
    if (strcmp(engine_name, "model.language_model.embed_tokens.weight") == 0)
        return snprintf(out, cap, "token_embd.weight") < (int)cap;
    if (strcmp(engine_name, "model.language_model.norm.weight") == 0)
        return snprintf(out, cap, "output_norm.weight") < (int)cap;
    unsigned layer;
    char tail[128];
    if (sscanf(engine_name, "model.language_model.layers.%u.%127s",
               &layer, tail) != 2)
        return 0;
    for (size_t i = 0; i < sizeof(tails) / sizeof(tails[0]); i++) {
        if (strcmp(tail, tails[i].hf_tail) == 0)
            return snprintf(out, cap, "blk.%u.%s", layer,
                            tails[i].gguf_tail) < (int)cap;
    }
    return 0;
}

static h3_gpu_tensor *gguf_fallback_tensor(const char *name, h3_gpu *gpu,
                                           int ndim, const uint64_t *shape,
                                           int want_bf16,
                                           char *error, size_t error_size) {
    const h3_dit_gguf *binding = g_gguf_fallback;
    const h3_dit_gguf_entry *entry =
        binding ? h3_dit_gguf_find(binding, name) : NULL;
    if (!entry && g_te_gguf_fallback) {
        char mapped[192];
        if (h3_te_gguf_map_name(name, mapped, sizeof mapped)) {
            const h3_dit_gguf_entry *te =
                h3_dit_gguf_find(g_te_gguf_fallback, mapped);
            if (te) { entry = te; binding = g_te_gguf_fallback; }
        }
    }
    if (!entry) return NULL;
    /* R51 provenance: every widened GGUF answer logs once per name so a
     * run log proves which weights the GGUF actually served. */
    if (getenv("H3_GGUF_PROVENANCE")) {
        static int provenance_on = 1;
        if (provenance_on) {
            fprintf(stderr, "h3 provenance: GGUF-first widen %s (disp=%d)\n",
                    name, (int)entry->disp);
        }
    }
    if (entry->disp == H3_GGUF_DISP_IQ1S_METAL) {
        fail(error, error_size,
             "weight %s is IQ1_S: it must stay packed for the GGUF "
             "Metal forward path", name);
        return NULL;
    }
    uint64_t rows = shape[0];
    uint64_t columns = ndim == 1 ? 1 : (ndim == 2 ? shape[1] : 0);
    if ((ndim != 1 && ndim != 2) || !columns ||
        entry->rows != rows || entry->cols != columns) {
        fail(error, error_size,
             "GGUF fallback shape mismatch for %s (engine wants %dD "
             "%llu x %llu, GGUF registry has %llu x %llu)", name, ndim,
             (unsigned long long)rows, (unsigned long long)columns,
             (unsigned long long)entry->rows,
             (unsigned long long)entry->cols);
        return NULL;
    }
    size_t elements = (size_t)rows * (size_t)columns;
    /* The TE adapter also answers token_embd (151936 x 5120 = 778M
       elements): widening it costs ~3.4 GB host f32 + 1.6 GB bf16
       transiently; keep that headroom only for the TE binding.
       R51 mixed-type GGUFs (LoRA folds): the 4 block linears can be stored
       F16 (21504 x 5376 = 115M elements, ~0.5 GB f32 + 0.25 GB bf16 per
       tensor, streamed one tensor at a time by the loader) — allow the DiT
       binding the same headroom as the TE.  Memory stays bounded: the
       transient host buffers are freed immediately after upload. */
    if (elements > (binding == g_te_gguf_fallback || binding == g_gguf_fallback
                       ? (820u << 20)
                       : (64u << 20))) {
        fail(error, error_size, "GGUF fallback tensor %s too large (%zu)",
             name, elements);
        return NULL;
    }
    float *host = malloc(elements * sizeof(float));
    if (!host) {
        fail(error, error_size, "out of memory widening GGUF weight %s",
             name);
        return NULL;
    }
    int ok = h3_dit_gguf_expand_f32(binding, entry->engine_name,
                                    host, elements, error, error_size);
    if (!ok) { free(host); return NULL; }
    h3_gpu_tensor *result = NULL;
    if (want_bf16) {
        uint16_t *bf = malloc(elements * sizeof(uint16_t));
        if (!bf) {
            fail(error, error_size, "out of memory converting %s", name);
            free(host);
            return NULL;
        }
        for (size_t index = 0; index < elements; index++) {
            uint32_t bits;
            memcpy(&bits, &host[index], sizeof bits);
            /* round-to-nearest-even into bf16, matching the Metal kernels */
            bits += 0x7fffu + ((bits >> 16) & 1u);
            bf[index] = (uint16_t)(bits >> 16);
        }
        result = h3_gpu_tensor_from_bf16(gpu, bf, elements);
        free(bf);
    } else {
        result = h3_gpu_tensor_from_f32(gpu, host, elements);
    }
    free(host);
    if (!result)
        fail(error, error_size, "cannot upload GGUF weight %s: %s", name,
             h3_gpu_error(gpu));
    return result;
}

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int safetensors_name(const char *name) {
    static const char suffix[] = ".safetensors";
    size_t length = strlen(name);
    return length > sizeof(suffix) - 1 &&
           strcmp(name + length - (sizeof(suffix) - 1), suffix) == 0;
}

static int compare_paths(const void *left, const void *right) {
    const char *const *a = left;
    const char *const *b = right;
    return strcmp(*a, *b);
}

static void free_paths(char **paths, size_t count) {
    if (!paths) return;
    for (size_t index = 0; index < count; index++) free(paths[index]);
    free(paths);
}

h3_weight_store *h3_weight_store_open(const char *directory,
                                      char *error, size_t error_size) {
    if (!directory || !*directory) {
        fail(error, error_size, "weight directory is required");
        return NULL;
    }
    DIR *stream = opendir(directory);
    if (!stream) {
        fail(error, error_size, "cannot open weight directory: %s", directory);
        return NULL;
    }
    char **paths = NULL;
    size_t count = 0;
    size_t capacity = 0;
    struct dirent *entry;
    while ((entry = readdir(stream)) != NULL) {
        if (!safetensors_name(entry->d_name)) continue;
        if (count == capacity) {
            size_t next = capacity ? capacity * 2 : 8;
            char **grown = realloc(paths, next * sizeof(*grown));
            if (!grown) {
                fail(error, error_size, "out of memory listing weight shards");
                closedir(stream);
                free_paths(paths, count);
                return NULL;
            }
            paths = grown;
            capacity = next;
        }
        size_t length = strlen(directory) + strlen(entry->d_name) + 2;
        paths[count] = malloc(length);
        if (!paths[count]) {
            fail(error, error_size, "out of memory resolving a weight shard");
            closedir(stream);
            free_paths(paths, count);
            return NULL;
        }
        snprintf(paths[count], length, "%s/%s", directory, entry->d_name);
        count++;
    }
    closedir(stream);
    if (!count && getenv("H3_GGUF_MODEL")) {
        /* GGUF-backed transformer dirs carry no safetensors by design:
           every DiT weight arrives through the GGUF fallback (or stays
           packed IQ1_S in the Metal path).  Open an empty store so the
           TE/VAE/DiT code keeps one interface. */
        free_paths(paths, count);
        h3_weight_store *empty = calloc(1, sizeof *empty);
        if (!empty) {
            fail(error, error_size, "out of memory opening %s", directory);
            return NULL;
        }
        return empty;
    }
    if (!count) {
        fail(error, error_size, "no safetensors shards in %s", directory);
        free(paths);
        return NULL;
    }
    qsort(paths, count, sizeof(*paths), compare_paths);
    h3_weight_store *store = calloc(1, sizeof(*store));
    if (!store) {
        fail(error, error_size, "out of memory creating weight store");
        free_paths(paths, count);
        return NULL;
    }
    store->headers = calloc(count, sizeof(*store->headers));
    if (!store->headers) {
        fail(error, error_size, "out of memory allocating weight headers");
        free(store);
        free_paths(paths, count);
        return NULL;
    }
    store->count = count;
    for (size_t index = 0; index < count; index++) {
        char detail[384];
        if (!h3_st_read_header(paths[index], &store->headers[index], detail,
                               sizeof(detail))) {
            fail(error, error_size, "%s", detail);
            free_paths(paths, count);
            h3_weight_store_free(store);
            return NULL;
        }
    }
    free_paths(paths, count);
    return store;
}

void h3_weight_store_free(h3_weight_store *store) {
    if (!store) return;
    for (size_t index = 0; index < store->count; index++) {
        h3_st_free_header(&store->headers[index]);
    }
    free(store->headers);
    free(store);
}

size_t h3_weight_store_shards(const h3_weight_store *store) {
    return store ? store->count : 0;
}

const h3_st_tensor *h3_weight_find(const h3_weight_store *store,
                                   const char *name,
                                   const h3_st_header **header) {
    if (header) *header = NULL;
    if (!store || !name) return NULL;
    for (size_t index = 0; index < store->count; index++) {
        const h3_st_tensor *tensor = h3_st_find(&store->headers[index], name);
        if (tensor) {
            if (header) *header = &store->headers[index];
            return tensor;
        }
    }
    /* Comfy-Org single-file checkpoints drop the language-model prefix
       and nest the visual tower one level less: try those spellings as
       aliases so the directory layout and the single-file layout share
       one consumer code path. */
    char alias[256];
    static const struct { const char *from, *to; } aliases[] = {
        { "model.language_model.", "model." },
        { "model.visual.", "visual." },
        { "model.", "model.language_model." },
        { "visual.", "model.visual." },
    };
    for (size_t a = 0; a < sizeof(aliases) / sizeof(aliases[0]); a++) {
        size_t flen = strlen(aliases[a].from);
        if (strncmp(name, aliases[a].from, flen)) continue;
        if (snprintf(alias, sizeof(alias), "%s%s", aliases[a].to, name + flen)
                >= (int)sizeof(alias)) break;
        for (size_t index = 0; index < store->count; index++) {
            const h3_st_tensor *tensor = h3_st_find(&store->headers[index], alias);
            if (tensor) {
                if (header) *header = &store->headers[index];
                return tensor;
            }
        }
        break;
    }
    return NULL;
}

int h3_weight_is_quantized(const h3_weight_store *store, const char *name) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    char sidecar[1024];
    if (!tensor || (tensor->dtype != H3_DTYPE_I8 &&
                    tensor->dtype != H3_DTYPE_U8)) return 0;
    /* Comfy files key sidecars by stem: <stem>.weight + <stem>_scale +
       <stem>_quant...  actually <stem>.weight_scale / <stem>.comfy_quant;
       accept the appended spelling too. */
    if (strlen(name) > 7 && !strcmp(name + strlen(name) - 7, ".weight")) {
        char stem[1024];
        snprintf(stem, sizeof stem, "%.*s",
                 (int)(strlen(name) - 7), name);
        snprintf(sidecar, sizeof sidecar, "%s.comfy_quant", stem);
        if (h3_weight_find(store, sidecar, &header)) return 1;
    }
    snprintf(sidecar, sizeof sidecar, "%s.comfy_quant", name);
    return h3_weight_find(store, sidecar, &header) != NULL;
}

static int sidecar_name_for(const char *name, char *sidecar, size_t size) {
    size_t length = strlen(name);
    if (length > 7 && !strcmp(name + length - 7, ".weight")) {
        snprintf(sidecar, size, "%.*s.comfy_quant", (int)(length - 7), name);
        if (length + 14 >= size) return -1;
        return 1;
    }
    snprintf(sidecar, size, "%s.comfy_quant", name);
    return 0;
}

int h3_weight_quant_info(const h3_weight_store *store, const char *name,
                         uint32_t *groupsize, int *convrot,
                         char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = NULL;
    char sidecar[1024];
    int tried = sidecar_name_for(name, sidecar, sizeof sidecar);
    tensor = h3_weight_find(store, sidecar, &header);
    if (!tensor && tried == 1) {
        snprintf(sidecar, sizeof sidecar, "%s.comfy_quant", name);
        tensor = h3_weight_find(store, sidecar, &header);
    }
    if (!tensor) {
        fail(error, error_size, "quantized weight lacks sidecar: %s", name);
        return 0;
    }
    if (tensor->dtype != H3_DTYPE_U8 && tensor->dtype != H3_DTYPE_I8) {
        fail(error, error_size, "sidecar %s has dtype %s", sidecar,
             h3_dtype_name(tensor->dtype));
        return 0;
    }
    uint64_t bytes = tensor->data_end - tensor->data_begin;
    if (!bytes || bytes > 4096) {
        fail(error, error_size, "sidecar %s has %llu bytes", sidecar,
             (unsigned long long)bytes);
        return 0;
    }
    char buffer[4097];
    FILE *stream = fopen(header->path, "rb");
    if (!stream) {
        fail(error, error_size, "cannot open %s: %s", header->path,
             strerror(errno));
        return 0;
    }
    size_t read = 0;
    if (fseeko(stream, (off_t)tensor->file_offset, SEEK_SET) == 0)
        read = fread(buffer, 1, (size_t)bytes, stream);
    fclose(stream);
    if (read != (size_t)bytes) {
        fail(error, error_size, "cannot read sidecar %s", sidecar);
        return 0;
    }
    buffer[bytes] = '\0';
    /* Gate: this engine only consumes Comfy int8_tensorwise payloads. */
    if (!strstr(buffer, "\"format\"") || !strstr(buffer, "int8_tensorwise")) {
        fail(error, error_size, "unsupported quant format for %s: %s", name,
             buffer);
        return 0;
    }
    int convrot_true = strstr(buffer, "\"convrot\": true") ||
                       strstr(buffer, "\"convrot\":true");
    uint32_t group = 0;
    const char *key = strstr(buffer, "convrot_groupsize");
    if (key) {
        key = strchr(key, ':');
        if (key) group = (uint32_t)strtoul(key + 1, NULL, 10);
    }
    if (convrot_true) {
        if (!group || (group & (group - 1)) || group > 256) {
            fail(error, error_size,
                 "convrot sidecar for %s lacks a usable groupsize: %s", name,
                 buffer);
            return 0;
        }
        *convrot = 1;
        *groupsize = group;
        return 1;
    }
    *convrot = 0;
    *groupsize = 0;
    return 1;
}


/* ---- R64: NVFP4-AWQ payloads -------------------------------------------
 * The released Comfy NVFP4 text encoder stores, per linear:
 *   <stem>.weight           U8  [rows, cols/2]  two E2M1 codes per byte,
 *                                               high nibble first
 *   <stem>.weight_scale     F8_E4M3            block=16, cuBLAS 128x4
 *                                              blocked (tiled) layout
 *   <stem>.weight_scale_2   F32  scalar
 *   <stem>.pre_quant_scale  BF16 [cols]        optional AWQ smoothing factor
 * Semantics (verified against the bf16 text encoder, tools/probe_nvfp4_te.py,
 * cos 0.9943 / 0.9856):
 *   W[r,c] = e2m1(code) * weight_scale[r, c/16] * weight_scale_2
 *            * pre_quant_scale[c]
 * i.e. the file carries W/s, so multiplying by s yields the deployable weight
 * and no activation rescaling is needed at run time. */

static inline float h3_bf16_to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static inline uint16_t h3_f32_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding) >> 16);
}

static const float h3_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float h3_e4m3_to_f32(uint8_t value) {
    int sign = (value >> 7) & 1;
    int exponent = (value >> 3) & 0xF;
    int mantissa = value & 7;
    float out;
    if (exponent == 0) out = (float)mantissa * (1.0f / 512.0f);
    else out = ldexpf(1.0f + (float)mantissa / 8.0f, exponent - 7);
    return sign ? -out : out;
}

/* Inverse of comfy_kitchen.float_utils.to_blocked for a (rows, cols) matrix. */
static void nvfp4_unblock(const uint8_t *blocked, uint32_t rows,
                          uint32_t cols, float *out) {
    uint32_t row_blocks = (rows + 127u) / 128u;
    uint32_t col_blocks = (cols + 3u) / 4u;
    for (uint32_t rb = 0; rb < row_blocks; rb++)
        for (uint32_t cb = 0; cb < col_blocks; cb++)
            for (uint32_t r = 0; r < 128u; r++)
                for (uint32_t c = 0; c < 4u; c++) {
                    uint32_t row = rb * 128u + r;
                    uint32_t col = cb * 4u + c;
                    if (row >= rows || col >= cols) continue;
                    /* comfy's to_blocked transposes an (N,32,4,4) view to
                       (N,4,32,4) and then materialises it as
                       (nrb, ncb, 4, 32, 4); element (rb, cb, r, c) therefore
                       lives at ((rb*ncb+cb)*32 + r%32)*16 + (r/32)*4 + c. */
                    size_t index = (((size_t)rb * col_blocks + cb) * 32u +
                                    (uint32_t)(r % 32u)) * 16u +
                                   (size_t)(r / 32u) * 4u + c;
                    out[(size_t)row * cols + col] = h3_e4m3_to_f32(blocked[index]);
                }
}

static int sidecar_format_contains(const h3_weight_store *store,
                                   const char *name, const char *needle) {
    const h3_st_header *header = NULL;
    char sidecar[1024];
    /* Resolve the weight first: single-file checkpoints drop the
       language-model prefix, and the sidecars use the on-disk spelling. */
    const h3_st_tensor *weight = h3_weight_find(store, name, &header);
    const char *canonical = weight ? weight->name : name;
    sidecar_name_for(canonical, sidecar, sizeof sidecar);
    const h3_st_tensor *tensor = h3_weight_find(store, sidecar, &header);
    if (!tensor) return 0;
    uint64_t bytes = tensor->data_end - tensor->data_begin;
    if (!bytes || bytes > 4096) return 0;
    char buffer[4097];
    if (h3_st_read_data(header, tensor, buffer, (size_t)bytes, NULL,
                        0) != 1) return 0;
    buffer[bytes] = '\0';
    return strstr(buffer, needle) != NULL;
}

static h3_gpu_tensor *nvfp4_load_bf16(const h3_weight_store *store,
                                      h3_gpu *gpu, const char *name,
                                      uint64_t rows, uint64_t cols,
                                      char *error, size_t error_size) {
    const h3_st_header *header = NULL;
    const h3_st_tensor *weight = h3_weight_find(store, name, &header);
    if (!weight || weight->dtype != H3_DTYPE_U8) {
        fail(error, error_size, "%s: nvfp4 weight missing", name);
        return NULL;
    }
    uint64_t weight_bytes = weight->data_end - weight->data_begin;
    if (weight_bytes != rows * (cols / 2u)) {
        fail(error, error_size, "%s: nvfp4 weight has %llu bytes, expected %llu",
             name, (unsigned long long)weight_bytes,
             (unsigned long long)(rows * (cols / 2u)));
        return NULL;
    }
    char stem[1024], scale_name[1024], scale2_name[1024], pre_name[1024];
    const char *canonical = weight->name ? weight->name : name;
    size_t canonical_length = strlen(canonical);
    if (canonical_length <= 7) {
        fail(error, error_size, "%s: malformed nvfp4 tensor name", name);
        return NULL;
    }
    snprintf(stem, sizeof stem, "%.*s", (int)(canonical_length - 7), canonical);
    snprintf(scale_name, sizeof scale_name, "%s.weight_scale", stem);
    snprintf(scale2_name, sizeof scale2_name, "%s.weight_scale_2", stem);
    snprintf(pre_name, sizeof pre_name, "%s.pre_quant_scale", stem);
    const h3_st_header *scale_header = NULL, *scale2_header = NULL,
        *pre_header = NULL;
    const h3_st_tensor *scale = h3_weight_find(store, scale_name, &scale_header);
    const h3_st_tensor *scale2 = h3_weight_find(store, scale2_name,
                                                &scale2_header);
    if (!scale || !scale2 || scale2->dtype != H3_DTYPE_F32) {
        fail(error, error_size, "%s: nvfp4 sidecars missing", name);
        return NULL;
    }
    const h3_st_tensor *pre = h3_weight_find(store, pre_name, &pre_header);
    uint8_t *codes = malloc((size_t)weight_bytes);
    size_t scale_bytes = (size_t)(scale->data_end - scale->data_begin);
    uint8_t *scale_raw = malloc(scale_bytes);
    float scale2_value = 0.0f;
    float *scales = NULL;
    uint16_t *pre_raw = NULL;
    float *output = NULL;
    h3_gpu_tensor *tensor = NULL;
    uint64_t scale_rows = scale->shape[0], scale_cols = scale->shape[1];
    uint64_t blocks = cols / 16u;
    uint64_t expected_cols = (blocks + 3u) / 4u * 4u;
    if (!codes || !scale_raw) {
        fail(error, error_size, "%s: out of memory reading nvfp4 payload", name);
        goto done;
    }
    if (h3_st_read_data(header, weight, codes, (size_t)weight_bytes, error,
                        error_size) != 1 ||
        h3_st_read_data(scale_header, scale, scale_raw, scale_bytes, error,
                        error_size) != 1 ||
        h3_st_read_data(scale2_header, scale2, &scale2_value,
                        sizeof scale2_value, error, error_size) != 1)
        goto done;
    if (scale_rows < rows || scale_cols < expected_cols) {
        fail(error, error_size, "%s: nvfp4 scale shape %llux%llu too small",
             name, (unsigned long long)scale_rows,
             (unsigned long long)scale_cols);
        goto done;
    }
    scales = malloc((size_t)(rows * 1u) * (size_t)blocks * sizeof(*scales));
    pre_raw = malloc((size_t)cols * sizeof(*pre_raw));
    output = malloc((size_t)(rows * cols) * sizeof(*output));
    if (!scales || !pre_raw || !output) {
        fail(error, error_size, "%s: out of memory dequantizing nvfp4", name);
        goto done;
    }
    /* The stored scale tensor is the padded blocked layout: unblock it into a
       compact rows x (cols/16 rounded up to 4) float table. */
    nvfp4_unblock(scale_raw, (uint32_t)rows, (uint32_t)blocks, scales);
    if (pre) {
        if (pre->dtype != H3_DTYPE_BF16 ||
            h3_st_tensor_elements(pre) != cols) {
            fail(error, error_size, "%s: nvfp4 pre_quant_scale mismatch", name);
            goto done;
        }
        if (h3_st_read_data(pre_header, pre, pre_raw,
                            (size_t)cols * sizeof(*pre_raw), error,
                            error_size) != 1)
            goto done;
    }
    for (uint64_t row = 0; row < rows; row++) {
        const uint8_t *row_codes = codes + (size_t)row * (cols / 2u);
        const float *row_scales = scales + (size_t)row * blocks;
        float *row_out = output + (size_t)row * cols;
        for (uint64_t block = 0; block < blocks; block++) {
            float block_scale = row_scales[block] * scale2_value;
            for (uint64_t inner = 0; inner < 16; inner++) {
                uint64_t column = block * 16u + inner;
                uint8_t byte = row_codes[column >> 1];
                uint8_t code = (column & 1u) ? (byte & 0x0F) : (byte >> 4);
                float value = h3_e2m1[code] * block_scale;
                if (pre) value *= h3_bf16_to_f32(pre_raw[column]);
                row_out[column] = value;
            }
        }
    }
    if (getenv("H3_NVFP4_DEBUG")) {
        double acc = 0.0;
        size_t limit = (size_t)(rows * cols);
        if (limit > 100000u) limit = 100000u;
        for (size_t index = 0; index < limit; index++)
            acc += (double)output[index] * output[index];
        fprintf(stderr,
                "nvfp4dbg %s rows=%llu cols=%llu sum2=%.9g v=%.6g %.6g %.6g %.6g"
                " r1=%.6g %.6g\n",
                canonical, (unsigned long long)rows,
                (unsigned long long)cols, acc, output[0], output[1],
                output[2], output[3],
                cols < 100000u ? output[cols] : 0.0f,
                cols + 1 < 100000u ? output[cols + 1] : 0.0f);
    }
    {
        uint16_t *packed = malloc((size_t)(rows * cols) * sizeof(*packed));
        if (!packed) {
            fail(error, error_size, "%s: out of memory packing nvfp4", name);
            goto done;
        }
        for (uint64_t index = 0; index < rows * cols; index++)
            packed[index] = h3_f32_to_bf16(output[index]);
        tensor = h3_gpu_tensor_from_bf16(gpu, packed, (size_t)(rows * cols));
        free(packed);
        if (!tensor)
            fail(error, error_size, "cannot upload %s: %s", name,
                 h3_gpu_error(gpu));
    }
done:
    free(codes);
    free(scale_raw);
    free(scales);
    free(pre_raw);
    free(output);
    return tensor;
}

static h3_gpu_tensor *load_tensor(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape, h3_dtype dtype,
                                  char *error, size_t error_size) {
    /* R51 GGUF-FIRST (2026-12-07): when a DiT GGUF binding is attached
     * (H3_GGUF_MODEL) and the GGUF registry carries this engine weight,
     * the GGUF is the authority — the native -d safetensors only backfills
     * tensors the GGUF lacks (e.g. time_embedder in the pruned export).
     * Without this, the native file shadows every folded tensor and
     * LoRA-folded GGUFs are never consumed (verified: folded vs unfolded
     * runs were byte-identical).  IQ1_S-metal tensors never reach here
     * (the forward routes them through the packed kernel), so this path
     * serves the F16/BF16 folds and the small uploads alike. */
    if (g_gguf_fallback &&
        (dtype == H3_DTYPE_BF16 || dtype == H3_DTYPE_F32)) {
        const h3_dit_gguf_entry *gguf_entry =
            h3_dit_gguf_find(g_gguf_fallback, name);
        /* IQ1S_METAL entries are served by the packed Metal kernel in the
         * forward — the store copy must come from the native path.  For
         * every other disposition the GGUF is AUTHORITATIVE when its
         * geometry matches what the engine asks (this is what makes a
         * LoRA-folded GGUF actually consumed); on a widen failure of ANY
         * kind (shape mismatch like the adaln curve-basis [96768x8] vs the
         * engine's full-embedding [96768x2688], absent tensor, size cap)
         * we clear the error and fall through to the native store, which
         * preserved the entire pre-R51 behavior for representation
         * mismatches.  Hard-refusal only if BOTH sources fail.
         * Raw-storage requests (I8/U8 — the native convrot auto-loader)
         * never consult the GGUF: the widen would hand back expanded
         * bf16 where raw quantized bytes are required. */
        if (gguf_entry && gguf_entry->disp != H3_GGUF_DISP_IQ1S_METAL) {
            h3_gpu_tensor *widened = gguf_fallback_tensor(
                name, gpu, ndim, shape, dtype == H3_DTYPE_BF16, error,
                error_size);
            if (widened) return widened;
            if (error) error[0] = '\0';  /* fall through to native */
        }
    }
    const h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(store, name, &header);
    if (!tensor) {
        /* R06-loader chunk-first (2026-12-06): with the mmap TE-GGUF
           binding attached it streams matched bf16 weights 16k elements
           at a time straight out of the map, into the Metal buffer.  It
           is tried BEFORE the scan adapter on purpose: the adapter's
           answer is a whole-tensor host expansion, which the R06 order
           forbids as the resident path; the adapter stays as fallback
           (and remains the only iq1_s answer). */
        if (dtype == H3_DTYPE_BF16) {
            const h3_te_gguf *te = h3_te_gguf_current();
            if (te) {
                char terr[256];
                h3_gpu_tensor *chunked = h3_te_gguf_try_materialize_bf16(
                    te, gpu, name, ndim, shape, terr, sizeof terr);
                if (chunked) return chunked;
                if (terr[0]) {  /* hard fault: refuse, do not widen */
                    fail(error, error_size, "%s: %s", name, terr);
                    return NULL;
                }
            }
        }
        if (g_gguf_fallback) {
            h3_gpu_tensor *widened = gguf_fallback_tensor(
                name, gpu, ndim, shape, dtype == H3_DTYPE_BF16, error,
                error_size);
            if (widened) return widened;
            if (error && error[0]) return NULL;  /* iq1_s refusal etc. */
        }
        fail(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    /* R64: NVFP4-AWQ payload (U8 packed fp4 + F8 block scales).  A BF16
       request dequantises on the host; raw I8/U8 requests never take this
       path. */
    if (dtype == H3_DTYPE_BF16 && tensor->dtype == H3_DTYPE_U8 &&
        ndim == 2 &&
        sidecar_format_contains(store, name, "nvfp4")) {
        h3_gpu_tensor *dequantized = nvfp4_load_bf16(
            store, gpu, name, shape[0], shape[1], error, error_size);
        if (dequantized) return dequantized;
        return NULL;
    }
    if (tensor->dtype != dtype || tensor->ndim != ndim) {
        fail(error, error_size, "weight %s has dtype/rank %s/%d, expected %s/%d",
             name, h3_dtype_name(tensor->dtype), tensor->ndim,
             h3_dtype_name(dtype), ndim);
        return NULL;
    }
    uint64_t elements = 1;
    for (int dimension = 0; dimension < ndim; dimension++) {
        if (tensor->shape[dimension] != shape[dimension]) {
            fail(error, error_size, "weight %s shape mismatch at dimension %d",
                 name, dimension);
            return NULL;
        }
        if (shape[dimension] && elements > UINT64_MAX / shape[dimension]) {
            fail(error, error_size, "weight %s shape overflows", name);
            return NULL;
        }
        elements *= shape[dimension];
    }
    if (elements > SIZE_MAX) {
        fail(error, error_size, "weight %s is too large for this process", name);
        return NULL;
    }
    h3_gpu_tensor *result;
    if (dtype == H3_DTYPE_BF16) {
        result = h3_gpu_tensor_load_bf16(gpu, header->path, tensor->file_offset,
                                         (size_t)elements);
    } else if (dtype == H3_DTYPE_F32) {
        result = h3_gpu_tensor_load_f32(gpu, header->path, tensor->file_offset,
                                        (size_t)elements);
    } else {
        /* One-byte quantized payload: I8 convrot weights and U8 packed
           fp4 weights upload as raw bytes into an I8-buffered tensor. */
        result = h3_gpu_tensor_load_i8(gpu, header->path, tensor->file_offset,
                                       (size_t)elements);
    }
    if (!result) {
        fail(error, error_size, "cannot load %s: %s", name, h3_gpu_error(gpu));
    }
    return result;
}

h3_gpu_tensor *h3_weight_load_bf16(const h3_weight_store *store, h3_gpu *gpu,
                                   const char *name, int ndim,
                                   const uint64_t *shape,
                                   char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_BF16,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_f32(const h3_weight_store *store, h3_gpu *gpu,
                                  const char *name, int ndim,
                                  const uint64_t *shape,
                                  char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_F32,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_i8(const h3_weight_store *store, h3_gpu *gpu,
                                 const char *name, int ndim,
                                 const uint64_t *shape,
                                 char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_I8,
                       error, error_size);
}

h3_gpu_tensor *h3_weight_load_u8(const h3_weight_store *store, h3_gpu *gpu,
                                 const char *name, int ndim,
                                 const uint64_t *shape,
                                 char *error, size_t error_size) {
    return load_tensor(store, gpu, name, ndim, shape, H3_DTYPE_U8,
                       error, error_size);
}

/* Build the transposed Hadamard used by the convrot dequant kernel:
   out[j * groupsize + k] = H[k][j], with H built by iterative
   Walsh-Paley (Sylvester) expansion from the 4x4 core.  Identical
   construction to the per-block path in h3_dit.c. */
static float *hadamard_transposed(uint32_t groupsize) {
    static const float h4[4][4] = {
        {1.0f, 1.0f, 1.0f, -1.0f}, {1.0f, 1.0f, -1.0f, 1.0f},
        {1.0f, -1.0f, 1.0f, 1.0f}, {-1.0f, 1.0f, 1.0f, 1.0f}};
    size_t width = 1;
    float *had = malloc((size_t)groupsize * groupsize * sizeof(*had));
    if (!had) return NULL;
    had[0] = 1.0f;
    while (width < groupsize) {
        float *grown = malloc(width * width * 16 * sizeof(*grown));
        if (!grown) { free(had); return NULL; }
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
    for (size_t j = 0; j < groupsize; j++)
        for (size_t k = j + 1; k < groupsize; k++) {
            float hold = had[j * groupsize + k];
            had[j * groupsize + k] = had[k * groupsize + j];
            had[k * groupsize + j] = hold;
        }
    return had;
}

h3_gpu_tensor *h3_weight_load_bf16_auto(const h3_weight_store *store,
                                        h3_gpu *gpu, const char *name,
                                        uint64_t rows, uint64_t columns,
                                        char *error, size_t error_size) {
    /* 2D weight that the checkpoint may store either as BF16 or as
       group-quantized int8 (convrot sidecar).  Strict-BF16 consumers
       (AdaLN schedule) use this so a convrot-int8 checkpoint loads
       without a separate materialization pass; unquantized tensors
       take the original strict path untouched. */
    if (error && error_size) error[0] = '\0';
    if (!h3_weight_is_quantized(store, name))
        { uint64_t shape[] = {rows, columns};
          return h3_weight_load_bf16(store, gpu, name, 2, shape, error,
                                     error_size); }
    /* R51 GGUF-first on the quantized-native branch: the native int8
     * convrot store is the FALLBACK here — when the bound GGUF carries
     * this engine weight in a widenable (non-IQ1S-Metal) disposition,
     * the folded GGUF is authoritative.  This is the load path the 50
     * main-block linears actually take (load_block -> bf2 -> auto), so
     * without this probe a LoRA-folded GGUF's main blocks would still
     * silently consume native int8 weights (verified: only the refiner's
     * 8 linears went GGUF-first before this fix).  Any widen failure
     * falls through to the native quantized path unchanged. */
    if (g_gguf_fallback) {
        const h3_dit_gguf_entry *gguf_entry =
            h3_dit_gguf_find(g_gguf_fallback, name);
        if (gguf_entry && gguf_entry->disp != H3_GGUF_DISP_IQ1S_METAL) {
            uint64_t shape[] = {rows, columns};
            h3_gpu_tensor *widened = gguf_fallback_tensor(
                name, gpu, 2, shape, 1 /* bf16 */, error, error_size);
            if (widened) return widened;
            if (error) error[0] = '\0';  /* fall through to native */
        }
    }
    /* R64: NVFP4-AWQ linears dequantise on the host; int8_tensorwise and
       convrot payloads keep the GPU dequant path below. */
    if (sidecar_format_contains(store, name, "nvfp4"))
        return nvfp4_load_bf16(store, gpu, name, rows, columns, error,
                               error_size);
    uint32_t groupsize = 0;
    int convrot = 0;
    if (!h3_weight_quant_info(store, name, &groupsize, &convrot, error,
                              error_size))
        return NULL;
    char scale_name[1024];
    if (strlen(name) > 7 && !strcmp(name + strlen(name) - 7, ".weight"))
        snprintf(scale_name, sizeof scale_name, "%.*s.weight_scale",
                 (int)(strlen(name) - 7), name);
    else
        snprintf(scale_name, sizeof scale_name, "%s.weight_scale", name);
    uint64_t weight_shape[] = {rows, columns};
    uint64_t scale_shape[] = {rows, 1};
    h3_gpu_tensor *weight = h3_weight_load_i8(store, gpu, name, 2,
                                              weight_shape, error,
                                              error_size);
    if (!weight) return NULL;
    h3_gpu_tensor *scale = h3_weight_load_f32(store, gpu, scale_name, 2,
                                              scale_shape, error,
                                              error_size);
    if (!scale) { h3_gpu_tensor_free(weight); return NULL; }
    h3_gpu_tensor *had = NULL, *out = NULL;
    if (convrot) {
        if (groupsize < 4 || (groupsize & (groupsize - 1)) ||
            (groupsize & 3) || columns % groupsize) {
            if (error && error_size)
                snprintf(error, error_size,
                         "%s: convrot group %u incompatible with %llu columns",
                         name, groupsize, (unsigned long long)columns);
            goto failed;
        }
        float *had_cpu = hadamard_transposed(groupsize);
        if (!had_cpu) {
            if (error && error_size)
                snprintf(error, error_size,
                         "out of memory building Hadamard %u", groupsize);
            goto failed;
        }
        had = h3_gpu_tensor_from_f32(gpu, had_cpu,
                                     (size_t)groupsize * groupsize);
        free(had_cpu);
        if (!had) {
            if (error && error_size)
                snprintf(error, error_size, "cannot upload Hadamard %u: %s",
                         groupsize, h3_gpu_error(gpu));
            goto failed;
        }
    }
    out = h3_gpu_tensor_new_bf16(gpu, (size_t)rows * columns);
    if (!out) {
        if (error && error_size)
            snprintf(error, error_size, "out of memory materializing %s",
                     name);
        goto failed;
    }
    int ok = convrot
        ? h3_gpu_dequant_convrot(gpu, out, weight, scale, had, NULL,
                                 (uint32_t)rows, (uint32_t)columns,
                                 groupsize)
        : h3_gpu_dequant_int8_rows(gpu, out, weight, scale, (uint32_t)rows,
                                   (uint32_t)columns);
    if (!ok) {
        if (error && error_size)
            snprintf(error, error_size, "%s dequant: %s", name,
                     h3_gpu_error(gpu));
        goto failed;
    }
    h3_gpu_tensor_free(scale);
    h3_gpu_tensor_free(weight);
    if (had) h3_gpu_tensor_free(had);
    return out;
failed:
    if (out) h3_gpu_tensor_free(out);
    if (had) h3_gpu_tensor_free(had);
    h3_gpu_tensor_free(scale);
    h3_gpu_tensor_free(weight);
    return NULL;
}
