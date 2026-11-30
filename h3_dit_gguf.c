/* h3_dit_gguf.c — R5b: GGUF -> engine weight binding + type dispatcher.
 * See h3_dit_gguf.h for the contract.  CPU-only until bind_iq1s_metal;
 * the engine default path never calls into this file. */
#include "h3_dit_gguf.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>

#include "h3_dit_schedule.h"   /* H3_DIT_BLOCKS / H3_DIT_HIDDEN */

/* sd.cpp fork ggml type ids present in minimax_h3_fl2va_pruned-IQ1_S. */
#define GGML_T_F32   0u
#define GGML_T_F16   1u
#define GGML_T_IQ1S  19u
#define GGML_T_BF16  30u

#define GGUF_PREFIX "model.diffusion_model."
#define H3_GGUF_IQ1S_BLOCK_ELEMS 256u
#define H3_GGUF_IQ1S_BLOCK_BYTES 50u
#define REF_TOKEN_REFINER_BLOCKS 2u

/* Engine geometry mirrored from h3_dit.c (load names + enums). */
#define HIDDEN    ((uint64_t)H3_DIT_HIDDEN)            /* 5376 */
#define INNER     (HIDDEN * 4u / 3u)                   /* 7168 = attention output width (engine INNER) */
#define QKV_OUT   (INNER * 3u)                         /* 21504 = q|k|v rows */
#define FFN       14336u                               /* engine FFN */
#define FFN_OUT   28672u                               /* gate|up fused = 2*FFN */
#define FC2_IN    FFN                                  /* 14336 */
#define HEAD_DIM  128u
#define ADALN_BLOCK_ROWS ((uint64_t)H3_DIT_MODALITIES * H3_DIT_ADALN_SLOTS * H3_DIT_HIDDEN) /* 96768 */
#define ADALN_FINAL_ROWS (2u * H3_DIT_HIDDEN)          /* 10752 */
#define ADALN_COEF_COLS 8u
#define ADALN_TTABLE_ROWS 1025u
#define VIDEO_PATCH 96u
#define AUDIO_CHANNELS 32u
#define TEXT_DIM 5120u
#define ROPE_FREQS 16u

/* Provided by scripts/iq1s_cpu_ref.c compiled with
 * -Diq1s_dequant_blocks_ref=h3_gguf_iq1s_dequant_blocks_ref (R3 grid
 * table, bit-exact vs ggml dequantize_row_iq1_s; see R3 evidence). */
void h3_gguf_iq1s_dequant_blocks_ref(const uint8_t *blocks, size_t nblocks,
                                     float *y);

typedef struct {
    const char *suffix;          /* after "blocks.N." or "token_refiner.blocks.N." */
    uint64_t rows, cols;         /* engine order */
    uint32_t type;
    h3_dit_gguf_disposition disp;
} block_entry;

/* Suffixes valid under blocks.0..49 and token_refiner.blocks.0..1
   (token_refiner has no adaln rows; checked via block_ok flags below). */
static const block_entry kBlockTable[] = {
    {"attn.qkv_proj.weight",  QKV_OUT, HIDDEN, GGML_T_IQ1S,  H3_GGUF_DISP_IQ1S_METAL},
    {"attn.out_proj.weight",  HIDDEN,  INNER,  GGML_T_IQ1S,  H3_GGUF_DISP_IQ1S_METAL},
    {"mlp.fc1.weight",        FFN_OUT, HIDDEN, GGML_T_IQ1S,  H3_GGUF_DISP_IQ1S_METAL},
    {"mlp.fc2.weight",        HIDDEN,  FC2_IN, GGML_T_IQ1S,  H3_GGUF_DISP_IQ1S_METAL},
    {"norm1.weight",          HIDDEN,  1u,     GGML_T_BF16,  H3_GGUF_DISP_BF16_UPLOAD},
    {"norm2.weight",          HIDDEN,  1u,     GGML_T_BF16,  H3_GGUF_DISP_BF16_UPLOAD},
    {"attn.q_norm.weight",    HEAD_DIM, 1u,    GGML_T_BF16,  H3_GGUF_DISP_BF16_UPLOAD},
    {"attn.k_norm.weight",    HEAD_DIM, 1u,    GGML_T_BF16,  H3_GGUF_DISP_BF16_UPLOAD},
    {"adaln_proj.linear.weight", ADALN_BLOCK_ROWS, ADALN_COEF_COLS, GGML_T_F16, H3_GGUF_DISP_ADALN_TABLE},
    {"adaln_proj.linear.bias",   ADALN_BLOCK_ROWS, 1u, GGML_T_F16, H3_GGUF_DISP_ADALN_TABLE},
};

typedef struct {
    const char *name;            /* engine-order full name (prefix stripped) */
    uint64_t rows, cols;
    uint32_t type;
    h3_dit_gguf_disposition disp;
} flat_entry;

static const flat_entry kFlatTable[] = {
    {"video_patch_proj.weight", HIDDEN, VIDEO_PATCH,  GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"video_patch_proj.bias",   HIDDEN, 1u,           GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"audio_patch_proj.weight", HIDDEN, AUDIO_CHANNELS, GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"audio_patch_proj.bias",   HIDDEN, 1u,           GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"condition_proj.weight",   HIDDEN, TEXT_DIM,     GGML_T_BF16, H3_GGUF_DISP_BF16_UPLOAD},
    {"condition_proj.bias",     HIDDEN, 1u,           GGML_T_BF16, H3_GGUF_DISP_BF16_UPLOAD},
    {"final_layer.adaln_proj.linear.weight", ADALN_FINAL_ROWS, ADALN_COEF_COLS, GGML_T_F16, H3_GGUF_DISP_ADALN_TABLE},
    {"final_layer.adaln_proj.linear.bias",   ADALN_FINAL_ROWS, 1u, GGML_T_F16, H3_GGUF_DISP_ADALN_TABLE},
    {"final_layer.norm.weight", HIDDEN, 1u,           GGML_T_BF16, H3_GGUF_DISP_BF16_UPLOAD},
    {"final_layer.video_out.weight",  VIDEO_PATCH, HIDDEN, GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"final_layer.video_out.bias",    VIDEO_PATCH, 1u,     GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"final_layer.audio_out.weight",  AUDIO_CHANNELS, HIDDEN, GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"final_layer.audio_out.bias",    AUDIO_CHANNELS, 1u,   GGML_T_F32, H3_GGUF_DISP_F32_UPLOAD},
    {"token_refiner.final_norm.weight", HIDDEN, 1u,   GGML_T_BF16, H3_GGUF_DISP_BF16_UPLOAD},
    {"adaln_t_table",           ADALN_TTABLE_ROWS, ADALN_COEF_COLS, GGML_T_F32, H3_GGUF_DISP_META_TTABLE},
    {"rope.inv_freq",           ROPE_FREQS, 1u,      GGML_T_F32, H3_GGUF_DISP_META_ROPE},
};

struct h3_dit_gguf {
    h3_gguf_file store;
    h3_dit_gguf_entry *entries;
    size_t entry_count;
    const h3_gguf_metal_weight **metal;   /* parallel; NULL until bound */
    size_t disp_count[H3_GGUF_DISP_COUNT];
    uint64_t disp_bytes[H3_GGUF_DISP_COUNT];
    h3_gguf_metal_ctx *bound_ctx;
};

static void fail_at(char *error, size_t n, const char *fmt, ...)
#ifdef __GNUC__
    __attribute__((format(printf, 3, 4)))
#endif
    ;

static void fail_at(char *error, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, n, fmt, ap);
    va_end(ap);
}

/* Parse the block scope of a prefix-stripped engine name.  Returns the
   matching kBlockTable row (or NULL) and sets *block_index. */
static const block_entry *classify_block(const char *name, uint64_t *block_index,
                                         int *is_refiner) {
    unsigned idx = 0;
    const char *rest = NULL;
    int refiner = 0;
    if (strncmp(name, "blocks.", 7u) == 0) {
        rest = name + 7u;
    } else if (strncmp(name, "token_refiner.blocks.", 21u) == 0) {
        rest = name + 21u;
        refiner = 1;
    } else {
        return NULL;
    }
    if (sscanf(rest, "%u.", &idx) != 1) return NULL;
    if (idx > 0xFFFFFFFu) return NULL;
    /* skip digits + dot */
    while (*rest >= '0' && *rest <= '9') rest++;
    if (*rest != '.') return NULL;
    rest++;
    *block_index = idx;
    *is_refiner = refiner;
    size_t limit = sizeof(kBlockTable) / sizeof(kBlockTable[0]);
    for (size_t i = 0; i < limit; i++) {
        if (strcmp(kBlockTable[i].suffix, rest) == 0) {
            /* token_refiner carries no adaLN basis rows. */
            if (refiner && kBlockTable[i].disp == H3_GGUF_DISP_ADALN_TABLE)
                return NULL;
            return &kBlockTable[i];
        }
    }
    return NULL;
}

static const flat_entry *classify_flat(const char *name) {
    size_t limit = sizeof(kFlatTable) / sizeof(kFlatTable[0]);
    for (size_t i = 0; i < limit; i++)
        if (strcmp(kFlatTable[i].name, name) == 0)
            return &kFlatTable[i];
    return NULL;
}

h3_dit_gguf *h3_dit_gguf_scan(const char *gguf_path, char *error, size_t error_size) {
    error[0] = '\0';
    h3_dit_gguf *g = calloc(1u, sizeof(*g));
    if (!g) {
        fail_at(error, error_size, "h3_dit_gguf: out of memory");
        return NULL;
    }
    if (!h3_gguf_open(gguf_path, &g->store, error, error_size)) {
        free(g);
        return NULL;
    }
    g->entry_count = g->store.tensor_count;
    g->entries = calloc(g->entry_count ? g->entry_count : 1u,
                        sizeof(*g->entries));
    g->metal = calloc(g->entry_count ? g->entry_count : 1u, sizeof(*g->metal));
    if (!g->entries || !g->metal) {
        fail_at(error, error_size, "h3_dit_gguf: out of memory");
        h3_dit_gguf_free(g);
        return NULL;
    }
    for (size_t i = 0; i < g->entry_count; i++) {
        const h3_gguf_tensor *t = h3_gguf_tensor_at(&g->store, i);
        if (strncmp(t->name, GGUF_PREFIX, sizeof(GGUF_PREFIX) - 1u) != 0) {
            fail_at(error, error_size,
                    "unregistered tensor '%s' outside the %s weight space (type %u '%s')",
                    t->name, GGUF_PREFIX, t->ggml_type, t->type_name);
            h3_dit_gguf_free(g);
            return NULL;
        }
        const char *engine_name = t->name + (sizeof(GGUF_PREFIX) - 1u);
        uint64_t block_index = 0u;
        int refiner = 0;
        const block_entry *be = classify_block(engine_name, &block_index, &refiner);
        const flat_entry *fe = be ? NULL : classify_flat(engine_name);
        uint64_t rows, cols;
        uint32_t want_type;
        h3_dit_gguf_disposition disp;
        if (be) {
            if (block_index >= (refiner ? REF_TOKEN_REFINER_BLOCKS : (uint64_t)H3_DIT_BLOCKS)) {
                fail_at(error, error_size,
                        "unregistered tensor '%s': block index %u out of range (type %u '%s')",
                        t->name, (unsigned)block_index, t->ggml_type, t->type_name);
                h3_dit_gguf_free(g);
                return NULL;
            }
            rows = be->rows; cols = be->cols; want_type = be->type; disp = be->disp;
        } else if (fe) {
            rows = fe->rows; cols = fe->cols; want_type = fe->type; disp = fe->disp;
        } else {
            fail_at(error, error_size,
                    "unregistered tensor '%s' has no engine weight mapping (type %u '%s')",
                    t->name, t->ggml_type, t->type_name);
            h3_dit_gguf_free(g);
            return NULL;
        }
        if (t->ggml_type != want_type) {
            fail_at(error, error_size,
                    "tensor '%s' has type %u '%s', dispatcher expects type %u for the engine weight '%s'",
                    t->name, t->ggml_type, t->type_name, want_type, engine_name);
            h3_dit_gguf_free(g);
            return NULL;
        }
        if (t->elements != rows * cols) {
            fail_at(error, error_size,
                    "tensor '%s' geometry: %llu elements, engine weight '%s' expects %llu x %llu",
                    t->name, (unsigned long long)t->elements, engine_name,
                    (unsigned long long)rows, (unsigned long long)cols);
            h3_dit_gguf_free(g);
            return NULL;
        }
        h3_dit_gguf_entry *e = &g->entries[i];
        e->gguf_name = t->name;
        e->engine_name = engine_name;   /* borrow: lives in g->store */
        e->ggml_type = t->ggml_type;
        e->type_name = t->type_name;
        e->rows = rows;
        e->cols = cols;
        e->disp = disp;
        g->disp_count[disp]++;
        g->disp_bytes[disp] += t->nbytes;
    }
    /* Registry completeness: the GGUF must carry every engine weight the
       dispatcher knows, or a forward would silently see missing tensors. */
    static const size_t expect[H3_GGUF_DISP_COUNT] = {
        [H3_GGUF_DISP_IQ1S_METAL]  = 208u,  /* 4 linears x (50 + 2 refiner) */
        [H3_GGUF_DISP_BF16_UPLOAD]  = 212u,  /* 4 norms x 52 + final/refiner norms + condition x2 */
        [H3_GGUF_DISP_F32_UPLOAD]   = 8u,    /* patch w/b x2 + final out w/b x2 */
        [H3_GGUF_DISP_ADALN_TABLE]  = 102u,  /* (w+b) x (50 + final) */
        [H3_GGUF_DISP_META_TTABLE]  = 1u,
        [H3_GGUF_DISP_META_ROPE]    = 1u,
    };
    for (int d = 0; d < H3_GGUF_DISP_COUNT; d++) {
        if (g->disp_count[d] != expect[d]) {
            fail_at(error, error_size,
                    "dispatcher census: disposition %d has %zu tensors, registry expects %zu",
                    d, g->disp_count[d], expect[d]);
            h3_dit_gguf_free(g);
            return NULL;
        }
    }
    return g;
}

size_t h3_dit_gguf_entry_count(const h3_dit_gguf *g) { return g->entry_count; }

const h3_dit_gguf_entry *h3_dit_gguf_entry_at(const h3_dit_gguf *g, size_t index) {
    return index < g->entry_count ? &g->entries[index] : NULL;
}

const h3_dit_gguf_entry *h3_dit_gguf_find(const h3_dit_gguf *g, const char *engine_name) {
    for (size_t i = 0; i < g->entry_count; i++)
        if (strcmp(g->entries[i].engine_name, engine_name) == 0)
            return &g->entries[i];
    return NULL;
}

size_t h3_dit_gguf_disposition_count(const h3_dit_gguf *g, h3_dit_gguf_disposition disp) {
    return disp < H3_GGUF_DISP_COUNT ? g->disp_count[disp] : 0u;
}
uint64_t h3_dit_gguf_disposition_bytes(const h3_dit_gguf *g, h3_dit_gguf_disposition disp) {
    return disp < H3_GGUF_DISP_COUNT ? g->disp_bytes[disp] : 0u;
}

/* R6 split-QKV detection, corrected 2026-11-30 to upstream H3cApp
   semantics (h3_weights.c split-detect requires adaln_t_table ABSENT):
   GGUFs converted from the comfy/HF checkpoint lineage store qkv output
   rows grouped q|k|v, while the engine consumes per-head interleaved
   rows.  Checkpoints carrying the FL2VA/Ref2VA curve tensor adaln_t_table
   (table-AdaLN exports, incl. our own pruned-IQ1_S pipeline output)
   already store interleaved rows and must bind identity.
   Empirical gate (docs/evidence/h3_r06_qkv_rowmap_20261130, lapvar med):
   table-present file: identity 351 vs gather 111 (gather = double
   permute, regression).  Override with H3_GGUF_QKV_LAYOUT=identity|split
   for files of known layout. */
static int gguf_qkv_split_layout(const h3_gguf_file *store) {
    const char *override = getenv("H3_GGUF_QKV_LAYOUT");
    if (override && strcmp(override, "identity") == 0) return 0;
    if (override && strcmp(override, "split") == 0) return 1;
    return h3_gguf_find(store, GGUF_PREFIX "adaln_t_table") == NULL;
}

/* Bind one qkv weight with rows gathered into engine interleaved order:
   engine row r <- file row ((r/128 % 3) * hpc + (r/128) / 3) * 128 + r % 128,
   hpc = rows / 384 (identical map to h3_dit.c mainline, h3_dit.c:458-461).
   iq1_s rows are self-contained byte rows (cols % 256 == 0; verified
   row-aligned for this model: 21 blocks x 50 B = 1050 B per row), so a
   pure row gather preserves quantization semantics with no repacking. */
static const h3_gguf_metal_weight *bind_qkv_interleaved(
        h3_dit_gguf *g, const h3_gguf_tensor *t, h3_gguf_metal_ctx *metal,
        char *error, size_t error_size) {
    const uint64_t rows = t->dims[1], cols = t->dims[0];
    if (rows % 384u || cols % H3_GGUF_IQ1S_BLOCK_ELEMS ||
        t->nbytes % rows) {
        fail_at(error, error_size,
                "qkv rowmap: unexpected geometry rows=%" PRIu64
                " cols=%" PRIu64 " bytes=%" PRIu64,
                rows, cols, t->nbytes);
        return 0;
    }
    const uint64_t rb = t->nbytes / rows;
    uint8_t *src = malloc(t->nbytes), *dst = malloc(t->nbytes);
    if (!src || !dst) {
        free(src); free(dst);
        fail_at(error, error_size, "qkv rowmap: out of memory");
        return 0;
    }
    if (!h3_gguf_read_tensor_raw(&g->store, t->name, src, t->nbytes,
                                 error, error_size)) {
        free(src); free(dst);
        return 0;
    }
    for (uint64_t r = 0; r < rows; r++)
        memcpy(dst + r * rb,
               src + h3_qkv_interleaved_src_row(r, rows) * rb, rb);
    const h3_gguf_metal_weight *w =
        h3_gguf_metal_weight_bind_copy(metal, t, dst, error, error_size);
    free(src); free(dst);
    return w;
}

int h3_dit_gguf_bind_iq1s_metal(h3_dit_gguf *g, h3_gguf_metal_ctx *metal,
                                char *error, size_t error_size) {
    const char *kernel = h3_gguf_kernel_lookup(GGML_T_IQ1S);
    if (!kernel) {
        fail_at(error, error_size,
                "type 19 'iq1_s' has no registered Metal kernel (expected %s)",
                H3_GGUF_KERNEL_IQ1S);
        return 0;
    }
    g->bound_ctx = metal;
    const int qkv_split = gguf_qkv_split_layout(&g->store);
    fprintf(stderr, "h3 gguf: qkv layout=%s\n",
            qkv_split ? "split-gather" : "identity");
    for (size_t i = 0; i < g->entry_count; i++) {
        h3_dit_gguf_entry *e = &g->entries[i];
        if (e->disp != H3_GGUF_DISP_IQ1S_METAL) continue;
        const h3_gguf_tensor *t = h3_gguf_find(&g->store, e->gguf_name);
        if (!t) {
            fail_at(error, error_size, "internal: tensor '%s' vanished", e->gguf_name);
            return 0;
        }
        const h3_gguf_metal_weight *w;
        if (qkv_split && strstr(e->engine_name, "attn.qkv_proj.weight") &&
            t->ndim == 2 && t->dims[0] == HIDDEN && t->dims[1] == QKV_OUT) {
            w = bind_qkv_interleaved(g, t, metal, error, error_size);
        } else {
            w = h3_gguf_metal_weight_bind(metal, &g->store, t, error,
                                          error_size);
        }
        if (!w) return 0;
        g->metal[i] = w;
    }
    return 1;
}

const h3_gguf_metal_weight *h3_dit_gguf_metal_weight(const h3_dit_gguf *g,
                                                     const char *engine_name) {
    for (size_t i = 0; i < g->entry_count; i++)
        if (strcmp(g->entries[i].engine_name, engine_name) == 0)
            return g->metal[i];
    return NULL;
}

static float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static float f16_to_f32(uint16_t h) {
    /* IEEE half -> float (finite; subnormal handled via bit math). */
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t em = h & 0x7FFFu;
    uint32_t u;
    if (em == 0u) {
        if (h == 0u) { u = sign; }
        else {
            /* subnormal: normalize */
            uint32_t m = em;
            int e = -1;
            while ((m & 0x400u) == 0u) { m <<= 1; e++; }
            m = (m & 0x3FFu) << 13;
            u = sign | ((uint32_t)(127 - 15 - e) << 23) | m;
        }
    } else if ((em & 0x7C00u) == 0x7C00u) {
        u = sign | 0x7F800000u | ((em & 0x3FFu) << 13);
    } else {
        u = sign | (((em >> 10) + 112u) << 23) | ((em & 0x3FFu) << 13);
    }
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

int h3_dit_gguf_expand_f32(const h3_dit_gguf *g, const char *engine_name,
                           float *dst, size_t dst_capacity_floats,
                           char *error, size_t error_size) {
    const h3_dit_gguf_entry *e = h3_dit_gguf_find(g, engine_name);
    if (!e) {
        fail_at(error, error_size, "no engine weight mapping for '%s'", engine_name);
        return 0;
    }
    const h3_gguf_tensor *t = h3_gguf_find(&g->store, e->gguf_name);
    size_t elements = (size_t)e->rows * (size_t)e->cols;
    if (dst_capacity_floats < elements) {
        fail_at(error, error_size, "capacity %zu < %zu elements for '%s'",
                dst_capacity_floats, elements, engine_name);
        return 0;
    }
    uint8_t *raw = malloc((size_t)t->nbytes ? (size_t)t->nbytes : 1u);
    if (!raw) {
        fail_at(error, error_size, "out of memory expanding '%s'", engine_name);
        return 0;
    }
    int ok = h3_gguf_read_tensor_raw(&g->store, e->gguf_name, raw, (size_t)t->nbytes,
                                     error, error_size);
    if (ok) {
        switch (t->ggml_type) {
            case GGML_T_F32:
                memcpy(dst, raw, elements * sizeof(float));
                break;
            case GGML_T_F16: {
                const uint16_t *h = (const uint16_t *)raw;
                for (size_t i = 0; i < elements; i++) dst[i] = f16_to_f32(h[i]);
                break;
            }
            case GGML_T_BF16: {
                const uint16_t *b = (const uint16_t *)raw;
                for (size_t i = 0; i < elements; i++) dst[i] = bf16_bits_to_f32(b[i]);
                break;
            }
            case GGML_T_IQ1S: {
                size_t nblocks = elements / H3_GGUF_IQ1S_BLOCK_ELEMS;
                if (nblocks * H3_GGUF_IQ1S_BLOCK_BYTES != (size_t)t->nbytes) {
                    fail_at(error, error_size,
                            "'%s' iq1_s payload %llu is not block-aligned",
                            engine_name, (unsigned long long)t->nbytes);
                    ok = 0;
                    break;
                }
                h3_gguf_iq1s_dequant_blocks_ref(raw, nblocks, dst);
                break;
            }
            default:
                fail_at(error, error_size,
                        "tensor '%s' type %u '%s' not expandable to f32",
                        engine_name, t->ggml_type, t->type_name);
                ok = 0;
                break;
        }
    }
    free(raw);
    return ok;
}

int h3_dit_gguf_adaln_fold_row(const h3_dit_gguf *g, uint32_t block, float t_in,
                               uint16_t *bf16_out, size_t cap,
                               char *error, size_t error_size) {
    char wname[128], bname[128];
    uint64_t rows;
    if (block < (uint32_t)H3_DIT_BLOCKS) {
        snprintf(wname, sizeof(wname), "blocks.%u.adaln_proj.linear.weight", block);
        snprintf(bname, sizeof(bname), "blocks.%u.adaln_proj.linear.bias", block);
        rows = ADALN_BLOCK_ROWS;
    } else if (block == (uint32_t)H3_DIT_BLOCKS) {
        snprintf(wname, sizeof(wname), "final_layer.adaln_proj.linear.weight");
        snprintf(bname, sizeof(bname), "final_layer.adaln_proj.linear.bias");
        rows = ADALN_FINAL_ROWS;
    } else {
        fail_at(error, error_size, "adaln fold: block %u out of range", (unsigned)block);
        return 0;
    }
    if (cap < (size_t)rows) {
        fail_at(error, error_size, "adaln fold: capacity %zu < %llu rows",
                cap, (unsigned long long)rows);
        return 0;
    }
    const h3_dit_gguf_entry *te = h3_dit_gguf_find(g, "adaln_t_table");
    float *table = te ? malloc(ADALN_TTABLE_ROWS * ADALN_COEF_COLS * sizeof(float)) : NULL;
    float *w = malloc((size_t)(rows * ADALN_COEF_COLS) * sizeof(float));
    float *bias = malloc((size_t)rows * sizeof(float));
    char terr[256] = "";
    if (!table || !w || !bias) {
        fail_at(error, error_size, "adaln fold: out of memory");
        free(table); free(w); free(bias);
        return 0;
    }
    if (!h3_dit_gguf_expand_f32(g, "adaln_t_table", table,
                                ADALN_TTABLE_ROWS * ADALN_COEF_COLS, terr, sizeof(terr)) ||
        !h3_dit_gguf_expand_f32(g, wname, w, (size_t)(rows * ADALN_COEF_COLS), terr, sizeof(terr)) ||
        !h3_dit_gguf_expand_f32(g, bname, bias, (size_t)rows, terr, sizeof(terr))) {
        fail_at(error, error_size, "adaln fold: %s", terr);
        free(table); free(w); free(bias);
        return 0;
    }
    /* curve mirror (hpp:1076-1082, verified in R5a): position =
       clamp(t,0,1)*(grid-1); idx=min(floor(pos),grid-2); lerp rows idx,idx+1. */
    float tc = t_in < 0.0f ? 0.0f : (t_in > 1.0f ? 1.0f : t_in);
    float pos = tc * (float)(ADALN_TTABLE_ROWS - 1u);
    uint32_t idx = (uint32_t)floorf(pos);
    if (idx > ADALN_TTABLE_ROWS - 2u) idx = ADALN_TTABLE_ROWS - 2u;
    float frac = pos - (float)idx;
    float coef[ADALN_COEF_COLS];
    for (uint32_t c = 0; c < ADALN_COEF_COLS; c++)
        coef[c] = (1.0f - frac) * table[(size_t)idx * ADALN_COEF_COLS + c] +
                  frac * table[(size_t)(idx + 1u) * ADALN_COEF_COLS + c];
    for (uint64_t j = 0; j < rows; j++) {
        float acc = bias[j];
        for (uint32_t c = 0; c < ADALN_COEF_COLS; c++)
            acc += coef[c] * w[(size_t)j * ADALN_COEF_COLS + c];
        bf16_out[j] = f32_to_bf16_rne(acc);
    }
    free(table); free(w); free(bias);
    return 1;
}

void h3_dit_gguf_free(h3_dit_gguf *g) {
    if (!g) return;
    h3_gguf_close(&g->store);
    free(g->entries);
    free(g->metal);
    free(g);
}
