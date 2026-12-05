/* h3_te_gguf implementation. See h3_te_gguf.h for the contract.

   Memory model (user order 2026-12-06, top priority): the GGUF file is
   opened with mmap(PROT_READ) + MADV_RANDOM and never fully expanded.
   fill/materialize paths dequantize one 16k-element chunk into a stack
   scratch and write it straight into the destination Metal buffer, so host
   resident bytes stay chunk-sized regardless of file size.

   Dequant math is a line-for-line port of scripts/te_gguf_validate.py's
   dq_q4k/dq_q5k/dq_q6k/dq_q8_0, themselves validated against the original
   HF safetensors tensors in docs/research/te_gguf_ladder_validation_20261205.md
   (cosine >= 0.99995 tier on the q4/q5 ladder). */

#include "h3_te_gguf.h"

#include "h3_gguf.h"
#include "h3_weights.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/* TE geometry mirrored from h3_text_encoder.c (TEXT_* enums); keep in sync
   with the engine forward — these numbers ARE the TE contract. */
enum {
    TE_LAYERS = 64,             /* engine TEXT_LAYERS (extended 2026-12-06) */
    TE_VOCAB = 151936,
    TE_HIDDEN = 5120,
    TE_INTERMEDIATE = 25600,
    TE_HEAD_DIM = 128
};

#define TE_CHUNK_BLOCKS 64      /* 64 * 256 = 16384 elements per dequant pass */
#define TE_CHUNK_ELEMENTS (TE_CHUNK_BLOCKS * 256u)
#define TE_REQUIRED_WEIGHTS (1 + TE_LAYERS * 11)

static void te_fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list args;
    va_start(args, format);
    vsnprintf(error, error_size, format, args);
    va_end(args);
}

/* ---------------- name rules ---------------- */

typedef struct {
    const char *gguf_suffix;    /* GGUF name tail after "blk.N." */
    const char *engine_suffix;  /* engine name tail after layer prefix */
    uint64_t rows;              /* engine-order rows (GGUF dims[1]) */
    uint64_t cols;              /* engine-order cols (GGUF dims[0]) */
    int required;               /* engine load_text_encoder consumes it */
} te_rule;

static const te_rule TE_LAYER_RULES[] = {
    { "attn_norm.weight",   "input_layernorm.weight",        TE_HIDDEN,       1, 1 },
    { "attn_q.weight",      "self_attn.q_proj.weight",       8192,            TE_HIDDEN, 1 },
    { "attn_k.weight",      "self_attn.k_proj.weight",       1024,            TE_HIDDEN, 1 },
    { "attn_v.weight",      "self_attn.v_proj.weight",       1024,            TE_HIDDEN, 1 },
    { "attn_q_norm.weight", "self_attn.q_norm.weight",       TE_HEAD_DIM,     1, 1 },
    { "attn_k_norm.weight", "self_attn.k_norm.weight",       TE_HEAD_DIM,     1, 1 },
    { "attn_output.weight", "self_attn.o_proj.weight",       TE_HIDDEN,       8192, 1 },
    { "ffn_norm.weight",    "post_attention_layernorm.weight", TE_HIDDEN,     1, 1 },
    { "ffn_gate.weight",    "mlp.gate_proj.weight",          TE_INTERMEDIATE, TE_HIDDEN, 1 },
    { "ffn_up.weight",      "mlp.up_proj.weight",            TE_INTERMEDIATE, TE_HIDDEN, 1 },
    { "ffn_down.weight",    "mlp.down_proj.weight",          TE_HIDDEN,       TE_INTERMEDIATE, 1 },
};

typedef struct {
    const char *gguf_name;
    const char *engine_name;
    uint64_t rows;              /* 0 => accept file shape (optional tensor) */
    uint64_t cols;
    int vector;
    int required;
} te_top_rule;

static const te_top_rule TE_TOP_RULES[] = {
    { "token_embd.weight", "model.language_model.embed_tokens.weight",
      TE_VOCAB, TE_HIDDEN, 0, 1 },
    { "output_norm.weight", "model.language_model.norm.weight",
      TE_HIDDEN, 1, 1, 0 },
    { "output.weight", "lm_head.weight", 0, 0, 0, 0 },
};

/* Accepts only engine-usable quantizations: plain floats and the K-quants
   with a ported, numerically validated dequantizer.  q2_k/q3_k/IQ2_* need a
   block-format port of their own (ladder research round 2) and are rejected
   loudly rather than half-supported. */
static int te_type_supported(uint32_t ggml_type, int vector) {
    switch (ggml_type) {
        case 0: case 1: case 30: return 1;             /* f32/f16/bf16 */
        case 8: case 12: case 13: case 14: return !vector; /* q8_0/q*_k */
        default: return 0;
    }
}

struct h3_te_gguf {
    h3_gguf_file gg;
    int fd;
    uint8_t *map;
    size_t map_elements;
    h3_te_gguf_entry *entries;  /* sorted by engine_name for bsearch */
    size_t count;
    int layer_count;
};

static struct h3_te_gguf *g_te_attached;

/* ---------------- dequantizers (chunk-local scratch) ---------------- */

/* Hardware half->float cast. Mechanism port from hub fe2eb24 (MI-01): the
   hand-rolled normalizer added an extra implicit 1 for SUBNORMAL halves
   (~2x error per q4_K block whose d/dmin is subnormal — TE q4_k_m has
   397,515 such scales in token_embd alone; hub UT golden tensor
   blk.10.attn_k has 10). One `vcvt` is exact IEEE-754. */
static float te_f16_to_f32(uint16_t h) {
    __fp16 half;
    memcpy(&half, &h, sizeof half);
    return (float)half;
}

static float te_bf16_to_f32(uint16_t h) {
    uint32_t bits = (uint32_t)h << 16;
    float value;
    memcpy(&value, &bits, sizeof value);
    return value;
}

static uint16_t te_round_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    bits += 0x7fffu + ((bits >> 16) & 1u);   /* round-to-nearest-even */
    return (uint16_t)(bits >> 16);
}

static uint16_t te_load16(const uint8_t *p) {
    uint16_t v;
    memcpy(&v, p, sizeof v);
    return v;                           /* little-endian host (arm64) */
}

/* K-quant superblock header: d/dmin fp16 + 12 scale/min bytes (q4_k/q5_k). */
static void te_kq_super(const uint8_t *m, float *d, float *dmin,
                        float *sc8, float *mn8) {
    const uint8_t *s = m + 4;
    const uint8_t *hi = m + 12;
    *d = te_f16_to_f32(te_load16(m));
    *dmin = te_f16_to_f32(te_load16(m + 2));
    for (int j = 0; j < 4; j++) {
        sc8[j] = (float)(s[j] & 63u);
        mn8[j] = (float)(s[4 + j] & 63u);
        sc8[4 + j] = (float)((hi[j] & 0xFu) | ((s[j] >> 6) << 4));
        mn8[4 + j] = (float)((hi[j] >> 4) | ((s[4 + j] >> 6) << 4));
    }
}

static void te_dq_q4_k(const uint8_t *blk, float *out /* 256 */) {
    float d, dmin, sc[8], mn[8];
    te_kq_super(blk, &d, &dmin, sc, mn);
    const uint8_t *qs = blk + 16;               /* 128 nibble bytes */
    for (int k = 0; k < 4; k++) {
        float dl = d * sc[2 * k], ml = dmin * mn[2 * k];
        float dh = d * sc[2 * k + 1], mh = dmin * mn[2 * k + 1];
        for (int i = 0; i < 32; i++) {
            out[64 * k + i] = dl * (qs[32 * k + i] & 0xFu) - ml;
            out[64 * k + 32 + i] = dh * (qs[32 * k + i] >> 4) - mh;
        }
    }
}

static void te_dq_q5_k(const uint8_t *blk, float *out /* 256 */) {
    float d, dmin, sc[8], mn[8];
    te_kq_super(blk, &d, &dmin, sc, mn);
    const uint8_t *qh = blk + 16;               /* 32 msb bytes, reused */
    const uint8_t *qs = blk + 48;               /* 128 nibble bytes */
    for (int k = 0; k < 4; k++) {
        uint8_t u1 = (uint8_t)(1u << (2 * k)), u2 = (uint8_t)(2u << (2 * k));
        float dl = d * sc[2 * k], ml = dmin * mn[2 * k];
        float dh = d * sc[2 * k + 1], mh = dmin * mn[2 * k + 1];
        for (int i = 0; i < 32; i++) {
            uint32_t lo = (qs[32 * k + i] & 0xFu) + ((qh[i] & u1) ? 16u : 0u);
            uint32_t hi = (qs[32 * k + i] >> 4) + ((qh[i] & u2) ? 16u : 0u);
            out[64 * k + i] = dl * lo - ml;
            out[64 * k + 32 + i] = dh * hi - mh;
        }
    }
}

static void te_dq_q6_k(const uint8_t *blk, float *out /* 256 */) {
    const uint8_t *ql = blk;                    /* 128 B */
    const uint8_t *qh = blk + 128;              /* 64 B */
    const int8_t *sc = (const int8_t *)(blk + 192); /* 16 B */
    float d = te_f16_to_f32(te_load16(blk + 208));
    for (int c = 0; c < 2; c++) {
        const uint8_t *ql_a = ql + 64 * c;      /* nibbles a: low, high */
        const uint8_t *ql_b = ql_a + 32;
        const uint8_t *qh32 = qh + 32 * c;
        for (int i = 0; i < 32; i++) {
            int half = i < 16 ? 0 : 1;          /* p pattern (16 x 0, 16 x 1) */
            uint8_t q;
            q = (uint8_t)((ql_a[i] & 0xFu) | (((qh32[i] >> 0) & 3u) << 4));
            out[c * 128 + i] = d * (float)sc[8 * c + half] *
                               ((float)(int8_t)q - 32.0f);
            q = (uint8_t)((ql_b[i] & 0xFu) | (((qh32[i] >> 2) & 3u) << 4));
            out[c * 128 + 32 + i] = d * (float)sc[8 * c + half + 2] *
                                    ((float)(int8_t)q - 32.0f);
            q = (uint8_t)((ql_a[i] >> 4) | (((qh32[i] >> 4) & 3u) << 4));
            out[c * 128 + 64 + i] = d * (float)sc[8 * c + half + 4] *
                                    ((float)(int8_t)q - 32.0f);
            q = (uint8_t)((ql_b[i] >> 4) | (((qh32[i] >> 6) & 3u) << 4));
            out[c * 128 + 96 + i] = d * (float)sc[8 * c + half + 6] *
                                    ((float)(int8_t)q - 32.0f);
        }
    }
}

static void te_dq_q8_0(const uint8_t *blk, float *out /* 32 */) {
    float d = te_f16_to_f32(te_load16(blk));
    for (int i = 0; i < 32; i++)
        out[i] = d * (float)(int8_t)blk[2 + i];
}

/* ---------------- registry ---------------- */

static int te_entry_cmp(const void *a, const void *b) {
    const h3_te_gguf_entry *ea = a, *eb = b;
    return strcmp(ea->engine_name, eb->engine_name);
}

/* Derive the engine name for one GGUF tensor, or NULL if unmapped. */
static const te_rule *te_match_layer(const h3_gguf_tensor *tensor,
                                     char *engine_name, size_t name_size,
                                     int *layer_out) {
    unsigned long layer;
    if (strncmp(tensor->name, "blk.", 4) != 0) return NULL;
    char *end = NULL;
    layer = strtoul(tensor->name + 4, &end, 10);
    if (!end || end == tensor->name + 4 || layer > 1000 || *end != '.')
        return NULL;
    for (size_t i = 0; i < sizeof TE_LAYER_RULES / sizeof TE_LAYER_RULES[0];
         i++) {
        const te_rule *rule = &TE_LAYER_RULES[i];
        if (strcmp(end + 1, rule->gguf_suffix) != 0) continue;
        int length = snprintf(engine_name, name_size,
                              "model.language_model.layers.%lu.%s",
                              layer, rule->engine_suffix);
        if (length < 0 || (size_t)length >= name_size) return NULL;
        *layer_out = (int)layer;
        return rule;
    }
    return NULL;
}

static const te_top_rule *te_match_top(const h3_gguf_tensor *tensor,
                                       char *engine_name, size_t name_size) {
    for (size_t i = 0; i < sizeof TE_TOP_RULES / sizeof TE_TOP_RULES[0]; i++) {
        const te_top_rule *rule = &TE_TOP_RULES[i];
        if (strcmp(tensor->name, rule->gguf_name) != 0) continue;
        snprintf(engine_name, name_size, "%s", rule->engine_name);
        return rule;
    }
    return NULL;
}

static int te_validate_entry(const h3_gguf_tensor *tensor,
                             uint64_t rows, uint64_t cols, int vector,
                             const char *engine_name, char *error,
                             size_t error_size) {
    uint32_t blck = 1, block_bytes = 0;
    if (vector) {
        if (tensor->ndim != 1) {
            te_fail(error, error_size, "TE GGUF %s: engine wants a vector, "
                    "GGUF has rank %d", tensor->name, tensor->ndim);
            return 0;
        }
        if (rows && tensor->dims[0] != rows) {
            te_fail(error, error_size, "TE GGUF %s: %llu elements, engine "
                    "%s needs %llu", tensor->name,
                    (unsigned long long)tensor->dims[0], engine_name,
                    (unsigned long long)rows);
            return 0;
        }
    } else {
        if (tensor->ndim != 2) {
            te_fail(error, error_size, "TE GGUF %s: engine wants rank 2, "
                    "GGUF has rank %d", tensor->name, tensor->ndim);
            return 0;
        }
        /* GGUF dims are reversed relative to engine (rows, cols). */
        if (rows && (tensor->dims[1] != rows || tensor->dims[0] != cols)) {
            te_fail(error, error_size, "TE GGUF %s: GGUF shape %llu x %llu "
                    "(engine-order %llu x %llu), engine %s needs %llu x %llu",
                    tensor->name,
                    (unsigned long long)tensor->dims[0],
                    (unsigned long long)tensor->dims[1],
                    (unsigned long long)tensor->dims[1],
                    (unsigned long long)tensor->dims[0], engine_name,
                    (unsigned long long)rows, (unsigned long long)cols);
            return 0;
        }
        if (rows) cols = tensor->dims[0];
        if (!h3_ggml_type_info(tensor->ggml_type, &blck, &block_bytes) ||
            cols % blck != 0) {
            te_fail(error, error_size, "TE GGUF %s: %llu columns not aligned "
                    "to %u-element blocks of its quantization",
                    tensor->name, (unsigned long long)cols, blck);
            return 0;
        }
    }
    if (!te_type_supported(tensor->ggml_type, vector)) {
        te_fail(error, error_size, "TE GGUF %s: ggml_type %u (%s) has no TE "
                "dequantizer yet", tensor->name, tensor->ggml_type,
                tensor->type_name ? tensor->type_name : "?");
        return 0;
    }
    return 1;
}

h3_te_gguf *h3_te_gguf_open(const char *path, char *error, size_t error_size) {
    struct h3_te_gguf *g = calloc(1, sizeof *g);
    if (!g) {
        te_fail(error, error_size, "out of memory opening TE GGUF");
        return NULL;
    }
    g->fd = -1;
    if (!h3_gguf_open(path, &g->gg, error, error_size)) { free(g); return NULL; }
    if (g->gg.tensor_count != g->gg.n_tensors) {
        te_fail(error, error_size, "TE GGUF tensor count mismatch");
        goto fail_gg;
    }
    if (g->gg.tensor_count > (size_t)INT_MAX) {
        te_fail(error, error_size, "TE GGUF has too many tensors");
        goto fail_gg;
    }
    g->fd = open(path, O_RDONLY);
    if (g->fd < 0) {
        te_fail(error, error_size, "cannot reopen TE GGUF %s: %s", path,
                strerror(errno));
        goto fail_gg;
    }
    g->map = mmap(NULL, (size_t)g->gg.file_size, PROT_READ, MAP_SHARED,
                  g->fd, 0);
    if (g->map == MAP_FAILED) {
        te_fail(error, error_size, "cannot mmap TE GGUF %s (%llu bytes)",
                path, (unsigned long long)g->gg.file_size);
        g->map = NULL;
        goto fail_close;
    }
    g->map_elements = (size_t)g->gg.file_size;
    if (g->gg.data_start < g->gg.file_size)
        madvise(g->map + g->gg.data_start, (size_t)(g->gg.file_size -
                  g->gg.data_start), MADV_RANDOM);

    char engine_name[128];
    g->entries = calloc(g->gg.tensor_count, sizeof *g->entries);
    if (!g->entries) {
        te_fail(error, error_size, "out of memory mapping TE tensors");
        goto fail_close;
    }
    int max_layer = -1;
    for (size_t index = 0; index < g->gg.tensor_count; index++) {
        const h3_gguf_tensor *tensor = h3_gguf_tensor_at(&g->gg, index);
        const te_rule *rule;
        int layer = -1, vector = 0;
        uint64_t rows = 0, cols = 1;
        rule = te_match_layer(tensor, engine_name, sizeof engine_name, &layer);
        if (rule) {
            rows = rule->rows; cols = rule->cols;
            vector = rule->cols == 1;
            if (layer > max_layer) max_layer = layer;
        } else {
            const te_top_rule *top = te_match_top(tensor, engine_name,
                                                  sizeof engine_name);
            if (!top) {
                te_fail(error, error_size, "TE GGUF tensor %s does not map "
                        "onto any engine TE weight", tensor->name);
                goto fail_close;
            }
            rows = top->rows ? top->rows
                             : (tensor->ndim == 2 ? tensor->dims[1] : tensor->dims[0]);
            cols = top->cols ? top->cols
                             : (tensor->ndim == 2 ? tensor->dims[0] : 1);
            vector = top->vector;
        }
        if (!te_validate_entry(tensor, rows, cols, vector, engine_name,
                               error, error_size))
            goto fail_close;
        h3_te_gguf_entry *entry = &g->entries[g->count++];
        snprintf(entry->engine_name, sizeof entry->engine_name, "%s",
                 engine_name);
        entry->gguf_name = tensor->name;
        entry->type_name = tensor->type_name;
        entry->ggml_type = tensor->ggml_type;
        entry->rows = tensor->ndim == 1 ? tensor->dims[0] : tensor->dims[1];
        entry->cols = tensor->ndim == 1 ? 1 : tensor->dims[0];
        entry->payload_bytes = tensor->nbytes;
        entry->reserved = 0;
    }
    if (max_layer + 1 < TE_LAYERS) {
        te_fail(error, error_size, "TE GGUF holds %d layers, engine needs %d",
                max_layer + 1, TE_LAYERS);
        goto fail_close;
    }
    g->layer_count = max_layer + 1;

    qsort(g->entries, g->count, sizeof *g->entries, te_entry_cmp);
    for (size_t index = 1; index < g->count; index++) {
        if (strcmp(g->entries[index - 1].engine_name,
                   g->entries[index].engine_name) == 0) {
            te_fail(error, error_size, "duplicate TE tensor mapping for %s",
                    g->entries[index].engine_name);
            goto fail_close;
        }
    }
    /* The engine consumes embed + TE_LAYERS x 11 weights (TE_LAYERS = 64
       after the 2026-12-06 ruling); every one must exist. */
    {
        char missing[256] = "";
        size_t missing_len = 0;
        for (int layer = 0; layer < TE_LAYERS; layer++) {
            for (size_t rule = 0;
                 rule < sizeof TE_LAYER_RULES / sizeof TE_LAYER_RULES[0];
                 rule++) {
                char name[128];
                snprintf(name, sizeof name,
                         "model.language_model.layers.%d.%s", layer,
                         TE_LAYER_RULES[rule].engine_suffix);
                if (h3_te_gguf_find(g, name)) continue;
                if (missing_len < sizeof missing - 64)
                    missing_len += (size_t)snprintf(
                        missing + missing_len, sizeof missing - missing_len,
                        "%s%s", missing_len ? ", " : "", name);
            }
        }
        if (!h3_te_gguf_find(g,
                             "model.language_model.embed_tokens.weight")) {
            snprintf(missing, sizeof missing,
                     "model.language_model.embed_tokens.weight");
            missing_len = strlen(missing);
        }
        if (missing_len) {
            te_fail(error, error_size, "TE GGUF lacks required engine "
                    "weights: %s", missing);
            goto fail_close;
        }
    }
    return g;

fail_close:
    if (g->map) munmap(g->map, g->map_elements);
    close(g->fd);
fail_gg:
    h3_gguf_close(&g->gg);
    free(g->entries);
    free(g);
    return NULL;
}

void h3_te_gguf_close(h3_te_gguf *g) {
    if (!g) return;
    if (g->map) munmap(g->map, g->map_elements);
    if (g->fd >= 0) close(g->fd);
    h3_gguf_close(&g->gg);
    free(g->entries);
    free(g);
}

int h3_te_gguf_attach_path(const char *path, char *error, size_t error_size) {
    if (g_te_attached) {
        te_fail(error, error_size, "a TE GGUF binding is already attached");
        return 0;
    }
    struct h3_te_gguf *g = h3_te_gguf_open(path, error, error_size);
    if (!g) return 0;
    g_te_attached = g;   /* routing: h3_weights.c queries h3_te_gguf_current()
                            and prefers this chunked binding over the whole-
                            tensor scan adapter; no callback setter needed. */
    return 1;
}

void h3_te_gguf_detach(void) {
    if (!g_te_attached) return;
    struct h3_te_gguf *g = g_te_attached;
    g_te_attached = NULL;
    h3_te_gguf_close(g);
}

const h3_te_gguf *h3_te_gguf_current(void) { return g_te_attached; }

int h3_te_gguf_has(const h3_te_gguf *g, const char *engine_name, int ndim,
                   const uint64_t *shape) {
    if (!g || (ndim != 1 && ndim != 2)) return 0;
    const h3_te_gguf_entry *entry = h3_te_gguf_find(g, engine_name);
    if (!entry) return 0;
    uint64_t want_rows = shape[0];
    uint64_t want_cols = ndim == 1 ? 1 : shape[1];
    return entry->rows == want_rows && entry->cols == want_cols;
}

h3_gpu_tensor *h3_te_gguf_try_materialize_bf16(const h3_te_gguf *g,
                                               h3_gpu *gpu,
                                               const char *engine_name,
                                               int ndim, const uint64_t *shape,
                                               char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!g || !h3_te_gguf_find(g, engine_name))
        return NULL;  /* unmapped name: silent miss, caller falls through */
    return h3_te_gguf_materialize_bf16(g, gpu, engine_name, ndim, shape, error,
                                       error_size);
}

const h3_te_gguf_entry *h3_te_gguf_find(const h3_te_gguf *g,
                                        const char *engine_name) {
    if (!g || !engine_name) return NULL;
    h3_te_gguf_entry probe;
    probe.engine_name[0] = '\0';
    snprintf((char *)probe.engine_name, sizeof probe.engine_name, "%s",
             engine_name);
    const char *name = probe.engine_name;
    size_t low = 0, high = g->count;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        int cmp = strcmp(g->entries[mid].engine_name, name);
        if (cmp == 0) return &g->entries[mid];
        if (cmp < 0) low = mid + 1; else high = mid;
    }
    return NULL;
}

size_t h3_te_gguf_entry_count(const h3_te_gguf *g) {
    return g ? g->count : 0;
}

const h3_te_gguf_entry *h3_te_gguf_entry_at(const h3_te_gguf *g, size_t index) {
    if (!g || index >= g->count) return NULL;
    return &g->entries[index];
}

uint32_t h3_te_gguf_type_count(const h3_te_gguf *g, uint32_t ggml_type) {
    if (!g) return 0;
    uint32_t count = 0;
    for (size_t index = 0; index < g->count; index++)
        if (g->entries[index].ggml_type == ggml_type) count++;
    return count;
}

int h3_te_gguf_layer_count(const h3_te_gguf *g) {
    return g ? g->layer_count : 0;
}

/* ---------------- readers ---------------- */

/* Pointer to the payload of a tensor's element range; quantized tensors
   index by blocks (row-aligned: every supported cols is a block multiple). */
static const uint8_t *te_payload_at(const struct h3_te_gguf *g,
                                    const h3_gguf_tensor *tensor,
                                    uint64_t element_offset,
                                    uint32_t blck, uint32_t block_bytes) {
    uint64_t base = g->gg.data_start + tensor->offset;
    if (blck <= 1) {
        uint64_t elem_bytes = block_bytes;      /* scalar traits: per elem */
        return g->map + base + element_offset * elem_bytes;
    }
    uint64_t blocks = element_offset / blck;
    return g->map + base + blocks * block_bytes;
}

static int te_dequant_blocks(const h3_te_gguf_entry *entry, uint32_t blocks,
                             const uint8_t *src, float *out) {
    switch (entry->ggml_type) {
        case 12:
            for (uint32_t b = 0; b < blocks; b++)
                te_dq_q4_k(src + (size_t)b * 144, out + (size_t)b * 256);
            return 1;
        case 13:
            for (uint32_t b = 0; b < blocks; b++)
                te_dq_q5_k(src + (size_t)b * 176, out + (size_t)b * 256);
            return 1;
        case 14:
            for (uint32_t b = 0; b < blocks; b++)
                te_dq_q6_k(src + (size_t)b * 210, out + (size_t)b * 256);
            return 1;
        case 8:
            for (uint32_t b = 0; b < blocks; b++)
                te_dq_q8_0(src + (size_t)b * 34, out + (size_t)b * 32);
            return 1;
        default: return 0;
    }
}

static const h3_gguf_tensor *te_tensor_of(const h3_te_gguf *g,
                                          const h3_te_gguf_entry *entry) {
    for (size_t index = 0; index < g->gg.tensor_count; index++)
        if (g->gg.tensors[index].name == entry->gguf_name)
            return &g->gg.tensors[index];
    return NULL;
}

int h3_te_gguf_expand_rows_f32(const h3_te_gguf *g, const char *engine_name,
                                size_t row0, size_t nrows, float *out,
                                size_t out_floats, char *error,
                                size_t error_size) {
    const h3_te_gguf_entry *entry = h3_te_gguf_find(g, engine_name);
    if (!entry) {
        te_fail(error, error_size, "TE GGUF has no engine weight %s",
                engine_name);
        return 0;
    }
    const h3_gguf_tensor *tensor = te_tensor_of(g, entry);
    if (!tensor) {
        te_fail(error, error_size, "TE GGUF entry %s lost its tensor",
                engine_name);
        return 0;
    }
    uint32_t blck = 1, block_bytes = 0;
    if (!h3_ggml_type_info(entry->ggml_type, &blck, &block_bytes)) {
        te_fail(error, error_size, "TE GGUF %s: unknown ggml_type %u",
                engine_name, entry->ggml_type);
        return 0;
    }
    uint64_t cols = entry->cols, rows = entry->rows;
    if (row0 + nrows > rows || nrows * cols > out_floats) {
        te_fail(error, error_size, "TE GGUF %s: rows %zu..%zu exceed tensor "
                "or output buffer", engine_name, row0, row0 + nrows);
        return 0;
    }
    if (blck <= 1) {
        for (size_t r = 0; r < nrows; r++) {
            const uint8_t *src = te_payload_at(g, tensor,
                (uint64_t)(row0 + r) * cols, blck, block_bytes);
            for (uint64_t c = 0; c < cols; c++) {
                if (entry->ggml_type == 0) {
                    float value;
                    memcpy(&value, src + c * 4, sizeof value);
                    out[r * cols + c] = value;
                } else if (entry->ggml_type == 30) {
                    out[r * cols + c] = te_bf16_to_f32(te_load16(src + c * 2));
                } else {
                    out[r * cols + c] = te_f16_to_f32(te_load16(src + c * 2));
                }
            }
        }
        return 1;
    }
    uint64_t blocks_per_row = cols / blck;
    float scratch[256];
    for (size_t r = 0; r < nrows; r++) {
        const uint8_t *src = te_payload_at(g, tensor, (uint64_t)(row0 + r) *
                                           cols, blck, block_bytes);
        for (uint64_t b = 0; b < blocks_per_row; b++) {
            if (!te_dequant_blocks(entry, 1, src + (size_t)b * block_bytes,
                                   scratch)) {
                te_fail(error, error_size, "TE GGUF %s: no dequantizer for "
                        "type %u", engine_name, entry->ggml_type);
                return 0;
            }
            memcpy(out + r * cols + b * blck, scratch, blck * sizeof *scratch);
        }
    }
    return 1;
}

/* Chunked fill: one chunk = TE_CHUNK_BLOCKS blocks (16k elements) read from
   the mmap, dequantized to floats, rounded to bf16, and written into the
   destination Metal buffer. Host scratch never exceeds ~100 KB. */
static int te_fill_bf16_entry(const h3_te_gguf *g,
                              const h3_te_gguf_entry *entry,
                              h3_gpu_tensor *destination, char *error,
                              size_t error_size) {
    const h3_gguf_tensor *tensor = te_tensor_of(g, entry);
    if (!tensor) {
        te_fail(error, error_size, "TE GGUF entry %s lost its tensor",
                entry->engine_name);
        return 0;
    }
    uint32_t blck = 1, block_bytes = 0;
    if (!h3_ggml_type_info(entry->ggml_type, &blck, &block_bytes)) {
        te_fail(error, error_size, "TE GGUF %s: unknown ggml_type %u",
                entry->engine_name, entry->ggml_type);
        return 0;
    }
    size_t elements = (size_t)entry->rows * (size_t)entry->cols;
    if (h3_gpu_tensor_elements(destination) != elements ||
        h3_gpu_tensor_dtype(destination) != H3_GPU_BF16) {
        te_fail(error, error_size, "TE GGUF %s: destination buffer does not "
                "match %llu x %llu bf16", entry->engine_name,
                (unsigned long long)entry->rows,
                (unsigned long long)entry->cols);
        return 0;
    }
    /* bf16 payload: zero-copy range writes straight from the mmap. */
    if (entry->ggml_type == 30) {
        const uint8_t *src = te_payload_at(g, tensor, 0, blck, block_bytes);
        for (size_t pos = 0; pos < elements; pos += TE_CHUNK_ELEMENTS) {
            size_t n = elements - pos < TE_CHUNK_ELEMENTS ?
                       elements - pos : TE_CHUNK_ELEMENTS;
            if (!h3_gpu_tensor_write_bf16_range(destination, pos,
                    (const uint16_t *)(src + pos * 2), n)) {
                te_fail(error, error_size, "TE GGUF %s: cannot write tensor",
                        entry->engine_name);
                return 0;
            }
        }
        return 1;
    }
    float scratch_f32[TE_CHUNK_ELEMENTS];
    uint16_t scratch_bf16[TE_CHUNK_ELEMENTS];
    if (blck <= 1) {         /* f32 / f16 vectors */
        const uint8_t *src = te_payload_at(g, tensor, 0, blck, block_bytes);
        for (size_t pos = 0; pos < elements; pos += TE_CHUNK_ELEMENTS) {
            size_t n = elements - pos < TE_CHUNK_ELEMENTS ?
                       elements - pos : TE_CHUNK_ELEMENTS;
            for (size_t i = 0; i < n; i++) {
                float value;
                if (entry->ggml_type == 0)
                    memcpy(&value, src + (pos + i) * 4, sizeof value);
                else
                    value = te_f16_to_f32(te_load16(src + (pos + i) * 2));
                scratch_bf16[i] = te_round_bf16(value);
            }
            if (!h3_gpu_tensor_write_bf16_range(destination, pos, scratch_bf16,
                                                n)) {
                te_fail(error, error_size, "TE GGUF %s: cannot write tensor",
                        entry->engine_name);
                return 0;
            }
        }
        return 1;
    }
    size_t total_blocks = elements / blck;
    size_t chunk_blocks = blck == 256 ? TE_CHUNK_BLOCKS
                                      : TE_CHUNK_ELEMENTS / blck;
    const uint8_t *src = te_payload_at(g, tensor, 0, blck, block_bytes);
    for (size_t base = 0; base < total_blocks; base += chunk_blocks) {
        size_t blocks = total_blocks - base < chunk_blocks ?
                        total_blocks - base : chunk_blocks;
        if (!te_dequant_blocks(entry, (uint32_t)blocks,
                               src + base * block_bytes, scratch_f32)) {
            te_fail(error, error_size, "TE GGUF %s: no dequantizer for type "
                    "%u", entry->engine_name, entry->ggml_type);
            return 0;
        }
        size_t n = blocks * blck;
        for (size_t i = 0; i < n; i++)
            scratch_bf16[i] = te_round_bf16(scratch_f32[i]);
        if (!h3_gpu_tensor_write_bf16_range(destination, base * blck,
                                            scratch_bf16, n)) {
            te_fail(error, error_size, "TE GGUF %s: cannot write tensor",
                    entry->engine_name);
            return 0;
        }
    }
    return 1;
}

int h3_te_gguf_fill_bf16(const h3_te_gguf *g, const char *engine_name,
                         h3_gpu_tensor *destination, char *error,
                         size_t error_size) {
    const h3_te_gguf_entry *entry = h3_te_gguf_find(g, engine_name);
    if (!entry) {
        te_fail(error, error_size, "TE GGUF has no engine weight %s",
                engine_name);
        return 0;
    }
    return te_fill_bf16_entry(g, entry, destination, error, error_size);
}

h3_gpu_tensor *h3_te_gguf_materialize_bf16(const h3_te_gguf *g, h3_gpu *gpu,
                                           const char *engine_name, int ndim,
                                           const uint64_t *shape, char *error,
                                           size_t error_size) {
    const h3_te_gguf_entry *entry = h3_te_gguf_find(g, engine_name);
    if (!entry) {
        te_fail(error, error_size, "TE GGUF has no engine weight %s",
                engine_name);
        return NULL;
    }
    uint64_t want_rows = shape[0];
    uint64_t want_cols = ndim == 1 ? 1 : shape[1];
    if ((ndim != 1 && ndim != 2) || entry->rows != want_rows ||
        entry->cols != want_cols) {
        te_fail(error, error_size, "TE GGUF %s: engine asks %dD %llu x %llu, "
                "GGUF holds %llu x %llu", engine_name, ndim,
                (unsigned long long)want_rows, (unsigned long long)want_cols,
                (unsigned long long)entry->rows,
                (unsigned long long)entry->cols);
        return NULL;
    }
    size_t elements = (size_t)entry->rows * (size_t)entry->cols;
    h3_gpu_tensor *tensor = h3_gpu_tensor_new_bf16(gpu, elements);
    if (!tensor) {
        te_fail(error, error_size, "cannot allocate TE weight %s: %s",
                engine_name, h3_gpu_error(gpu));
        return NULL;
    }
    if (!te_fill_bf16_entry(g, entry, tensor, error, error_size)) {
        h3_gpu_tensor_free(tensor);
        return NULL;
    }
    return tensor;
}
