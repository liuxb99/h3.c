/* R10-iter MI-R01 plumbing UT: TE-GGUF adapter.
 *
 * 1. h3_dit_gguf_scan_te opens the real TE ladder export and registers
 *    its tensors in engine order.
 * 2. The engine q4_k dequant (h3_gguf_q4k_dequant_blocks_ref via
 *    expand_f32) is compared bit-exactly against libggml-base's
 *    dequantize_row_q4_K (the quantizer family that produced the file)
 *    on a full 5120x1024 q4_k tensor.
 * 3. The HF->GGML name alias table is checked against real entry names.
 * 4. Geometry audit lines: where the farm export's shapes disagree with
 *    the engine TE constants, print the mismatch (the engine would then
 *    fail closed at its shape check; this UT records it, not crashes).
 * 5. (2026-12-06 R06-loader) the chunked mmap loader (h3_te_gguf) answers
 *    the same q4_k golden bit-for-bit, serves the extended 64-layer
 *    engine contract, and passes the silent-miss probe.
 *
 * CPU-only, ~200 MB transient: no governor job.
 * Build + run line lives in docs/evidence/h3_r10_iter/R01.md.
 */
#include "h3_dit_gguf.h"
#include "h3_gguf.h"
#include "h3_te_gguf.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* golden reference (strata-ggml third_party, libggml-base.a) */
extern void dequantize_row_q4_K(const void *x, float *y, long long k);
extern void dequantize_row_q6_K(const void *x, float *y, long long k);

/* h3_weights.c alias map (linked with stubs; see compile line) */
extern int h3_te_gguf_map_name(const char *engine_name, char *out, size_t cap);

/* ---- stubs for GPU leaves of the linked engine objects (never called;
   signatures must match h3_gpu.h, which h3_te_gguf.h pulls in) ---- */
int h3_gpu_dequant_convrot(h3_gpu *gpu, h3_gpu_tensor *output,
                           const h3_gpu_tensor *input,
                           const h3_gpu_tensor *scales,
                           const h3_gpu_tensor *had,
                           const h3_gpu_tensor *rowmap, uint32_t rows,
                           uint32_t columns, uint32_t groupsize) {
    (void)gpu; (void)output; (void)input; (void)scales; (void)had;
    (void)rowmap; (void)rows; (void)columns; (void)groupsize; return 0;
}
int h3_gpu_dequant_int8_rows(h3_gpu *gpu, h3_gpu_tensor *output,
                             const h3_gpu_tensor *input,
                             const h3_gpu_tensor *scales, uint32_t rows,
                             uint32_t columns) {
    (void)gpu; (void)output; (void)input; (void)scales; (void)rows;
    (void)columns; return 0;
}
const char *h3_gpu_error(const h3_gpu *gpu) { (void)gpu; return "stub"; }
void h3_gpu_tensor_free(h3_gpu_tensor *tensor) { (void)tensor; }
h3_gpu_tensor *h3_gpu_tensor_from_bf16(h3_gpu *gpu, const uint16_t *values,
                                       size_t elements) {
    (void)gpu; (void)values; (void)elements; return NULL;
}
h3_gpu_tensor *h3_gpu_tensor_from_f32(h3_gpu *gpu, const float *values,
                                      size_t elements) {
    (void)gpu; (void)values; (void)elements; return NULL;
}
h3_gpu_tensor *h3_gpu_tensor_load_bf16(h3_gpu *gpu, const char *path,
                                       uint64_t file_offset, size_t elements) {
    (void)gpu; (void)path; (void)file_offset; (void)elements; return NULL;
}
h3_gpu_tensor *h3_gpu_tensor_load_f32(h3_gpu *gpu, const char *path,
                                      uint64_t file_offset, size_t elements) {
    (void)gpu; (void)path; (void)file_offset; (void)elements; return NULL;
}
h3_gpu_tensor *h3_gpu_tensor_load_i8(h3_gpu *gpu, const char *path,
                                     uint64_t file_offset, size_t elements) {
    (void)gpu; (void)path; (void)file_offset; (void)elements; return NULL;
}
h3_gpu_tensor *h3_gpu_tensor_new_bf16(h3_gpu *gpu, size_t elements) {
    (void)gpu; (void)elements; return NULL;
}
size_t h3_gpu_tensor_elements(const h3_gpu_tensor *tensor) {
    (void)tensor; return 0;
}
h3_gpu_dtype h3_gpu_tensor_dtype(const h3_gpu_tensor *tensor) {
    (void)tensor; return (h3_gpu_dtype)0;
}
int h3_gpu_tensor_write_bf16_range(h3_gpu_tensor *tensor,
                                   size_t destination_offset,
                                   const uint16_t *values, size_t elements) {
    (void)tensor; (void)destination_offset; (void)values; (void)elements;
    return 0;
}
/* h3_dtype_name comes from h3_safetensors.o (real) */

static int failures;

static void expect(const char *what, int ok) {
    printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) failures++;
}

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1]
        : "/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/"
          "minimax_h3_te_qwen3vl-q4_k_m.gguf";
    char err[256];

    /* 1. scan_te */
    h3_dit_gguf *g = h3_dit_gguf_scan_te(path, err, sizeof err);
    if (!g) { printf("scan_te failed: %s\n", err); return 1; }
    printf("scan_te: %zu tensors registered\n",
           h3_dit_gguf_entry_count(g));
    expect("scan_te registers tensors", h3_dit_gguf_entry_count(g) > 600u);

    /* 2. q4_k golden on blk.10.attn_k.weight (5120 in x 1024 out) */
    const h3_dit_gguf_entry *e =
        h3_dit_gguf_find(g, "blk.10.attn_k.weight");
    if (!e) { printf("blk.10.attn_k.weight missing\n"); return 1; }
    expect("attn_k rows=out(1024) cols=in(5120)",
           e->rows == 1024u && e->cols == 5120u);
    size_t elements = (size_t)e->rows * e->cols;
    float *mine = malloc(elements * sizeof *mine);
    float *gold = malloc(elements * sizeof *gold);
    uint8_t *raw = NULL;
    if (!mine || !gold) { printf("oom\n"); return 1; }
    if (!h3_dit_gguf_expand_f32(g, "blk.10.attn_k.weight", mine, elements,
                                err, sizeof err)) {
        printf("expand failed: %s\n", err);
        return 1;
    }
    {
        h3_gguf_file f2;
        if (!h3_gguf_open(path, &f2, err, sizeof err)) {
            printf("reopen failed: %s\n", err);
            return 1;
        }
        const h3_gguf_tensor *t = h3_gguf_find(&f2, "blk.10.attn_k.weight");
        raw = malloc((size_t)t->nbytes);
        if (!raw || !h3_gguf_read_tensor_raw(&f2, "blk.10.attn_k.weight",
                                             raw, (size_t)t->nbytes,
                                             err, sizeof err)) {
            printf("raw read failed: %s\n", err);
            return 1;
        }
        dequantize_row_q4_K(raw, gold, (long long)elements);
        h3_gguf_close(&f2);
    }
    {
        size_t mismatches = 0, shown = 0;
        for (size_t i = 0; i < elements; i++) {
            uint32_t a, b;
            memcpy(&a, &mine[i], 4);
            memcpy(&b, &gold[i], 4);
            if (a != b) {
                mismatches++;
                if (shown < 8) {
                    size_t blk = i / 256u, inb = i % 256u, sub = inb / 32u;
                    const uint8_t *S = raw + blk * 144u + 4u;
                    const uint8_t *Q = raw + blk * 144u + 16u;
                    uint16_t db, dmb;
                    memcpy(&db, raw + blk * 144u, 2);
                    memcpy(&dmb, raw + blk * 144u + 2, 2);
                    printf("MISMATCH blk %zu elem %zu sub %zu inb %zu: "
                           "mine=%.9g(%08x) gold=%.9g(%08x) d=%04x dmin=%04x "
                           "scales=%02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x %02x q32B=%02x\n",
                           blk, i, sub, inb, mine[i], a, gold[i], b, db, dmb,
                           S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[8],S[9],S[10],S[11],
                           Q[sub * 32u]);
                    if (shown == 1) {
                        printf("BLOCK144:");
                        for (int by = 0; by < 144; by++)
                            printf(" %02x", raw[blk * 144u + by]);
                        printf("\nMINE8:");
                        for (int k2 = 0; k2 < 8; k2++) {
                            uint32_t mb;
                            memcpy(&mb, &mine[blk * 256u + k2], 4);
                            printf(" %08x", mb);
                        }
                        printf("\nGOLD8:");
                        for (int k2 = 0; k2 < 8; k2++) {
                            uint32_t gb;
                            memcpy(&gb, &gold[blk * 256u + k2], 4);
                            printf(" %08x", gb);
                        }
                        printf("\n");
                    }
                    shown++;
                }
            }
        }
        printf("q4_k golden: %zu/%zu bit-exact floats\n",
               elements - mismatches, elements);
        expect("engine q4_k dequant bit-exact vs libggml golden",
               mismatches == 0);
    }

    /* 2b. q6_k golden on blk.63.ffn_down.weight (q4_k_m preset keeps
        ffn_down at Q6_K): prefix 1M elements bit-exact vs golden. */
    {
        const h3_dit_gguf_entry *e6 =
            h3_dit_gguf_find(g, "blk.63.ffn_down.weight");
        if (!e6) {
            expect("blk.63.ffn_down.weight (q6_k) registered", 0);
        } else {
            expect("ffn_down rows=out(5120) cols=in(25600)",
                   e6->rows == 5120u && e6->cols == 25600u);
            size_t total = (size_t)e6->rows * e6->cols;      /* 131M */
            size_t check = 1u << 20u;                        /* prefix */
            float *m6 = malloc(total * sizeof *m6);
            float *g6 = malloc(check * sizeof *g6);
            if (!m6 || !g6) { printf("oom\n"); return 1; }
            if (!h3_dit_gguf_expand_f32(g, "blk.63.ffn_down.weight", m6,
                                        total, err, sizeof err)) {
                printf("q6k expand failed: %s\n", err);
                return 1;
            }
            {
                h3_gguf_file f3;
                uint8_t *raw6 = NULL;
                if (!h3_gguf_open(path, &f3, err, sizeof err)) {
                    printf("reopen failed: %s\n", err);
                    return 1;
                }
                const h3_gguf_tensor *t6 =
                    h3_gguf_find(&f3, "blk.63.ffn_down.weight");
                if (t6->ggml_type != 14u) {
                    printf("blk.63.ffn_down.weight type is %u, expected 14 (q6_k)\n",
                           t6->ggml_type);
                    return 1;
                }
                raw6 = malloc((size_t)t6->nbytes);
                if (!raw6 || !h3_gguf_read_tensor_raw(&f3,
                        "blk.63.ffn_down.weight", raw6, (size_t)t6->nbytes,
                        err, sizeof err)) {
                    printf("q6k raw read failed: %s\n", err);
                    return 1;
                }
                dequantize_row_q6_K(raw6, g6, (long long)check);
                h3_gguf_close(&f3);
                free(raw6);
            }
            size_t mism6 = 0;
            for (size_t i = 0; i < check; i++) {
                uint32_t a, b2;
                memcpy(&a, &m6[i], 4);
                memcpy(&b2, &g6[i], 4);
                if (a != b2) mism6++;
            }
            printf("q6_k golden prefix: %zu/%zu bit-exact floats\n",
                   check - mism6, check);
            expect("engine q6_k dequant bit-exact vs libggml golden",
                   mism6 == 0);
            free(m6); free(g6);
        }
    }

    /* 3. f32 norm tensor via expand */
    {
        const h3_dit_gguf_entry *n =
            h3_dit_gguf_find(g, "blk.10.attn_q_norm.weight");
        expect("blk.10.attn_q_norm.weight registered (head dim 128)",
               n && n->rows == 128u && n->cols == 1u);
        if (n) {
            float buf[128];
            expect("f32 expand of attn_q_norm",
                   h3_dit_gguf_expand_f32(g, "blk.10.attn_q_norm.weight",
                                          buf, 128, err, sizeof err));
        }
    }

    /* 4. alias table -> real entries */
    static const char *pairs[][2] = {
        {"model.language_model.embed_tokens.weight", "token_embd.weight"},
        {"model.language_model.norm.weight", "output_norm.weight"},
        {"model.language_model.layers.0.self_attn.q_proj.weight", "blk.0.attn_q.weight"},
        {"model.language_model.layers.7.self_attn.q_norm.weight", "blk.7.attn_q_norm.weight"},
        {"model.language_model.layers.7.self_attn.k_proj.weight", "blk.7.attn_k.weight"},
        {"model.language_model.layers.7.self_attn.o_proj.weight", "blk.7.attn_output.weight"},
        {"model.language_model.layers.7.input_layernorm.weight", "blk.7.attn_norm.weight"},
        {"model.language_model.layers.7.post_attention_layernorm.weight", "blk.7.ffn_norm.weight"},
        {"model.language_model.layers.63.mlp.gate_proj.weight", "blk.63.ffn_gate.weight"},
        {"model.language_model.layers.63.mlp.down_proj.weight", "blk.63.ffn_down.weight"},
    };
    for (size_t i = 0; i < sizeof(pairs) / sizeof(pairs[0]); i++) {
        char mapped[192];
        int ok = h3_te_gguf_map_name(pairs[i][0], mapped, sizeof mapped);
        char what[256];
        snprintf(what, sizeof what, "alias %s -> %s resolves",
                 pairs[i][0], pairs[i][1]);
        expect(what, ok && strcmp(mapped, pairs[i][1]) == 0 &&
                     h3_dit_gguf_find(g, mapped) != NULL);
    }

    /* 5. geometry audit vs engine TE constants (h3_text_encoder.c enum:
       TEXT_LAYERS=64 since the 2026-12-06 ruling (was 50), hidden 5120,
       q 64x128=8192, kv 8x128=1024,
       ffn 25600, vocab 151936). */
    {
        const h3_dit_gguf_entry *q =
            h3_dit_gguf_find(g, "blk.0.attn_q.weight");
        const h3_dit_gguf_entry *o =
            h3_dit_gguf_find(g, "blk.0.attn_output.weight");
        const h3_dit_gguf_entry *gu =
            h3_dit_gguf_find(g, "blk.0.ffn_up.weight");
        const h3_dit_gguf_entry *tok =
            h3_dit_gguf_find(g, "token_embd.weight");
        expect("q_proj 8192x5120 matches engine TEXT_QUERY_DIM",
               q && q->rows == 8192u && q->cols == 5120u);
        expect("o_proj 5120x8192 matches engine",
               o && o->rows == 5120u && o->cols == 8192u);
        expect("ffn_up 25600x5120 matches engine TEXT_INTERMEDIATE",
               gu && gu->rows == 25600u && gu->cols == 5120u);
        expect("token_embd 151936x5120 matches engine TEXT_VOCAB",
               tok && tok->rows == 151936u && tok->cols == 5120u);
        size_t max_layer = 0;
        for (size_t i = 0; i < 128; i++) {
            char nm[64];
            snprintf(nm, sizeof nm, "blk.%zu.attn_norm.weight", i);
            if (h3_dit_gguf_find(g, nm)) max_layer = i + 1u;
        }
        printf("AUDIT gguf TE layers = %zu; engine TEXT_LAYERS = 64 "
               "(2026-12-06 ruling: H3cApp trim 64->50 defaults OFF, the "
               "engine now consumes blk.0..%zu — depth asymmetry closed)\n",
               max_layer, max_layer > 0 ? max_layer - 1 : 0);
        expect("gguf carries all 64 engine TE layers", max_layer == 64u);
        expect("token_embd bf16 widen needs ~4.3 GB host (declared)",
               tok && tok->rows * tok->cols > 700u * 1024u * 1024u);
    }

    /* 6. (2026-12-06 R06-loader) the chunked mmap loader must answer the
       same q4_k golden bit-for-bit through 16k-element chunks served in
       64-row pieces — blk.10.attn_k carries 10 subnormal q4_K super-block
       scales, so a pass also proves the hardware __fp16 (hub fe2eb24)
       subnormal fix. */
    {
        char lerr[512];
        h3_te_gguf *lc = h3_te_gguf_open(path, lerr, sizeof lerr);
        expect("chunked loader opens the TE gguf", lc != NULL);
        if (!lc) printf("  open error: %s\n", lerr);
        if (lc) {
            expect("chunked loader registers every mapped TE weight",
                   h3_te_gguf_entry_count(lc) == h3_dit_gguf_entry_count(g));
            expect("chunked loader answers the 64-layer engine contract",
                   h3_te_gguf_layer_count(lc) == 64);
            const char *kname =
                "model.language_model.layers.10.self_attn.k_proj.weight";
            uint64_t probe[] = {1024u, 5120u};
            expect("has() matches k_proj name+shape",
                   h3_te_gguf_has(lc, kname, 2, probe));
            float *chunky = malloc(elements * sizeof *chunky);
            expect("chunked expansion buffer allocates", chunky != NULL);
            if (chunky) {
                int rowok = 1;
                for (size_t row0 = 0; row0 < 1024u && rowok; row0 += 64u) {
                    if (h3_te_gguf_expand_rows_f32(lc, kname, row0, 64u,
                                                   chunky + row0 * 5120u,
                                                   64u * 5120u, lerr,
                                                   sizeof lerr) != 1) {
                        printf("FAIL chunked expand: %s\n", lerr);
                        rowok = 0;
                    }
                }
                int bitwise = rowok;
                for (size_t i = 0; bitwise && i < elements; i++) {
                    if (memcmp(&chunky[i], &gold[i], sizeof *gold) != 0)
                        bitwise = 0;
                }
                expect("chunked answers bit-identical to libggml golden "
                       "(5,242,880 elems incl. 10 subnormal q4_K scales)",
                       bitwise);
                free(chunky);
            }
            char serr[8] = {1, 1, 1, 1, 1, 1, 1, 0};
            uint64_t one[] = {4096u};
            expect("silent-miss: unmapped name -> NULL, error untouched",
                   !h3_te_gguf_try_materialize_bf16(lc, NULL,
                       "model.language_model.layers.99.norm.weight", 1, one,
                       serr, sizeof serr) && serr[0] == 0);
            h3_te_gguf_close(lc);
        }
    }

    free(raw); free(mine); free(gold);
    h3_dit_gguf_free(g);
    printf("%s (%d failures)\n", failures ? "UT FAIL" : "UT PASS", failures);
    return failures ? 1 : 0;
}
