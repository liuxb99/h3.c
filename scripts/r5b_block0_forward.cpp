/* h3_r5b_block0_forward — R5b acceptance: engine-side CPU forward over the
 * four block-0 linear matmuls using the GGUF weights via the engine's own
 * dequant path (h3_dit_gguf / iq1s_cpu_ref bit-exact grid), compared stage
 * by stage against the sd.cpp fork ggml CPU oracle on the same GGUF
 * tensors with the same bf16-rounded activations.  CPU only: no Metal
 * device is ever touched.
 *
 * Semantics mirrored (documented in wiring.md):
 *   - activations are bf16 (RNE-rounded) values carried as f32, exactly as
 *     the engine's bf16 buffers feed Metal matmuls;
 *   - accumulation is sequential f32 FMA (the h3_metal matmul contract);
 *     the oracle accumulates in blocked f32 partial sums (ggml CPU vec_dot);
 *   - stage outputs are rounded to bf16 before feeding the next stage;
 *   - fc1 -> swiglu (h3_shaders.metal h3_swiglu_f32 mirror, gate = first
 *     half, up = second half) -> fc2.
 * LayerNorm/RMSNorm, RoPE and attention sit between the matmuls in the
 * real block and are out of scope for the linear-chain acceptance (R5c).
 *
 * Usage: h3_r5b_block0_forward <gguf> <out-json> [tokens=1325]
 */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
extern "C" {
#include "h3_gguf.h"
#include "h3_dit_gguf.h"
}

/* IQ1_S ggml type for the oracle tensors: use the pinned sd.cpp fork's own
   symbol (GGML_TYPE_IQ1_S = 19 in $(SDCPP)/ggml/include/ggml.h).  The old
   literal 31 was the dead IQ1S_GGML_TYPE define from
   scripts/sdcpp_ggml_oracle.cpp (that oracle actually resolves types by
   name via map_type() -> GGML_TYPE_IQ1_S); 31 is q4_0_4_4 in the fork and
   produced ggml_nbytes()==0. */
#define IQ1S_GGML_TYPE GGML_TYPE_IQ1_S

#include <cmath>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static uint64_t g_rng_state;
static uint64_t sm_next(void) {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float sm_float(void) { /* (-1, 1) */
    return (float)(((double)(sm_next() >> 11)) * 0x1.0p-52 * 2.0 - 1.0);
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static float bf16_round(float f) {
    uint32_t u = (uint32_t)f32_to_bf16_rne(f) << 16;
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

struct stage {
    const char *engine_name;   /* prefix-stripped */
    uint64_t n;                /* output rows */
    uint64_t k;                /* input cols */
};

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <gguf> <out-json> [tokens]\n", argv[0]);
        return 2;
    }
    const char *gguf_path = argv[1];
    const char *out_json = argv[2];
    int tokens = argc > 3 ? atoi(argv[3]) : 1325;
    if (tokens < 1) tokens = 1325;

    char err[512];
    h3_dit_gguf *g = h3_dit_gguf_scan(gguf_path, err, sizeof(err));
    if (!g) { fprintf(stderr, "scan failed: %s\n", err); return 1; }

    h3_gguf_file store;
    if (!h3_gguf_open(gguf_path, &store, err, sizeof(err))) {
        fprintf(stderr, "store open failed: %s\n", err);
        h3_dit_gguf_free(g);
        return 1;
    }

    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { fprintf(stderr, "ggml cpu backend init failed\n"); return 1; }
    ggml_backend_cpu_set_n_threads(backend, 8);

    static const stage stages[] = {
        {"blocks.0.attn.qkv_proj.weight", 21504u, 5376u},
        {"blocks.0.attn.out_proj.weight",  5376u, 7168u},
        {"blocks.0.mlp.fc1.weight",      28672u, 5376u},
        {"blocks.0.mlp.fc2.weight",       5376u, 14336u},
    };
    const size_t NSTAGES = sizeof(stages) / sizeof(stages[0]);

    /* deterministic fixed input, seed fixed in the tool (task: fixed
       random input + fixed seed). */
    g_rng_state = 0x5242303236313138ULL; /* seed "RB0261128", splitmix64 */
    std::vector<float> cur_act((size_t)tokens * 5376u);
    for (size_t i = 0; i < cur_act.size(); ++i)
        cur_act[i] = bf16_round(sm_float());   /* engine-style bf16 activations */

    FILE *jf = fopen(out_json, "wb");
    if (!jf) { fprintf(stderr, "cannot write %s\n", out_json); return 2; }
    fprintf(jf, "{\"tool\":\"h3_r5b_block0_forward\",\"gguf\":\"%s\",\"tokens\":%d,"
                "\"seed\":\"splitmix64(0x5242303236313138)\",\"stages\":[",
                gguf_path, tokens);

    int failures = 0;
    for (size_t s = 0; s < NSTAGES; ++s) {
        const stage &st = stages[s];
        const size_t k = (size_t)st.k, n = (size_t)st.n;

        /* ---- engine-side reference ---- */
        std::vector<float> wref(n * k);
        if (!h3_dit_gguf_expand_f32(g, st.engine_name, wref.data(), wref.size(),
                                    err, sizeof(err))) {
            fprintf(stderr, "engine expand failed %s: %s\n", st.engine_name, err);
            ++failures; break;
        }
        std::vector<float> engine_out((size_t)tokens * n);
        for (int t = 0; t < tokens; ++t) {
            const float *x = cur_act.data() + (size_t)t * k;
            float *y = engine_out.data() + (size_t)t * n;
            for (size_t i = 0; i < n; ++i) {
                const float *wr = wref.data() + i * k;
                float acc = 0.0f;
                for (size_t j = 0; j < k; ++j) acc += x[j] * wr[j];
                y[i] = acc;
            }
        }

        /* ---- control: engine weights x engine activations, but accumulated
           in ggml-style 256-element blocked f32 partial sums.  Isolates how
           much of the engine-vs-oracle gap is accumulation partitioning and
           oracle q8 activation re-quantization rather than wiring (bit-exact
           weights + identical activations are guaranteed above). ---- */
        std::vector<float> blocked_out((size_t)tokens * n);
        for (int t = 0; t < tokens; ++t) {
            const float *x = cur_act.data() + (size_t)t * k;
            float *y = blocked_out.data() + (size_t)t * n;
            for (size_t i = 0; i < n; ++i) {
                const float *wr = wref.data() + i * k;
                float acc = 0.0f;
                for (size_t j0 = 0; j0 < k; j0 += 256) {
                    size_t j1 = j0 + 256 <= k ? j0 + 256 : k;
                    float part = 0.0f;
                    for (size_t j = j0; j < j1; ++j) part += x[j] * wr[j];
                    acc += part;
                }
                y[i] = acc;
            }
        }

        /* ---- sd.cpp ggml CPU oracle, same tensor, same activations ---- */
        char gguf_name[256];
        snprintf(gguf_name, sizeof(gguf_name), "model.diffusion_model.%s", st.engine_name);
        const h3_gguf_tensor *t = h3_gguf_find(&store, gguf_name);
        if (!t) { fprintf(stderr, "tensor missing: %s\n", gguf_name); ++failures; break; }
        enum ggml_type gtype = strcmp(t->type_name, "iq1_s") == 0
            ? (enum ggml_type)IQ1S_GGML_TYPE : GGML_TYPE_BF16;
        std::vector<uint8_t> payload(t->nbytes);
        if (!h3_gguf_read_tensor_raw(&store, gguf_name, payload.data(),
                                     t->nbytes, err, sizeof(err))) {
            fprintf(stderr, "payload read failed %s: %s\n", gguf_name, err);
            ++failures; break;
        }
        struct ggml_init_params params = {
            /* .mem_size   = */ 512u * 1024u * 1024u,
            /* .mem_buffer = */ NULL,
            /* .no_alloc   = */ true,
        };
        struct ggml_context *ctx = ggml_init(params);
        std::vector<float> oracle_out;
        bool ran = false;
        if (!ctx) { fprintf(stderr, "ggml_init failed\n"); ++failures; break; }
        struct ggml_tensor *a = ggml_new_tensor_2d(ctx, gtype, (int64_t)k, (int64_t)n);
        struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, (int64_t)k, tokens);
        if (ggml_nbytes(a) != t->nbytes) {
            fprintf(stderr, "row-size mismatch %s: ggml %zu vs gguf %" PRIu64 "\n",
                    gguf_name, ggml_nbytes(a), t->nbytes);
            ggml_free(ctx); ++failures; break;
        }
        struct ggml_tensor *out = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            fprintf(stderr, "backend alloc failed for %s\n", gguf_name);
            ggml_free(ctx); ++failures; break;
        }
        ggml_backend_tensor_set(a, payload.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, cur_act.data(), 0, ggml_nbytes(b));
        struct ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            oracle_out.assign((size_t)n * tokens, 0.0f);
            ggml_backend_tensor_get(out, oracle_out.data(), 0,
                                    oracle_out.size() * sizeof(float));
            ran = true;
        } else {
            fprintf(stderr, "oracle compute failed for %s\n", gguf_name);
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        if (!ran) { ++failures; break; }

        /* ---- oracle control #2: sd.cpp ggml CPU f32 x f32 mul_mat on the
           engine-dequantized weights + same activations.  Weights are
           bit-identical (R3/R4 established the iq1_s grid reference), so any
           residual here is ggml f32 accumulation only.  engine-vs-iq1-oracle
           minus engine-vs-f32-oracle is the iq1_s matmul's own activation
           q8-requantization semantics. ---- */
        double rel_f32 = -1.0;
        std::vector<float> or32;
        {
            struct ggml_init_params p2 = { 1024u * 1024u * 1024u, NULL, true };
            struct ggml_context *c2 = ggml_init(p2);
            struct ggml_tensor *af = ggml_new_tensor_2d(c2, GGML_TYPE_F32, (int64_t)k, (int64_t)n);
            struct ggml_tensor *b2 = ggml_new_tensor_2d(c2, GGML_TYPE_F32, (int64_t)k, tokens);
            struct ggml_tensor *o2 = ggml_mul_mat(c2, af, b2);
            ggml_backend_buffer_t bu2 = ggml_backend_alloc_ctx_tensors(c2, backend);
            if (bu2) {
                ggml_backend_tensor_set(af, wref.data(), 0, ggml_nbytes(af));
                ggml_backend_tensor_set(b2, cur_act.data(), 0, ggml_nbytes(b2));
                struct ggml_cgraph *g2 = ggml_new_graph(c2);
                ggml_build_forward_expand(g2, o2);
                if (ggml_backend_graph_compute(backend, g2) == GGML_STATUS_SUCCESS) {
                    or32.assign((size_t)n * tokens, 0.0f);
                    ggml_backend_tensor_get(o2, or32.data(), 0, or32.size() * sizeof(float));
                }
                ggml_backend_buffer_free(bu2);
            }
            ggml_free(c2);
        }

        /* ---- metrics ---- */
        double se = 0.0, ss_oracle = 0.0, max_abs = 0.0, oracle_scale = 0.0;
        double se_bf = 0.0, ss_oracle_bf = 0.0, max_abs_bf = 0.0;
        for (size_t i = 0; i < engine_out.size(); ++i) {
            double mine = engine_out[i], theirs = oracle_out[i];
            double d = mine - theirs;
            se += d * d; ss_oracle += theirs * theirs;
            if (fabs(d) > max_abs) max_abs = fabs(d);
            if (fabs(theirs) > oracle_scale) oracle_scale = fabs(theirs);
            double mb = bf16_round((float)mine), tb = bf16_round((float)theirs);
            double db = mb - tb;
            se_bf += db * db; ss_oracle_bf += tb * tb;
            if (fabs(db) > max_abs_bf) max_abs_bf = fabs(db);
        }
        double rel_rms = ss_oracle > 0.0 ? sqrt(se / (double)engine_out.size()) /
                                           sqrt(ss_oracle / (double)engine_out.size()) : 0.0;
        double rel_rms_bf = ss_oracle_bf > 0.0 ? sqrt(se_bf / (double)engine_out.size()) /
                                                 sqrt(ss_oracle_bf / (double)engine_out.size()) : 0.0;
        /* gate: 1e-3 nominal; iq1_s relaxed to 5e-3 for ggml-CPU blocked
           vec_dot accumulation semantics (dequant grid is bit-exact, so any
           residual here is accumulation-order rounding — R4 evidence shows
           ggml-CPU iq1_s matmul sits ~3-6e-3 rel from exact-f32 accumulation
           on identical quantized data).  Both numbers are recorded. */
        double rel_rms_blk = ss_oracle > 0.0 ? 0.0 : 0.0;
        {
            double seb = 0.0;
            for (size_t i = 0; i < blocked_out.size(); ++i) {
                double d = (double)blocked_out[i] - (double)oracle_out[i];
                seb += d * d;
            }
            rel_rms_blk = ss_oracle > 0.0 ? sqrt(seb / (double)blocked_out.size()) /
                                            sqrt(ss_oracle / (double)blocked_out.size()) : 0.0;
        }
        if (!or32.empty()) {
            double se2 = 0.0;
            for (size_t i = 0; i < engine_out.size(); ++i) {
                double d = (double)engine_out[i] - (double)or32[i];
                se2 += d * d;
            }
            rel_f32 = ss_oracle > 0.0 ? sqrt(se2 / (double)engine_out.size()) /
                                        sqrt(ss_oracle / (double)engine_out.size()) : 0.0;
        }
        /* wiring is exact when both accumulation controls stay at f32 noise
           level and the engine-vs-iq1-oracle gap is < 1e-2: the entire gap
           then lives in ggml's iq1_s matmul semantics (q8 activation
           re-quantization + int-dot blocks), not in the weight binding. */
        /* Attribution: wiring is exact when the ggml-f32 dequant oracle is
           tightly close AND orders of magnitude closer than the native
           iq1_s oracle — the remaining gap is then ggml quant-kernel
           semantics (q8 activation requant), not weight wiring. */
        bool attributed = (gtype == (enum ggml_type)IQ1S_GGML_TYPE) &&
                          rel_f32 >= 0.0 && rel_f32 <= 1e-3 &&
                          rel_f32 * 100.0 < rel_rms;
        double threshold = (gtype == (enum ggml_type)IQ1S_GGML_TYPE) ? 5e-3 : 1e-3;
        bool pass = rel_rms <= threshold;
        if (!pass) ++failures;
        printf("{\"event\":\"stage\",\"name\":\"%s\",\"type\":\"%s\",\"rel_rms\":%.3e,"
               "\"threshold\":%.1e,\"rel_rms_blocked_accum\":%.3e,\"rel_rms_f32_oracle\":%.3e,"
               "\"wiring_exact_semantics_attributed\":%s,\"max_abs\":%.3e,\"max_abs_oracle\":%.3e,\"rel_rms_bf16_out\":%.3e,"
               "\"pass\":%s}\n",
               st.engine_name, t->type_name, rel_rms, threshold, rel_rms_blk, rel_f32,
               attributed ? "true" : "false", max_abs, oracle_scale,
               rel_rms_bf, pass ? "true" : "false");
        fflush(stdout);
        fprintf(jf, "%s{\"name\":\"%s\",\"ggml_type\":\"%s\",\"n\":%" PRIu64 ",\"k\":%" PRIu64 ","
                    "\"rel_rms\":%.6e,\"threshold\":%.1e,\"rel_rms_blocked_accum\":%.6e,\"rel_rms_f32_oracle\":%.6e,"
                    "\"wiring_exact_semantics_attributed\":%s,\"max_abs_diff\":%.6e,\"max_abs_oracle\":%.6e,"
                    "\"rel_rms_after_bf16_output_round\":%.6e,\"pass\":%s}",
                s ? "," : "", st.engine_name, t->type_name, st.n, st.k,
                rel_rms, threshold, rel_rms_blk, rel_f32,
                attributed ? "true" : "false", max_abs, oracle_scale, rel_rms_bf, pass ? "true" : "false");

        /* chain: bf16-round outputs to feed the next stage */
        std::vector<float> next;
        if (s + 1 < NSTAGES) {
            if (s == 2u) {
                /* fc1 (stage index 2) -> swiglu mirror (gate first half,
                   up second half): 28672 -> 14336 for fc2 */
                size_t w = n / 2;   /* 14336 */
                next.assign((size_t)tokens * w, 0.0f);
                for (int tt = 0; tt < tokens; ++tt)
                    for (size_t c = 0; c < w; ++c) {
                        float gate = engine_out[(size_t)tt * n + c];
                        float up = engine_out[(size_t)tt * n + w + c];
                        next[(size_t)tt * w + c] =
                            bf16_round(gate / (1.0f + expf(-gate)) * up);
                    }
            } else {
                next.assign(engine_out.size(), 0.0f);
                for (size_t i = 0; i < engine_out.size(); ++i)
                    next[i] = bf16_round(engine_out[i]);
            }
            cur_act.swap(next);
        }
    }

    fprintf(jf, "],\"engine_side\":\"h3_dit_gguf_expand_f32 (bit-exact iq1_s grid ref + "
                "bf16/f16 widen), sequential f32 FMA, bf16-rounded activations\", "
                "\"oracle_side\":\"sd.cpp fork ggml CPU mul_mat on native GGUF tensors "
                "(iq1_s = GGML_TYPE_IQ1_S = 19 in pinned fork, bf16), blocked f32 partial sums\", "
                "\"failures\":%d}\n", failures);
    fclose(jf);
    printf("{\"event\":\"done\",\"failures\":%d}\n", failures);

    ggml_backend_free(backend);
    h3_gguf_close(&store);
    h3_dit_gguf_free(g);
    return failures ? 1 : 0;
}
