/* h3_r5b_metal_probe — R5b Metal-phase check: IQ1_S block-0 weights bound
 * through the engine binding (h3_dit_gguf_bind_iq1s_metal) are dispatched
 * via h3_dit_mm_gguf and compared against the sd.cpp ggml CPU oracle on
 * the same tensors and the same activations.  GPU phase: run only when
 * memory_pressure -Q shows >= 60% free (task memory law).
 *
 * Usage: h3_r5b_metal_probe <gguf> <out-json> [tokens=256]
 */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

extern "C" {
#include "h3_gguf.h"
#include "h3_dit_gguf.h"
}

/* pinned sd.cpp fork ggml symbol (GGML_TYPE_IQ1_S = 19); the old literal 31
   was the dead define from scripts/sdcpp_ggml_oracle.cpp (fork type 31 =
   q4_0_4_4, ggml_nbytes()==0). */
#define IQ1S_GGML_TYPE GGML_TYPE_IQ1_S

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t g_rng_state;
static uint64_t sm_next(void) {
    uint64_t z = (g_rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float sm_float(void) {
    return (float)(((double)(sm_next() >> 11)) * 0x1.0p-52 * 2.0 - 1.0);
}

#include <sys/resource.h>
#include <time.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <gguf> <out-json> [tokens]\n", argv[0]);
        return 2;
    }
    const char *gguf_path = argv[1];
    const char *out_json = argv[2];
    int tokens = argc > 3 ? atoi(argv[3]) : 256;
    if (tokens < 1) tokens = 256;

    char err[512];
    h3_dit_gguf *g = h3_dit_gguf_scan(gguf_path, err, sizeof(err));
    if (!g) { fprintf(stderr, "scan failed: %s\n", err); return 1; }
    h3_gguf_metal_ctx *metal = h3_gguf_metal_ctx_create(
        "h3_shaders_iq1s.metal", err, sizeof(err));
    if (!metal) { fprintf(stderr, "metal ctx failed: %s\n", err); return 1; }
    struct timespec ts0, ts1;
    clock_gettime(CLOCK_MONOTONIC, &ts0);
    if (!h3_dit_gguf_bind_iq1s_metal(g, metal, err, sizeof(err))) {
        fprintf(stderr, "engine gguf iq1_s metal bind failed: %s\n", err);
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts1);
    double bind_ms = (double)(ts1.tv_sec - ts0.tv_sec) * 1e3
                   + (double)(ts1.tv_nsec - ts0.tv_nsec) * 1e-6;
    struct rusage ru_bind;
    getrusage(RUSAGE_SELF, &ru_bind);
    size_t rss_after_bind = (size_t)ru_bind.ru_maxrss; /* macOS: bytes */
    printf("{\"event\":\"bind\",\"weights_bound\":%zu,\"bytes\":%.1f,"
           "\"bind_ms\":%.0f,\"peak_rss_bytes_after_bind\":%zu}\n",
           h3_gguf_metal_weight_count(metal), h3_gguf_metal_weight_bytes(metal),
           bind_ms, rss_after_bind);

    h3_gguf_file store;
    if (!h3_gguf_open(gguf_path, &store, err, sizeof(err))) {
        fprintf(stderr, "store open failed: %s\n", err); return 1;
    }
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { fprintf(stderr, "ggml cpu backend failed\n"); return 1; }
    ggml_backend_cpu_set_n_threads(backend, 8);

    static const struct { const char *name; } stages[] = {
        {"blocks.0.attn.qkv_proj.weight"},
        {"blocks.0.attn.out_proj.weight"},
        {"blocks.0.mlp.fc1.weight"},
        {"blocks.0.mlp.fc2.weight"},
    };
    const size_t NSTAGES = 4;
    g_rng_state = 0x4D50303236313138ULL; /* seed "MP0261128", splitmix64 */

    FILE *jf = fopen(out_json, "wb");
    if (!jf) { fprintf(stderr, "cannot write %s\n", out_json); return 2; }
    fprintf(jf, "{\"tool\":\"h3_r5b_metal_probe\",\"gguf\":\"%s\",\"tokens\":%d,"
                "\"stages\":[", gguf_path, tokens);

    int failures = 0;
    for (size_t s = 0; s < NSTAGES; ++s) {
        const char *engine_name = stages[s].name;
        char gguf_name[256];
        snprintf(gguf_name, sizeof(gguf_name), "model.diffusion_model.%s", engine_name);
        const h3_gguf_tensor *t = h3_gguf_find(&store, gguf_name);
        const h3_gguf_metal_weight *w = h3_dit_gguf_metal_weight(g, engine_name);
        if (!t || !w) { fprintf(stderr, "missing %s\n", gguf_name); ++failures; break; }
        const int64_t k = t->dims[0], n = t->dims[1];

        std::vector<float> act((size_t)tokens * k);
        for (size_t i = 0; i < act.size(); ++i) act[i] = sm_float();

        /* Metal dispatch through the engine GGUF binding */
        std::vector<float> metal_out((size_t)tokens * n);
        if (!h3_dit_mm_gguf(metal, w, act.data(), tokens, metal_out.data(),
                            err, sizeof(err))) {
            fprintf(stderr, "metal dispatch failed %s: %s\n", gguf_name, err);
            ++failures; break;
        }

        /* ggml CPU oracle on the same native tensor + same act */
        struct ggml_init_params params = { 512u*1024u*1024u, NULL, true };
        struct ggml_context *ctx = ggml_init(params);
        std::vector<uint8_t> payload(t->nbytes);
        if (!h3_gguf_read_tensor_raw(&store, gguf_name, payload.data(),
                                     t->nbytes, err, sizeof(err))) {
            fprintf(stderr, "payload read failed: %s\n", err); ++failures; break;
        }
        struct ggml_tensor *a = ggml_new_tensor_2d(ctx, (enum ggml_type)IQ1S_GGML_TYPE, k, n);
        struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
        struct ggml_tensor *out = ggml_mul_mat(ctx, a, b);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        bool ran = false;
        std::vector<float> oracle_out;
        if (buf) {
            ggml_backend_tensor_set(a, payload.data(), 0, ggml_nbytes(a));
            ggml_backend_tensor_set(b, act.data(), 0, ggml_nbytes(b));
            struct ggml_cgraph *gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, out);
            if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
                oracle_out.assign((size_t)n * tokens, 0.0f);
                ggml_backend_tensor_get(out, oracle_out.data(), 0,
                                        oracle_out.size() * sizeof(float));
                ran = true;   /* out is n-major per token == token-major rows of n */
            }
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
        if (!ran) { fprintf(stderr, "oracle failed %s\n", gguf_name); ++failures; break; }

        double se = 0.0, ss = 0.0, mx = 0.0;
        for (size_t i = 0; i < metal_out.size(); ++i) {
            double d = (double)metal_out[i] - (double)oracle_out[i];
            se += d * d; ss += (double)oracle_out[i] * oracle_out[i];
            if (fabs(d) > mx) mx = fabs(d);
        }
        double rel = ss > 0 ? sqrt(se / metal_out.size()) / sqrt(ss / metal_out.size()) : 0.0;
        bool pass = rel <= 5e-3;   /* engine kernel vs ggml-CPU oracle: blocked
                                      accumulation on both sides differs from
                                      each other and from exact f32 by ~3-6e-3
                                      rel (R4 3-way evidence); 1e-6 only holds
                                      against the R4 CPU reference. */
        if (!pass) ++failures;
        printf("{\"event\":\"metal_stage\",\"name\":\"%s\",\"rel_rms\":%.3e,"
               "\"max_abs\":%.3e,\"pass\":%s}\n", engine_name, rel, mx,
               pass ? "true" : "false");
        fflush(stdout);
        fprintf(jf, "%s{\"name\":\"%s\",\"rel_rms\":%.6e,\"max_abs\":%.6e,\"pass\":%s}",
                s ? "," : "", engine_name, rel, mx, pass ? "true" : "false");
    }
    struct rusage ru_end;
    getrusage(RUSAGE_SELF, &ru_end);
    fprintf(jf, "],\"failures\":%d,\"bind_ms\":%.0f,"
                "\"peak_rss_bytes_after_bind\":%zu,\"peak_rss_bytes_final\":%zu}\n",
            failures, bind_ms, rss_after_bind, (size_t)ru_end.ru_maxrss);
    fclose(jf);
    printf("{\"event\":\"done\",\"failures\":%d}\n", failures);

    ggml_backend_free(backend);
    h3_gguf_close(&store);
    h3_dit_gguf_free(g);        /* frees mmap before ctx destroy per R4 teardown note */
    h3_gguf_metal_ctx_destroy(metal);
    return failures ? 1 : 0;
}
