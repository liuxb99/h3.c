/* sdcpp_ggml_oracle.cpp — runs each selected GGUF tensor through the fork
 * ggml (sd.cpp stable-diffusion.cpp @ e239e4b) mul_mat path, on Metal or
 * CPU backend, and dumps the fp32 outputs + timing as oracle evidence for
 * the h3.c R4 3-way cross-check (tests/test_gguf_metal.c).
 *
 * Contract (mirrors h3_gguf_metal_tests exactly):
 *   weight tensor a = ggml_new_tensor_2d(type, ne0=k, ne1=n) — GGUF order,
 *       payload uploaded verbatim (dequant handled inside ggml)
 *   activations b = ggml_new_tensor_2d(F32, ne0=k, ne1=tokens) — splitmix64
 *       floats in [-1,1), per-tensor seed = fnv1a64(name) ^ (tokens * GOLDEN)
 *   output out = mul_mat(a, b) -> ne {n, tokens}, read back token-major
 *
 * Build: see Makefile target h3_gguf_oracle (links ggml + ggml-metal +
 * ggml-blas + ggml-cpu from /Users/cyliu99/tools/stable-diffusion.cpp/build).
 *
 * Usage:
 *   h3_gguf_oracle --mode metal|cpu --gguf FILE --select LIST --out-dir DIR
 *                  [--tokens N] [--bench-name NAME --warmup 3 --iters 20]
 * Emits out-dir/oracle_<mode>_<name>.bin + appends out-dir/oracle_meta.jsonl.
 */
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include "ggml-cpu.h"

/* h3 loader header is pure C; wrap for C++ linkage. */
extern "C" {
#include "h3_gguf.h"
}
/* GGML type id for GGUF type 31 (IQ1_S) — same mapping as the R3 CPU
 * reference (scripts/iq1s_cpu_ref.c); kept here so the oracle's golden
 * tensor type matches the GGUF id exactly. */
#define IQ1S_GGML_TYPE 31

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

static uint64_t fnv1a64(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; ++s) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
    return h;
}
#define GOLDEN 0x9E3779B97F4A7C15ULL
static uint64_t g_rng_state;
static uint64_t sm_next(void) {
    uint64_t z = (g_rng_state += GOLDEN);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static float sm_float(void) { /* (-1, 1) */
    return (float)(((double)(sm_next() >> 11)) * 0x1.0p-52 * 2.0 - 1.0);
}

static enum ggml_type map_type(const char *name) {
    if (!strcmp(name, "f32"))    return GGML_TYPE_F32;
    if (!strcmp(name, "f16"))    return GGML_TYPE_F16;
    if (!strcmp(name, "bf16"))   return GGML_TYPE_BF16;
    if (!strcmp(name, "q8_0"))   return GGML_TYPE_Q8_0;
    if (!strcmp(name, "q4_0"))   return GGML_TYPE_Q4_0;
    if (!strcmp(name, "q4_1"))   return GGML_TYPE_Q4_1;
    if (!strcmp(name, "iq1_s"))  return GGML_TYPE_IQ1_S;
    if (!strcmp(name, "iq1_m"))  return GGML_TYPE_IQ1_M;
    return GGML_TYPE_COUNT;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

int main(int argc, char **argv) {
    const char *mode = NULL, *gguf_path = NULL, *select_path = NULL,
               *out_dir = NULL, *bench_name = NULL;
    int tokens = 512, warmup = 3, iters = 20;

    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--mode")       && i + 1 < argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--gguf")       && i + 1 < argc) gguf_path = argv[++i];
        else if (!strcmp(argv[i], "--select")     && i + 1 < argc) select_path = argv[++i];
        else if (!strcmp(argv[i], "--out-dir")    && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--tokens")     && i + 1 < argc) tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--bench-name") && i + 1 < argc) bench_name = argv[++i];
        else if (!strcmp(argv[i], "--warmup")     && i + 1 < argc) warmup = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--iters")      && i + 1 < argc) iters = atoi(argv[++i]);
    }
    if (!mode || !gguf_path || !select_path || !out_dir ||
        (strcmp(mode, "metal") && strcmp(mode, "cpu"))) {
        fprintf(stderr, "usage: %s --mode metal|cpu --gguf F --select L "
                        "--out-dir D [--tokens N] [--bench-name NAME "
                        "--warmup N --iters N]\n", argv[0]);
        return 2;
    }

    char err[512];
    h3_gguf_file store;
    if (!h3_gguf_open(gguf_path, &store, err, sizeof(err))) {
        fprintf(stderr, "gguf open: %s\n", err); return 1;
    }

    std::vector<std::string> names;
    {
        FILE *f = fopen(select_path, "r");
        if (!f) { fprintf(stderr, "cannot read select list\n"); return 2; }
        char line[512];
        while (fgets(line, sizeof(line), f)) {
            size_t l = strlen(line);
            while (l && (line[l-1] == '\n' || line[l-1] == '\r')) line[--l] = 0;
            if (l) names.push_back(line);
        }
        fclose(f);
    }

    ggml_backend_t backend = strcmp(mode, "metal") ?
        ggml_backend_cpu_init() : ggml_backend_metal_init();
    if (!backend) { fprintf(stderr, "backend init failed (%s)\n", mode); return 1; }
    if (strcmp(mode, "cpu") == 0) {
        int nthreads = 8;
        ggml_backend_cpu_set_n_threads(backend, nthreads);
    }

    char meta_path[1024];
    snprintf(meta_path, sizeof(meta_path), "%s/oracle_meta.jsonl", out_dir);
    FILE *meta = fopen(meta_path, "a");
    if (!meta) { fprintf(stderr, "cannot open %s\n", meta_path); return 2; }

    int failures = 0;
    for (size_t ti = 0; ti < names.size(); ++ti) {
        const std::string &name = names[ti];
        const h3_gguf_tensor *t = h3_gguf_find(&store, name.c_str());
        if (!t) { fprintf(stderr, "tensor missing: %s\n", name.c_str()); ++failures; continue; }
        if (t->ndim != 2) { fprintf(stderr, "not 2D: %s\n", name.c_str()); ++failures; continue; }

        const int64_t k = t->dims[0], n = t->dims[1];
        enum ggml_type gtype = map_type(t->type_name);
        if (gtype == GGML_TYPE_COUNT) {
            fprintf(stderr, "unsupported type mapping: %s (%s)\n",
                    name.c_str(), t->type_name);
            ++failures; continue;
        }

        std::vector<uint8_t> payload(t->nbytes);
        if (!h3_gguf_read_tensor_raw(&store, name.c_str(), payload.data(),
                                     t->nbytes, err, sizeof(err))) {
            fprintf(stderr, "payload read failed %s: %s\n", name.c_str(), err);
            ++failures; continue;
        }

        /* deterministic activations, identical contract to test_gguf_metal */
        g_rng_state = fnv1a64(name.c_str()) ^
                      ((uint64_t)tokens * GOLDEN);
        std::vector<float> act((size_t)tokens * k);
        for (size_t i = 0; i < act.size(); ++i) act[i] = sm_float();

        struct ggml_init_params params = {
            /* .mem_size   = */ 512u * 1024u * 1024u,
            /* .mem_buffer = */ NULL,
            /* .no_alloc   = */ true,   /* sched dyn-tallocr requires it;
                                            buffers come from the backend via
                                            ggml_backend_alloc_ctx_tensors */
        };
        struct ggml_context *ctx = ggml_init(params);
        if (!ctx) { fprintf(stderr, "ggml_init failed\n"); ++failures; continue; }

        struct ggml_tensor *a = ggml_new_tensor_2d(ctx, gtype, k, n);
        struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, tokens);
        if (ggml_nbytes(a) != t->nbytes) {
            fprintf(stderr, "row-size mismatch %s: ggml %zu vs gguf %" PRIu64 "\n",
                    name.c_str(), ggml_nbytes(a), t->nbytes);
            ggml_free(ctx);
            ++failures; continue;
        }
        struct ggml_tensor *out = ggml_mul_mat(ctx, a, b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            fprintf(stderr, "backend alloc failed for %s\n", name.c_str());
            ggml_free(ctx);
            ++failures; continue;
        }
        ggml_backend_tensor_set(a, payload.data(), 0, ggml_nbytes(a));
        ggml_backend_tensor_set(b, act.data(), 0, ggml_nbytes(b));

        struct ggml_cgraph *gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        bool ran = true;
        for (int w = 0; w < warmup; ++w)
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS)
                ran = false;

        std::vector<double> times;
        for (int it = 0; it < iters; ++it) {
            double t0 = now_ms();
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS)
                ran = false;
            times.push_back(now_ms() - t0);
        }

        const size_t out_elems = (size_t)n * tokens;
        std::vector<float> host_out(out_elems);
        if (ran)
            ggml_backend_tensor_get(out, host_out.data(), 0,
                                    out_elems * sizeof(float));
        else { ++failures; host_out.assign(out_elems, 0.0f/0.0f); }

        char out_path[1024];
        snprintf(out_path, sizeof(out_path), "%s/oracle_%s_%s.bin",
                 out_dir, mode, name.c_str());
        FILE *of = fopen(out_path, "wb");
        if (!of) { fprintf(stderr, "cannot write %s\n", out_path); ++failures; }
        else { fwrite(host_out.data(), sizeof(float), out_elems, of); fclose(of); }

        std::sort(times.begin(), times.end());
        double median = times.empty() ? -1.0 : times[times.size() / 2];
        fprintf(meta,
            "{\"name\":\"%s\",\"mode\":\"%s\",\"type\":\"%s\",\"n\":%lld,"
            "\"k\":%lld,\"tokens\":%d,\"iters\":%zu,\"median_ms\":%.4f,"
            "\"min_ms\":%.4f,\"max_ms\":%.4f,\"warmup\":%d,\"nbytes\":%" PRIu64 ","
            "\"out\":\"%s\"}\n",
            name.c_str(), mode, t->type_name, (long long)n, (long long)k,
            tokens, times.size(), median,
            times.empty() ? -1.0 : times.front(),
            times.empty() ? -1.0 : times.back(), warmup, t->nbytes, out_path);
        fflush(meta);

        printf("{\"event\":\"oracle\",\"mode\":\"%s\",\"tensor\":\"%s\","
               "\"median_ms\":%.4f,\"ok\":%s}\n",
               mode, name.c_str(), median, ran ? "true" : "false");
        if (!ran) ++failures;

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    fclose(meta);
    ggml_backend_free(backend);
    h3_gguf_close(&store);
    return failures ? 1 : 0;
}
