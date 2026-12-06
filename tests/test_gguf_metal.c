/* test_gguf_metal.c — R4 acceptance suite for the GGUF quant Metal backend.
 *
 * Cases (each writes one JSON file into --out-dir):
 *   registry   type -> kernel lookup table over ggml ids 0..45 + unknown
 *   scan       bind every tensor of the real model (532-shape sweep),
 *              per-type counts, geometry checks, residency accounting with
 *              task VM footprint before/after
 *   3way       real-weight IQ1_S (+ oracle-slot f16/f32) cross-check:
 *              1) this backend's fused Metal kernel
 *              2) sd.cpp fork ggml-metal mul_mat (scripts/sdcpp_ggml_oracle
 *                 --mode metal outputs read back)
 *              3) CPU reference: iq1s_dequant_blocks_ref (bit-exact R3
 *                 semantics, same grid table) + fp64-accumulated matmul
 *   negatives  unregistered types rejected by name (real bf16 tensor at the
 *              dispatcher; synthetic iq1_m(29) and type 9999 at bind);
 *              oracle-slot expansion confirmed non-resident (weight_bytes
 *              unchanged across an f16 dispatch)
 *   bench      median/min/max ms for the fused IQ1_S path, tokens=512
 *   smoke      every IQ1_S tensor dispatched once (tokens=1), NaN scan
 *
 * Build (from repo root, Makefile target h3_gguf_metal_tests):
 *   cc -O2 -I. tests/test_gguf_metal.c h3_gguf.c h3_gguf_metal.o \
 *      -framework Metal -framework Foundation -o h3_gguf_metal_tests
 *
 * Usage:
 *   h3_gguf_metal_tests --out-dir DIR [--gguf FILE] [--tokens N]
 *                       [--shaders FILE] [--select-only]
 *   --select-only: write DIR/select.txt (the 3-way/bench tensor set) and
 *   exit; run the oracle program over that list before the full pass.
 *
 * Deterministic activations: splitmix64 floats in [-1,1) seeded with
 * fnv1a64(tensor_name) ^ (tokens * GOLDEN) — identical contract in
 * scripts/sdcpp_ggml_oracle.cpp.
 */
#define _DARWIN_C_SOURCE
#include "../h3_gguf_metal.h"

/* reuse R3's bit-exact dequant reference *by construction*: include its .c
   (renaming its main) so the CPU leg shares the same grid table and nibble
   semantics with zero duplicated code. */
#define main iq1s_ref_unused_main
#include "../scripts/iq1s_cpu_ref.c"
#undef main

#include <inttypes.h>
#include <mach/mach.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#define DEFAULT_GGUF "/Volumes/SSD2T/models/MiniMax-H3-gguf/" \
                     "minimax_h3_fl2va_pruned-IQ1_S.gguf"
#define GOLDEN_ 0x9E3779B97F4A7C15ULL
#define REL_TOL 1e-3   /* bf16-accumulation tolerance, sd.cpp alignment gate */
/* ggml-CPU IQ1_S mul_mat accumulates the quantized gemm in bf16 tiles, so
   the sd.cpp-cpu oracle leg itself sits ~6e-3 off both the f32 golden ref
   and the sd.cpp-metal leg (measured: metal-vs-cpu legs 2.8e-3..6.3e-3 on
   the 2026-11-29 M5 Max run).  No accurate kernel can hold 1e-3 against
   it; compare mine-vs-cpuref and mine-vs-metal at REL_TOL, the noisy cpu
   oracle leg at a widened 1e-2. */
#define REL_TOL_CPU_ORACLE 1e-2

static uint64_t fnv1a64_(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (; *s; ++s) { h ^= (unsigned char)*s; h *= 1099511628211ULL; }
    return h;
}
static double now_ms_(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}
static uint64_t task_phys_footprint(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    kern_return_t kr = task_info(mach_task_self(), TASK_VM_INFO,
                                 (task_info_t)&info, &n);
    if (kr != KERN_SUCCESS) return 0;
    return (uint64_t)info.phys_footprint;
}

/* ---- comparisons ---- */
typedef struct { double max_abs, rel_global; size_t nan_a, nan_b; } cmp_t;
static cmp_t cmp_outputs(const float *a, const float *b, size_t count) {
    cmp_t c = {0.0, 0.0, 0, 0};
    double maxref = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (isnan(a[i])) c.nan_a++;
        if (isnan(b[i])) c.nan_b++;
        if (isnan(a[i]) || isnan(b[i])) continue;
        double d = fabs((double)a[i] - (double)b[i]);
        double r = fabs((double)b[i]);
        if (d > c.max_abs) c.max_abs = d;
        if (r > maxref) maxref = r;
    }
    c.rel_global = maxref > 1e-30 ? c.max_abs / maxref : c.max_abs;
    return c;
}

/* CPU reference matmul: fp64 accumulation over fp32 (dequantized) operands. */
static void cpu_ref_matmul(const float *w, const float *a, double *out,
                           int n, int k, int tokens) {
    for (int j = 0; j < tokens; ++j) {
        const float *arow = a + (size_t)j * k;
        double *orow = out + (size_t)j * n;
        for (int i = 0; i < n; ++i) {
            const float *wrow = w + (size_t)i * k;
            double acc = 0.0;
            for (int d = 0; d < k; ++d)
                acc += (double)wrow[d] * (double)arow[d];
            orow[i] = acc;
        }
    }
}

/* expand oracle-slot payloads to host fp32 (mirrors h3_gguf_metal.m) */
static int expand_payload(const h3_gguf_tensor *t, const uint8_t *payload,
                          float *out) {
    const size_t elems = (size_t)t->elements;
    switch (t->ggml_type) {
    case 0:
        for (size_t i = 0; i < elems; ++i)
            memcpy(&out[i], payload + 4 * i, 4);
        return 1;
    case 1:
        for (size_t i = 0; i < elems; ++i) {
            uint16_t h; memcpy(&h, payload + 2 * i, 2);
            out[i] = h3_f16_to_f32(h);
        }
        return 1;
    case 8:
        for (size_t blk = 0; blk < elems / 32; ++blk) {
            const uint8_t *b = payload + blk * 34;
            uint16_t hb; memcpy(&hb, b, 2);
            float d = h3_f16_to_f32(hb);
            for (int i = 0; i < 32; ++i)
                out[blk * 32 + i] = d * (float)(int8_t)b[2 + i];
        }
        return 1;
    default: return 0;
    }
}

/* deterministic activations, same contract as the oracle program */
static void gen_act(const char *name, int tokens, int k, float *act) {
    uint64_t s = fnv1a64_(name) ^ ((uint64_t)tokens * GOLDEN_);
    for (size_t i = 0, cnt = (size_t)tokens * k; i < cnt; ++i) {
        uint64_t z = (s += GOLDEN_);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        act[i] = (float)(((double)(z >> 11)) * 0x1.0p-52 * 2.0 - 1.0);
    }
}

/* ---- selection set (shared with oracle program via select.txt) ---- */
#define MAX_SEL 20
static int build_selection(const h3_gguf_file *store, const char **sel,
                           const char **bench, size_t *bench_count) {
    int sel_n = 0;
    int first_iq1s_seen = 0, max_seen = 0;
    const h3_gguf_tensor *maxp = NULL;
    uint64_t max_bytes = 0;
    for (size_t i = 0; i < store->tensor_count && sel_n < 8; ++i) {
        const h3_gguf_tensor *t = h3_gguf_tensor_at(store, (size_t)i);
        if (t->ggml_type != IQ1S_GGML_TYPE) continue;
        if (first_iq1s_seen < 8) sel[sel_n++] = t->name;
        first_iq1s_seen++;
    }
    for (size_t i = 0; i < store->tensor_count; ++i) {
        const h3_gguf_tensor *t = h3_gguf_tensor_at(store, (size_t)i);
        if (t->ggml_type != IQ1S_GGML_TYPE) continue;
        if (!max_seen || t->nbytes > max_bytes) {
            max_seen = 1; max_bytes = t->nbytes; maxp = t;
        }
    }
    if (maxp && max_seen) {   /* dedupe: only if outside the first-8 */
        int dup = 0;
        for (int s = 0; s < sel_n; ++s)
            if (!strcmp(sel[s], maxp->name)) { dup = 1; break; }
        if (!dup && sel_n < MAX_SEL) sel[sel_n++] = maxp->name;
    }
    /* oracle-slot coverage: first f16 and first f32 tensor in file order */
    int got1 = 0, got0 = 0;
    for (size_t i = 0; i < store->tensor_count && (!got1 || !got0); ++i) {
        const h3_gguf_tensor *t = h3_gguf_tensor_at(store, (size_t)i);
        if (t->ggml_type == 1 && !got1 && t->ndim >= 2 && t->dims[1] > 1 &&
            sel_n < MAX_SEL)
            { sel[sel_n++] = t->name; got1 = 1; }
        else if (t->ggml_type == 0 && !got0 && t->ndim >= 2 && t->dims[1] > 1 &&
                 sel_n < MAX_SEL)
            { sel[sel_n++] = t->name; got0 = 1; }
    }
    /* bench pair: first selected IQ1_S tensor + largest IQ1_S */
    bench[0] = sel[0];
    *bench_count = 1;
    if (maxp && strcmp(maxp->name, sel[0]) != 0 && sel_n > 8)
        bench[(*bench_count)++] = maxp->name;
    else if (maxp && strcmp(maxp->name, sel[0]) != 0)
        bench[(*bench_count)++] = maxp->name;
    return sel_n;
}

/* find bound weight by name among weights we bind eagerly: linear scan of
   bound list is not exposed; we key by re-deriving from store each time. */
static float *read_oracle(const char *path, size_t expect_floats,
                          size_t *out_count) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz != (long)(expect_floats * sizeof(float))) { fclose(f); return NULL; }
    float *buf = malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return NULL;
    }
    fclose(f);
    *out_count = (size_t)(sz / sizeof(float));
    return buf;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);  /* keep progress even on crash */
    const char *gguf_path = DEFAULT_GGUF, *out_dir = ".",
               *shaders = "h3_shaders_iq1s.metal";
    int tokens = 512, select_only = 0;
    for (int i = 1; i < argc; ++i) {
        if      (!strcmp(argv[i], "--gguf")  && i + 1 < argc) gguf_path = argv[++i];
        else if (!strcmp(argv[i], "--out-dir") && i + 1 < argc) out_dir = argv[++i];
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--shaders") && i + 1 < argc) shaders = argv[++i];
        else if (!strcmp(argv[i], "--select-only")) select_only = 1;
    }

    char err[512];
    mkdir(out_dir, 0777);   /* evidence dir: create-if-missing (EEXIST ok) */
    h3_gguf_file store;
    if (!h3_gguf_open(gguf_path, &store, err, sizeof(err))) {
        fprintf(stderr, "gguf open failed: %s\n", err);
        return 1;
    }

    const char *sel[MAX_SEL], *bench[2];
    size_t bench_n;
    int sel_n = build_selection(&store, sel, bench, &bench_n);

    if (select_only) {
        char path[768];
        snprintf(path, sizeof(path), "%s/select.txt", out_dir);
        FILE *f = fopen(path, "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", path); return 2; }
        for (int i = 0; i < sel_n; ++i) fprintf(f, "%s\n", sel[i]);
        fclose(f);
        printf("[select] %d tensors -> %s\n", sel_n, path);
        h3_gguf_close(&store);
        return 0;
    }

    h3_gguf_metal_ctx *ctx = h3_gguf_metal_ctx_create(shaders, err, sizeof(err));
    if (!ctx) {
        fprintf(stderr, "metal ctx failed: %s\n", err);
        h3_gguf_close(&store);
        return 1;
    }

    char jpath[768];
    int failures = 0;

    /* ================= case 1: registry ================= */
    {
        static const struct { uint32_t type; const char *expect; } table[] = {
            {0, H3_GGUF_KERNEL_ORACLE}, {1, H3_GGUF_KERNEL_ORACLE},
            {8, H3_GGUF_KERNEL_ORACLE}, {19, H3_GGUF_KERNEL_IQ1S},
        };
        int total = 0, mism = 0;
        snprintf(jpath, sizeof(jpath), "%s/registry.json", out_dir);
        FILE *f = fopen(jpath, "w");
        fprintf(f, "{\n  \"case\": \"registry\",\n  \"entries\": [\n");
        for (uint32_t t = 0; t <= 45; ++t) {
            const char *got = h3_gguf_kernel_lookup(t);
            const char *want = NULL;
            for (size_t i = 0; i < sizeof(table)/sizeof(table[0]); ++i)
                if (table[i].type == t) want = table[i].expect;
            total++;
            int ok = ((got == NULL) == (want == NULL)) &&
                     (!got || !strcmp(got, want));
            if (!ok) mism++;
            fprintf(f, "    {\"type\": %u, \"kernel\": %s%s%s, \"want\": "
                       "%s%s%s}%s\n", t,
                       got ? "\"" : "", got ? got : "null", got ? "\"" : "",
                       want ? "\"" : "", want ? want : "null", want ? "\"" : "",
                       t == 45 ? "" : ",");
        }
        fprintf(f, "  ],\n  \"unknown_type_999\": %s%s%s,\n"
                   "  \"checked\": %d,\n  \"mismatches\": %d,\n"
                   "  \"pass\": %s\n}\n",
                h3_gguf_kernel_lookup(999) ? "\"" : "",
                h3_gguf_kernel_lookup(999) ? h3_gguf_kernel_lookup(999) : "null",
                h3_gguf_kernel_lookup(999) ? "\"" : "",
                total, mism, (mism == 0) ? "true" : "false");
        fclose(f);
        printf("[registry] %s: %d checked, %d mismatches\n",
               mism ? "FAIL" : "PASS", total, mism);
        failures += (mism != 0);
    }

    /* ================= case 2: full scan ================= */
    uint64_t rss_before = task_phys_footprint();
    int bound_ok = 0, bound_fail = 0, iq1s_count = 0, type_30 = 0;
    uint64_t min_bytes = UINT64_MAX, max_bytes = 0, min_n = UINT64_MAX;
    uint64_t max_n = 0, min_k = UINT64_MAX, max_k = 0;
    double bytes_19 = 0.0, bytes_all = 0.0;
    int bad_geom = 0;
    const h3_gguf_tensor *first_bf16 = NULL;
    {
        for (size_t i = 0; i < store.tensor_count; ++i) {
            const h3_gguf_tensor *t = h3_gguf_tensor_at(&store, i);
            char berr[512];
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, t, berr, sizeof(berr));
            if (!w) {
                bound_fail++;
                if (t->ggml_type == 19) bad_geom++;
                continue;
            }
            bound_ok++;
            bytes_all += (double)t->nbytes;
            if (t->nbytes < min_bytes) min_bytes = t->nbytes;
            if (t->nbytes > max_bytes) max_bytes = t->nbytes;
            if (t->ggml_type == IQ1S_GGML_TYPE) {
                iq1s_count++;
                bytes_19 += (double)t->nbytes;
                uint64_t n = t->dims[1], k = t->dims[0];
                if (n < min_n) min_n = n;
                if (n > max_n) max_n = n;
                if (k < min_k) min_k = k;
                if (k > max_k) max_k = k;
                if ((k % 256) != 0) bad_geom++;
            }
            if (t->ggml_type == 30 && !first_bf16) { type_30++; first_bf16 = t; }
        }
        uint64_t rss_after = task_phys_footprint();
        snprintf(jpath, sizeof(jpath), "%s/scan.json", out_dir);
        FILE *f = fopen(jpath, "w");
        fprintf(f, "{\n  \"case\": \"scan\",\n"
                   "  \"tensors_in_file\": %zu,\n"
                   "  \"bound_ok\": %d,\n  \"bound_fail\": %d,\n"
                   "  \"iq1s_tensors\": %d,\n  \"bf16_tensors\": %d,\n"
                   "  \"weight_bytes_bound\": %.1f,\n      \"note\": \"sum of packed quant payloads across all bound tensors\",\n"
                   "  \"weight_bytes_iq1s\": %.1f,\n"
                   "  \"min_tensor_bytes\": %" PRIu64 ",\n"
                   "  \"max_tensor_bytes\": %" PRIu64 ",\n"
                   "  \"iq1s_min_n\": %" PRIu64 ", \"iq1s_max_n\": %" PRIu64 ",\n"
                   "  \"iq1s_min_k\": %" PRIu64 ", \"iq1s_max_k\": %" PRIu64 ",\n"
                   "  \"geometry_violations\": %d,\n"
                   "  \"phys_footprint_before\": %" PRIu64 ",\n"
                   "  \"phys_footprint_after\": %" PRIu64 ",\n"
                   "  \"phys_footprint_delta\": %" PRIu64 ",\n"
                   "  \"pass\": %s\n}\n",
                store.tensor_count, bound_ok, bound_fail, iq1s_count, type_30,
                bytes_all, bytes_19,
                min_bytes == UINT64_MAX ? 0 : min_bytes, max_bytes,
                min_n == UINT64_MAX ? 0 : min_n, max_n,
                min_k == UINT64_MAX ? 0 : min_k, max_k,
                bad_geom, rss_before, rss_after,
                rss_after > rss_before ? rss_after - rss_before : 0,
                (bound_ok == (int)store.tensor_count && bad_geom == 0)
                    ? "true" : "false");
        fclose(f);
        int pass = bound_ok == (int)store.tensor_count && bad_geom == 0;
        printf("[scan] %s: %d/%zu bound, %d iq1_s (%.1f MB), footprint delta %"
               PRIu64 " MB, geom violations %d\n",
               pass ? "PASS" : "FAIL", bound_ok, store.tensor_count,
               iq1s_count, bytes_19 / 1e6,
               (rss_after > rss_before ? rss_after - rss_before : 0) >> 20,
               bad_geom);
        failures += !pass;
    }

    /* ================= case 3: 3-way ================= */
    {
        snprintf(jpath, sizeof(jpath), "%s/3way.json", out_dir);
        FILE *f = fopen(jpath, "w");
        fprintf(f, "{\n  \"case\": \"3way\",\n  \"tokens\": %d,\n"
                   "  \"rel_tol\": %g,\n  \"tensors\": [\n", tokens, REL_TOL);
        int passed = 0, ran = 0, emitted = 0;
        for (int si = 0; si < sel_n; ++si) {
            const h3_gguf_tensor *t = h3_gguf_find(&store, sel[si]);
            if (!t) continue;
            const int k = (int)t->dims[0], n = (int)t->dims[1];
            const size_t out_count = (size_t)tokens * n;

            uint8_t *payload = malloc((size_t)t->nbytes);
            float *act = malloc((size_t)tokens * k * sizeof(float));
            float *mine = malloc(out_count * sizeof(float));
            double *ref = malloc(out_count * sizeof(double));
            float *ref_f32 = malloc(out_count * sizeof(float));
            if (!payload || !act || !mine || !ref || !ref_f32) {
                printf("[3way] OOM on %s\n", sel[si]); failures++; ran++;
                free(payload); free(act); free(mine); free(ref); free(ref_f32);
                continue;
            }
            char rerr[512];
            if (!h3_gguf_read_tensor_raw(&store, t->name, payload,
                                         (size_t)t->nbytes, rerr, sizeof(rerr))) {
                printf("[3way] payload read failed %s: %s\n", t->name, rerr);
                failures++; ran++;
                free(payload); free(act); free(mine); free(ref); free(ref_f32);
                continue;
            }
            gen_act(t->name, tokens, k, act);

            /* leg 3: CPU reference (iq1_s: R3 bit-exact dequant; oracle
               types: same expansion as dispatch, then fp64 matmul) */
            float *w_deq = NULL;
            char merr[512];
            int cpu_leg_ok = 1;
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, t, merr, sizeof(merr));
            if (!w) { printf("[3way] bind failed %s: %s\n", t->name, merr);
                      failures++; ran++;
                      free(payload); free(act); free(mine); free(ref); free(ref_f32);
                      continue; }
            w_deq = malloc((size_t)n * k * sizeof(float));
            if (t->ggml_type == IQ1S_GGML_TYPE)
                iq1s_dequant_blocks_ref(payload, t->nbytes / IQ1S_BLOCK_BYTES,
                                        w_deq);
            else if (!expand_payload(t, payload, w_deq)) cpu_leg_ok = 0;
            if (cpu_leg_ok) {
                cpu_ref_matmul(w_deq, act, ref, n, k, tokens);
                for (size_t i = 0; i < out_count; ++i)
                    ref_f32[i] = (float)ref[i];
            }

            /* leg 1: this backend */
            if (!h3_dit_mm_gguf(ctx, w, act, tokens, mine, merr, sizeof(merr))) {
                printf("[3way] dispatch failed %s: %s\n", t->name, merr);
                failures++; ran++;
                free(w_deq); free(payload); free(act); free(mine); free(ref); free(ref_f32);
                continue;
            }

            /* R21 purge leg: mark grow-cache scratch purgeable (pages may be
               discarded at once), re-dispatch the same inputs — outputs must
               be bit-identical (scratch rewritten before any read). */
            {
                float *mine2 = malloc(out_count * sizeof(float));
                int purge_leg_ok = mine2 != NULL;
                if (purge_leg_ok) {
                    h3_gguf_metal_scratch_purge(NULL);   /* NULL ctx no-op */
                    h3_gguf_metal_scratch_purge(ctx);
                    purge_leg_ok =
                        h3_dit_mm_gguf(ctx, w, act, tokens, mine2,
                                       merr, sizeof(merr)) &&
                        memcmp(mine, mine2, out_count * sizeof(float)) == 0;
                }
                if (!purge_leg_ok) {
                    printf("[3way] purge-redispatch mismatch %s\n", t->name);
                    failures++;
                }
                free(mine2);
            }

            /* leg 2: sd.cpp oracles (from oracle program files) */
            char opath[900];
            snprintf(opath, sizeof(opath), "%s/oracle_metal_%s.bin",
                     out_dir, t->name);
            size_t oc = 0;
            float *om = read_oracle(opath, out_count, &oc);
            snprintf(opath, sizeof(opath), "%s/oracle_cpu_%s.bin",
                     out_dir, t->name);
            float *oc_cpu = read_oracle(opath, out_count, &oc);

            int have_cpu = cpu_leg_ok;
            cmp_t c_mine_cpu = have_cpu ? cmp_outputs(mine, ref_f32, out_count)
                                        : (cmp_t){0,0,0,0};
            cmp_t c_mine_om = om ? cmp_outputs(mine, om, out_count)
                                 : (cmp_t){0,0,0,0};
            cmp_t c_mine_oc = oc_cpu ? cmp_outputs(mine, oc_cpu, out_count)
                                     : (cmp_t){0,0,0,0};
            cmp_t c_om_oc = (om && oc_cpu) ? cmp_outputs(om, oc_cpu, out_count)
                                           : (cmp_t){0,0,0,0};
            size_t nan_mine = 0;
            for (size_t i = 0; i < out_count; ++i)
                if (isnan(mine[i])) nan_mine++;

            int complete = have_cpu && om && oc_cpu;
            int pass = complete && nan_mine == 0 &&
                       c_mine_om.nan_b == 0 && c_mine_oc.nan_b == 0 &&
                       c_mine_cpu.rel_global <= REL_TOL &&
                       c_mine_om.rel_global <= REL_TOL &&
                       c_mine_oc.rel_global <= REL_TOL_CPU_ORACLE;
            ran++; passed += pass;
            fprintf(f, "%s    {\"tensor\": \"%s\", \"type\": %u, \"n\": %d, "
                       "\"k\": %d,\n      \"mine_vs_cpuref\": "
                       "{\"max_abs\": %.3e, \"rel\": %.3e},\n"
                       "      \"mine_vs_sdcpp_metal\": "
                       "{\"max_abs\": %.3e, \"rel\": %.3e},\n"
                       "      \"mine_vs_sdcpp_cpu\": "
                       "{\"max_abs\": %.3e, \"rel\": %.3e},\n"
                       "      \"sdcpp_metal_vs_cpu\": "
                       "{\"max_abs\": %.3e, \"rel\": %.3e},\n"
                       "      \"nan_mine\": %zu, \"oracle_metal_present\": %s, "
                       "\"oracle_cpu_present\": %s,\n      \"pass\": %s}\n",
                    emitted ? ",\n" : "",
                    t->name, t->ggml_type, n, k,
                    c_mine_cpu.max_abs, c_mine_cpu.rel_global,
                    c_mine_om.max_abs, c_mine_om.rel_global,
                    c_mine_oc.max_abs, c_mine_oc.rel_global,
                    c_om_oc.max_abs, c_om_oc.rel_global,
                    nan_mine, om ? "true" : "false",
                    oc_cpu ? "true" : "false",
                    pass ? "true" : "false");
            emitted++;
            fflush(f);
            printf("[3way] %s %s: mine-vs-cpu rel %.3e, vs-sdcpp-metal rel "
                   "%.3e, vs-sdcpp-cpu rel %.3e, nancount %zu\n",
                   pass ? "PASS" : "FAIL", t->name, c_mine_cpu.rel_global,
                   c_mine_om.rel_global, c_mine_oc.rel_global, nan_mine);
            free(om); free(oc_cpu);
            free(w_deq); free(payload); free(act); free(mine);
            free(ref); free(ref_f32);
        }
        fprintf(f, "  ],\n  \"ran\": %d,\n  \"pass_count\": %d,\n"
                   "  \"pass\": %s\n}\n", ran, passed,
                (ran == sel_n && passed == sel_n) ? "true" : "false");
        fclose(f);
        if (ran != sel_n || passed != sel_n) {
            printf("[3way] FAIL: %d/%d passed\n", passed, sel_n);
            failures++;
        } else {
            printf("[3way] PASS: %d tensors\n", passed);
        }
    }

    /* ================= case 4: negatives ================= */
    {
        snprintf(jpath, sizeof(jpath), "%s/negatives.json", out_dir);
        FILE *f = fopen(jpath, "w");
        fprintf(f, "{\n  \"case\": \"negatives\",\n  \"checks\": [\n");
        int checks_pass = 0, checks_total = 0;

        /* n1: real bf16 tensor — bind, dispatch must name type 30 + name */
        int n1_ok = 0; char n1msg[512] = "no bf16 tensor in file";
        if (first_bf16) {
            char berr[512]; berr[0] = 0;
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, first_bf16,
                                          berr, sizeof(berr));
            if (w) {
                float act1[8]; memset(act1, 0, sizeof(act1));
                if (!h3_dit_mm_gguf(ctx, w, act1, 1, NULL, berr, sizeof(berr)))
                    n1_ok = strstr(berr, first_bf16->name) &&
                            strstr(berr, "type 30");
                snprintf(n1msg, sizeof(n1msg), "%s", berr);
            } else {
                snprintf(n1msg, sizeof(n1msg), "%s", berr);
                n1_ok = strstr(berr, first_bf16->name) &&
                        strstr(berr, "30");
            }
        }
        checks_total++; checks_pass += !!n1_ok;
        fprintf(f, "    {\"check\": \"bf16_real_rejected_by_dispatcher\", "
                   "\"tensor\": \"%s\", \"pass\": %s,\n      \"message\": \"%s\"},\n",
                first_bf16 ? first_bf16->name : "-",
                n1_ok ? "true" : "false", n1msg);

        /* n2/n3: synthetic type mutations on a real iq1_s tensor */
        const h3_gguf_tensor *base = NULL;
        for (size_t i = 0; i < store.tensor_count && !base; ++i) {
            const h3_gguf_tensor *t = h3_gguf_tensor_at(&store, i);
            if (t->ggml_type == IQ1S_GGML_TYPE) base = t;
        }
        uint32_t muts[2] = {29, 9999};
        for (int mi = 0; mi < 2; ++mi) {
            h3_gguf_tensor fake = *base;
            fake.ggml_type = muts[mi];
            fake.type_name = muts[mi] == 29 ? "iq1_m" : "bogus_type";
            char berr[512];
            int ok = 0;
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, &fake, berr, sizeof(berr));
            if (!w)
                ok = strstr(berr, base->name) &&
                     strstr(berr, muts[mi] == 29 ? "29" : "9999");
            else {   /* bound (shouldn't happen for these ids) — dispatch must fail */
                float a0[1] = {1.0f};
                ok = !h3_dit_mm_gguf(ctx, w, a0, 1, NULL, berr, sizeof(berr)) &&
                     strstr(berr, base->name);
            }
            checks_total++; checks_pass += !!ok;
            fprintf(f, "    {\"check\": \"synthetic_type_%u_rejected\", "
                       "\"tensor\": \"%s\", \"pass\": %s,\n      \"message\": "
                       "\"%s\"},\n", muts[mi], base ? base->name : "-",
                    ok ? "true" : "false", berr);
            if (w) { /* synthetic bound rows never enter residency gate below */ }
        }

        /* n4: oracle-slot residency — f16 dispatch must not change
           weight_bytes */
        {
            int ok = 0; char omsg[512] = "no f16 selection entry";
            const h3_gguf_tensor *f16 = NULL;
            for (int si = 0; si < sel_n && !f16; ++si) {
                const h3_gguf_tensor *t = h3_gguf_find(&store, sel[si]);
                if (t && t->ggml_type == 1) f16 = t;
            }
            if (f16) {
                double before = h3_gguf_metal_weight_bytes(ctx);
                char berr[512];
                const h3_gguf_metal_weight *w =
                    h3_gguf_metal_weight_bind(ctx, &store, f16, berr, sizeof(berr));
                int dispatch_ok = 0;
                if (w) {
                    int k = (int)f16->dims[0];
                    float *a = malloc((size_t)k * sizeof(float));
                    /* dst contract: must hold tokens*n floats */
                    float *d = calloc((size_t)f16->dims[1], sizeof(float));
                    gen_act(f16->name, 1, k, a);
                    dispatch_ok = h3_dit_mm_gguf(ctx, w, a, 1, d,
                                                 berr, sizeof(berr));
                    free(a); free(d);
                }
                double after = h3_gguf_metal_weight_bytes(ctx);
                ok = dispatch_ok && (after == before + (double)f16->nbytes);
                snprintf(omsg, sizeof(omsg),
                         "weight_bytes %.1f -> %.1f (only packed payload "
                         "%.1f counted; fp32 expansion temp freed per call)",
                         before, after, (double)f16->nbytes);
            }
            checks_total++; checks_pass += !!ok;
            fprintf(f, "    {\"check\": \"oracle_expansion_nonresident\", "
                       "\"pass\": %s,\n      \"note\": \"%s\"}\n",
                    ok ? "true" : "false", omsg);
        }
        /* n5 (R6): copy-bind content identity — an in-memory payload bound
           via h3_gguf_metal_weight_bind_copy must dispatch bit-identical
           Metal matmul results as the mmap bind for the same tensor/payload. */
        {
            int ok = 0; char cerr[512] = "not run";
            if (base) {
                uint8_t *payload = malloc(base->nbytes);
                if (!payload) {
                    snprintf(cerr, sizeof(cerr), "payload alloc failed");
                } else if (!h3_gguf_read_tensor_raw(&store, base->name,
                               payload, base->nbytes, cerr, sizeof(cerr))) {
                    free(payload);
                } else {
                    char berr[512];
                    const h3_gguf_metal_weight *w1 =
                        h3_gguf_metal_weight_bind(ctx, &store, base,
                                                  berr, sizeof(berr));
                    const h3_gguf_metal_weight *w2 =
                        h3_gguf_metal_weight_bind_copy(ctx, base, payload,
                                                       berr, sizeof(berr));
                    int null_ok =
                        h3_gguf_metal_weight_bind_copy(ctx, base, NULL,
                                                       berr, sizeof(berr)) == NULL;
                    if (w1 && w2 && null_ok) {
                        int k = (int)base->dims[0];
                        size_t n = (size_t)(base->ndim >= 2 ? base->dims[1] : 1);
                        float *a = malloc((size_t)k * sizeof(float));
                        float *d1 = calloc(n, sizeof(float));
                        float *d2 = calloc(n, sizeof(float));
                        gen_act(base->name, 1, k, a);
                        int m1 = h3_dit_mm_gguf(ctx, w1, a, 1, d1,
                                                berr, sizeof(berr));
                        int m2 = h3_dit_mm_gguf(ctx, w2, a, 1, d2,
                                                berr, sizeof(berr));
                        ok = m1 && m2 && !memcmp(d1, d2, n * sizeof(float));
                        snprintf(cerr, sizeof(cerr),
                                 "mm1=%d mm2=%d memcmp_eq=%d nbytes=%llu "
                                 "null_reject=%d", m1, m2,
                                 ok && memcmp(d1, d2, n * sizeof(float)) == 0,
                                 (unsigned long long)base->nbytes, null_ok);
                        free(a); free(d1); free(d2);
                    } else {
                        snprintf(cerr, sizeof(cerr),
                                 "bind=%p copy=%p null_reject=%d: %s",
                                 (void *)w1, (void *)w2, null_ok, berr);
                    }
                    free(payload);
                }
            }
            checks_total++; checks_pass += !!ok;
            fprintf(f, "    {\"check\": \"copy_bind_content_identity\", "
                       "\"tensor\": \"%s\", \"pass\": %s,\n      \"note\": "
                       "\"%s\"},\n", base ? base->name : "-",
                    ok ? "true" : "false", cerr);
        }
        fprintf(f, "  ],\n  \"checks_total\": %d,\n  \"checks_pass\": %d,\n"
                   "  \"pass\": %s\n}\n", checks_total, checks_pass,
                checks_pass == checks_total ? "true" : "false");
        fclose(f);
        printf("[negatives] %s: %d/%d checks\n",
               checks_pass == checks_total ? "PASS" : "FAIL",
               checks_pass, checks_total);
        failures += checks_pass != checks_total;
    }

    /* ================= case 5: bench ================= */
    {
        snprintf(jpath, sizeof(jpath), "%s/bench_mine.json", out_dir);
        FILE *f = fopen(jpath, "w");
        fprintf(f, "{\n  \"case\": \"bench_mine\",\n  \"tokens\": %d,\n"
                   "  \"warmup\": 3,\n  \"iters\": 20,\n  \"tensors\": [\n",
                tokens);
        for (size_t bi = 0; bi < bench_n; ++bi) {
            const h3_gguf_tensor *t = h3_gguf_find(&store, bench[bi]);
            if (!t) continue;
            const int k = (int)t->dims[0], n = (int)t->dims[1];
            char berr[512];
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, t, berr, sizeof(berr));
            if (!w) { fprintf(stderr, "bench bind failed: %s\n", berr); continue; }
            float *act = malloc((size_t)tokens * k * sizeof(float));
            gen_act(t->name, tokens, k, act);
            /* warmup: GPU-only (NULL dst) — a 1-float stack dst would be
               smashed by the tokens*n readback on wide tensors */
            for (int i = 0; i < 3; ++i)
                h3_dit_mm_gguf(ctx, w, act, tokens, NULL, berr, sizeof(berr));
            double times[20];
            for (int i = 0; i < 20; ++i) {
                double t0 = now_ms_();
                if (!h3_dit_mm_gguf(ctx, w, act, tokens, NULL, berr, sizeof(berr)))
                    times[i] = -1.0;
                else
                    times[i] = now_ms_() - t0;
            }
            /* median via simple insertion sort */
            for (int i = 1; i < 20; ++i) {
                double v = times[i]; int j = i - 1;
                while (j >= 0 && times[j] > v) { times[j+1] = times[j]; --j; }
                times[j+1] = v;
            }
            fprintf(f, "    {\"tensor\": \"%s\", \"type\": %u, \"n\": %d, "
                       "\"k\": %d,\n      \"median_ms\": %.4f, \"min_ms\": "
                       "%.4f, \"max_ms\": %.4f}%s\n",
                    t->name, t->ggml_type, n, k, times[10], times[0], times[19],
                    bi + 1 < bench_n ? "," : "");
            printf("[bench] %s: median %.4f ms (min %.4f max %.4f)\n",
                   t->name, times[10], times[0], times[19]);
            free(act);
        }
        fprintf(f, "  ]\n}\n");
        fclose(f);
    }

    /* ================= case 6: smoke over all IQ1_S ================= */
    {
        snprintf(jpath, sizeof(jpath), "%s/smoke.json", out_dir);
        FILE *f = fopen(jpath, "w");
        int smoke_ran = 0; size_t nan_total = 0; double tsum = 0.0;
        int failed_dispatch = 0;
        for (size_t i = 0; i < store.tensor_count; ++i) {
            const h3_gguf_tensor *t = h3_gguf_tensor_at(&store, i);
            if (t->ggml_type != IQ1S_GGML_TYPE) continue;
            const int k = (int)t->dims[0], n = (int)t->dims[1];
            char berr[512];
            const h3_gguf_metal_weight *w =
                h3_gguf_metal_weight_bind(ctx, &store, t, berr, sizeof(berr));
            if (!w) { failed_dispatch++; continue; }
            float *act = malloc((size_t)k * sizeof(float));
            gen_act(t->name, 1, k, act);
            double t0 = now_ms_();
            int ok = h3_dit_mm_gguf(ctx, w, act, 1, NULL, berr, sizeof(berr));
            tsum += now_ms_() - t0;
            if (ok) {
                const float *o = h3_gguf_metal_last_output(ctx);
                for (int j = 0; j < n; ++j)
                    if (o && isnan(o[j])) nan_total++;
                if (!o) failed_dispatch++;
            } else failed_dispatch++;
            free(act);
            smoke_ran++;
        }
        fprintf(f, "{\n  \"case\": \"smoke\",\n  \"iq1s_dispatched\": %d,\n"
                   "  \"dispatch_failures\": %d,\n  \"nan_outputs\": %zu,\n"
                   "  \"total_ms\": %.1f,\n  \"mean_ms_per_tensor\": %.4f,\n"
                   "  \"pass\": %s\n}\n",
                smoke_ran, failed_dispatch, nan_total, tsum,
                smoke_ran ? tsum / smoke_ran : 0.0,
                (failed_dispatch == 0 && nan_total == 0 && smoke_ran == iq1s_count)
                    ? "true" : "false");
        fclose(f);
        int pass = failed_dispatch == 0 && nan_total == 0 && smoke_ran == iq1s_count;
        printf("[smoke] %s: %d iq1_s dispatched, %zu NaN, %.1f ms total\n",
               pass ? "PASS" : "FAIL", smoke_ran, nan_total, tsum);
        failures += !pass;
    }

    h3_gguf_metal_ctx_destroy(ctx);
    h3_gguf_close(&store);
    printf("[done] %s (%d failures)\n", failures ? "FAILURES" : "ALL PASS",
           failures);
    return failures ? 1 : 0;
}
