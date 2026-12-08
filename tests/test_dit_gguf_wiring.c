/* tests/test_dit_gguf_wiring.c — R5b wiring self-check (CPU phase):
   the GGUF must map 1:1 into the engine weight registry under the type
   dispatcher, and the R5a adaln fold must be deterministic + shape-right.
   Run: ./h3_dit_gguf_tests <gguf>   (expects exit 0) */
#include "h3_dit_gguf.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NEED(expr, ...) do { \
    if (!(expr)) { fprintf(stderr, "FAIL: " #expr " @%d\n", __LINE__); \
                   fprintf(stderr, __VA_ARGS__); goto fail; } \
} while (0)

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : NULL;
    if (!path) { fprintf(stderr, "usage: %s <gguf>\n", argv[0]); return 2; }
    char err[512] = "";
    int rc = 1;
    float *full = NULL;

    const char *mode=getenv("H3_DIT_NATIVE_Q4K_DIAG");
    const int q4k=mode && !strcmp(mode,"1");
    h3_dit_gguf *g = h3_dit_gguf_scan(path, err, sizeof(err));
    NEED(g != NULL, "scan: %s\n", err);
    NEED(h3_dit_gguf_entry_count(g) == 532u, "entry count %zu != 532\n",
         h3_dit_gguf_entry_count(g));
    NEED(h3_dit_gguf_disposition_count(g, H3_GGUF_DISP_IQ1S_METAL) == 208u,
         "iq1_s metal count wrong\n");
    NEED(h3_dit_gguf_disposition_count(g, H3_GGUF_DISP_BF16_UPLOAD) == 212u,
         "bf16 upload count wrong\n");
    NEED(h3_dit_gguf_disposition_count(g, H3_GGUF_DISP_ADALN_TABLE) == 102u,
         "adaln table count wrong\n");
    NEED(h3_dit_gguf_disposition_count(g, H3_GGUF_DISP_F32_UPLOAD) == 8u,
         "f32 upload count wrong\n");

    /* every IQ1_S entry must carry the R4 dispatchable type */
    for (size_t i = 0; i < h3_dit_gguf_entry_count(g); i++) {
        const h3_dit_gguf_entry *e = h3_dit_gguf_entry_at(g, i);
        if (e->disp == H3_GGUF_DISP_IQ1S_METAL)
            NEED(e->ggml_type == (q4k?12u:19u), "packed entry type %u @%zu\n", e->ggml_type, i);
    }

    if (q4k) {
        float dst=0;
        NEED(h3_dit_gguf_identity_qkv(g),"Q4_K must stay plain thirds\n");
        NEED(!h3_dit_gguf_expand_f32(g,"blocks.0.attn.qkv_proj.weight",&dst,1,err,sizeof err)
             && strstr(err,"forbids expansion"),"Q4_K expansion must fail closed: %s\n",err);
    }
    /* registry lookups on both block scopes + final layer + negatives */
    NEED(h3_dit_gguf_find(g, "blocks.0.attn.qkv_proj.weight") != NULL, "qkv b0\n");
    NEED(h3_dit_gguf_find(g, "blocks.49.mlp.fc1.weight") != NULL, "fc1 b49\n");
    NEED(h3_dit_gguf_find(g, "token_refiner.blocks.1.attn.out_proj.weight") != NULL,
         "refiner out_proj\n");
    NEED(h3_dit_gguf_find(g, "final_layer.video_out.weight") != NULL, "final video_out\n");
    NEED(h3_dit_gguf_find(g, "token_refiner.blocks.0.adaln_proj.linear.weight") == NULL,
         "refiner must not carry adaln rows\n");
    NEED(h3_dit_gguf_find(g, "blocks.50.attn.qkv_proj.weight") == NULL,
         "main blocks stop at 49\n");
    NEED(h3_dit_gguf_find(g, "blocks.0.attn.qkv_proj.bias") == NULL,
         "no qkv bias in FL2VA\n");

    /* qkv interleaved row map (R6): our gather map (engine row -> grouped
       file row) must be the exact inverse of the semantic contract
       "file row (section c, head hc, lane d) publishes to engine row
       (c + 3*hc)*128 + d" — i.e. engine rows interleave q,k,v with period
       3 per head (mainline h3_dit.c:458-461 contract; upstream H3cApp
       h3_weights.c expresses the same contract with per-head 3-block
       granularity: dst = head*3*hd + part*hd + d). */
    {
        const uint64_t rows = 1536u, hpc = 4u;   /* 3*hpc*128 = rows */
        static int seen[1536];
        memset(seen, 0, sizeof(seen));
        for (uint64_t f = 0; f < rows; f++) {         /* grouped FILE row */
            const uint64_t c = f / (hpc * 128u);      /* 0=q 1=k 2=v */
            const uint64_t hc = (f / 128u) % hpc;     /* head in section */
            const uint64_t d = f % 128u;              /* lane */
            const uint64_t e = (c + 3u * hc) * 128u + d;  /* engine row */
            const uint64_t s = h3_qkv_interleaved_src_row(e, rows);
            NEED(s == f, "rowmap != contract e=%llu ours=%llu file=%llu\n",
                 (unsigned long long)e, (unsigned long long)s,
                 (unsigned long long)f);
            NEED(!seen[s], "rowmap not bijection @%llu -> %llu\n",
                 (unsigned long long)e, (unsigned long long)s);
            seen[s] = 1;
        }
        /* semantic regions: engine heads 0,3,6.. read q heads 0,1,2..;
           1,4,7.. read k; 2,5,8.. read v. */
        for (uint64_t eh = 0; eh < 3u * hpc; eh++) {
            uint64_t s = h3_qkv_interleaved_src_row(eh * 128u, rows) / 128u;
            NEED(s == (eh % 3u) * hpc + eh / 3u,
                 "rowmap region wrong engine head %llu -> file head %llu\n",
                 (unsigned long long)eh, (unsigned long long)s);
        }
        printf("{\"event\":\"qkv_rowmap\",\"status\":\"pass\",\"rows\":1536,"
               "\"matches_interleave_contract\":true}\n");
    }

    /* adaln fold determinism + shape (R5a contract) */
    static unsigned char fold_a[96768u * 2u], fold_b[96768u * 2u];
    static unsigned char fold_final[10752u * 2u];
    NEED(h3_dit_gguf_adaln_fold_row(g, 3u, 0.37f, (uint16_t *)fold_a,
                                    sizeof(fold_a) / 2u, err, sizeof(err)),
         "fold b3: %s\n", err);
    NEED(h3_dit_gguf_adaln_fold_row(g, 3u, 0.37f, (uint16_t *)fold_b,
                                    sizeof(fold_b) / 2u, err, sizeof(err)),
         "fold b3 rerun: %s\n", err);
    NEED(memcmp(fold_a, fold_b, sizeof(fold_a)) == 0, "fold not deterministic\n");
    NEED(h3_dit_gguf_adaln_fold_row(g, 50u, 0.0f, (uint16_t *)fold_final,
                                    sizeof(fold_final) / 2u, err, sizeof(err)),
         "fold final: %s\n", err);
    NEED(h3_dit_gguf_adaln_fold_row(g, 3u, 1.0f, (uint16_t *)fold_b,
                                    sizeof(fold_b) / 2u, err, sizeof(err)),
         "fold b3 t=1: %s\n", err);
    NEED(memcmp(fold_a, fold_b, sizeof(fold_a)) != 0, "t=0.37 vs t=1 identical?\n");
    NEED(h3_dit_gguf_adaln_fold_row(g, 51u, 0.5f, (uint16_t *)fold_b,
                                    sizeof(fold_b) / 2u, err, sizeof(err)) == 0,
         "block 51 must be out of range\n");

    if (q4k) {
        printf("{\"event\":\"wiring\",\"status\":\"pass\",\"tensors\":532,\"strict_native_q4k_projections\":208}\n");
        rc=0;
        goto fail;
    }
    /* expand path: iq1_s weight dequant must produce a sane distribution */
    static float probe[1024u * 128u];   /* first 1024 rows of qkv b0 */
    const h3_dit_gguf_entry *qkv = h3_dit_gguf_find(g, "blocks.0.attn.qkv_proj.weight");
    NEED(qkv != NULL, "qkv lookup\n");
    /* expand_f32 fills rows*cols; probe a slice by expanding the whole and
       checking a prefix — capacity guard tested via a deliberately small
       buffer first. */
    NEED(h3_dit_gguf_expand_f32(g, "blocks.0.attn.qkv_proj.weight", probe,
                                1000u, err, sizeof(err)) == 0,
         "capacity guard must reject undersized dst\n");
    double acc = 0.0, acc2 = 0.0, mx = 0.0;
    /* full expand into probe window via a big alloc */
    full = malloc((size_t)qkv->rows * (size_t)qkv->cols * sizeof(float));
    NEED(full != NULL, "oom\n");
    NEED(h3_dit_gguf_expand_f32(g, "blocks.0.attn.qkv_proj.weight", full,
                                (size_t)qkv->rows * qkv->cols, err, sizeof(err)),
         "expand qkv: %s\n", err);
    for (uint64_t i = 0; i < 1u << 20; i++) {
        double v = full[i];
        acc += v; acc2 += v * v;
        if (v > mx) mx = v;
        if (-v > mx) mx = -v;
    }
    double mean = acc / 1048576.0, rms = acc2 / 1048576.0;
    printf("{\"event\":\"wiring_probe\",\"tensor\":\"blocks.0.attn.qkv_proj.weight\","
           "\"first_1M_mean\":%.6f,\"first_1M_rms\":%.6f,\"first_1M_max_abs\":%.6f}\n",
           mean, sqrt(rms), mx);
    NEED(fabs(mean) < 0.05, "iq1_s dequant mean off: %f\n", mean);
    NEED(rms > 1e-4 && rms < 10.0, "iq1_s dequant rms implausible: %f\n", rms);
    NEED(mx > 0.0, "all-zero dequant\n");
    free(full); full = NULL;

    printf("{\"event\":\"wiring\",\"status\":\"pass\",\"tensors\":532}\n");
    rc = 0;
fail:
    free(full);
    h3_dit_gguf_free(g);
    return rc;
}
