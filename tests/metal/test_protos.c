/* Android-runnable tests for the Spark R03-B Metal prototypes.
 *
 * These tests execute the CPU references in paged_attention_ref.c and
 * dequant_ref.c, which mirror the two Metal kernels structurally. They cannot
 * prove the shaders compile or run on a GPU; they pin the algorithm, the
 * paging/eviction/masking semantics and the dequantisation arithmetic so that
 * Mac-side shader work starts from a checked design.
 *
 * Build and run:  make -C tests/metal
 */
#include "dequant_ref.h"
#include "paged_attention_ref.h"
#include "proto_common.h"

#include <math.h>
#include <string.h>

static void fill_random(proto_rng *rng, float *values, size_t count,
                        float low, float high, int round_to_bf16) {
    for (size_t index = 0; index < count; index++) {
        float value = proto_rng_uniform(rng, low, high);
        values[index] = round_to_bf16 ? proto_bf16_round(value) : value;
    }
}

static int compare_arrays(const char *label, const float *actual,
                          const float *expected, size_t count,
                          double tolerance, double *worst_out) {
    double worst = 0.0;
    size_t worst_index = 0;
    for (size_t index = 0; index < count; index++) {
        double scale = fabs((double)expected[index]) > 1.0 ?
                       fabs((double)expected[index]) : 1.0;
        double error = fabs((double)actual[index] - (double)expected[index]) / scale;
        if (isnan(actual[index])) error = INFINITY;
        if (error > worst) { worst = error; worst_index = index; }
    }
    if (worst_out) *worst_out = worst;
    if (worst > tolerance) {
        printf("  %s: worst relative error %.3e at %zu (limit %.1e)\n",
               label, worst, worst_index, tolerance);
        return 0;
    }
    return 1;
}

/* ---------------------------------------------------------------- paging -- */

static void test_paging_permutation(proto_test_state *state) {
    enum { Q_LEN = 40, KV_BLOCKS = 3, HEADS = 2, HEAD_DIM = 128 };
    const int KV_LEN = KV_BLOCKS * H3_REF_BLOCK_K;
    const int Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q;
    const int PAGES = KV_BLOCKS;

    proto_rng rng; proto_rng_seed(&rng, 0x1234);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)PAGES * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -1.0f, 1.0f, 1);

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 0, 1.0f / sqrtf((float)HEAD_DIM), 1 };

    /* Identity page table: logical block i -> physical page i. */
    uint32_t identity[KV_BLOCKS];
    for (int index = 0; index < KV_BLOCKS; index++) identity[index] = (uint32_t)index;

    /* Shuffled physical placement: logical block i lives in page perm[i]. The
     * KV payload is written at the physical page, so the logical view is
     * unchanged and the output must be bit-identical. */
    uint32_t perm[KV_BLOCKS] = {2, 0, 1};
    float kv_shuffled[sizeof(kv) / sizeof(kv[0])];
    const size_t page_elements = (size_t)H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM;
    for (int logical = 0; logical < KV_BLOCKS; logical++) {
        memcpy(kv_shuffled + (size_t)perm[logical] * page_elements,
               kv + (size_t)logical * page_elements,
               sizeof(float) * page_elements);
    }

    float out_identity[Q_LEN * HEADS * HEAD_DIM];
    float out_permuted[Q_LEN * HEADS * HEAD_DIM];
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, identity, NULL, out_identity, &config);
    paged_attention_ref(q, kv_shuffled, perm, NULL, out_permuted, &config);
    paged_attention_oracle(q, kv_shuffled, perm, NULL, out_oracle, &config);

    PROTO_CHECK(state,
                compare_arrays("permuted vs identity", out_permuted,
                               out_identity, sizeof(out_identity) / sizeof(float),
                               0.0, NULL),
                "physical page permutation changed the logical result");
    PROTO_CHECK(state,
                compare_arrays("ref vs oracle", out_permuted, out_oracle,
                               sizeof(out_oracle) / sizeof(float), 6e-3, NULL),
                "blocked online softmax disagrees with the exact oracle");
}

static void test_eviction_equivalence(proto_test_state *state) {
    enum { Q_LEN = 32, KV_BLOCKS = 5, HEADS = 2, HEAD_DIM = 128 };
    const int KV_LEN = KV_BLOCKS * H3_REF_BLOCK_K;
    const int Q_BLOCKS = 1;
    const int PAGES = KV_BLOCKS;

    proto_rng rng; proto_rng_seed(&rng, 0xBEEF);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)PAGES * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -1.0f, 1.0f, 1);

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 0, 1.0f / sqrtf((float)HEAD_DIM), 1 };
    uint32_t evicted_table[KV_BLOCKS];   /* block 2 evicted */
    for (int index = 0; index < KV_BLOCKS; index++)
        evicted_table[index] = index == 2 ? 0xffffffffu : (uint32_t)index;

    float out_evicted[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, evicted_table, NULL, out_evicted, &config);

    /* Compacting the surviving blocks must not change the result: attention
     * is a sum over keys, and the kept keys are the same multiset in the same
     * order. */
    uint32_t compact_table[KV_BLOCKS - 1] = {0, 1, 3, 4};
    paged_ref_config compact = {Q_LEN, (KV_BLOCKS - 1) * H3_REF_BLOCK_K, HEADS,
                                HEAD_DIM, KV_BLOCKS - 1, Q_BLOCKS, 0,
                                1.0f / sqrtf((float)HEAD_DIM), 1 };
    float out_compact[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, compact_table, NULL, out_compact, &compact);

    PROTO_CHECK(state,
                compare_arrays("evicted vs compacted", out_evicted, out_compact,
                               sizeof(out_evicted) / sizeof(float), 0.0, NULL),
                "eviction is not equivalent to removing the keys");
}

/* ------------------------------------------------------------- RoLA mask -- */

static void test_rola_routing(proto_test_state *state) {
    enum { Q_LEN = 64, KV_BLOCKS = 10, HEADS = 4, HEAD_DIM = 128,
           PREFIX_BLOCKS = 2 };
    const int KV_LEN = KV_BLOCKS * H3_REF_BLOCK_K;
    const int Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q;
    const float topk_ratio = 0.1f;

    proto_rng rng; proto_rng_seed(&rng, 0x5EED);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float k[KV_LEN * HEADS * HEAD_DIM];
    float v[KV_LEN * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, k, sizeof(k) / sizeof(k[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, v, sizeof(v) / sizeof(v[0]), -1.0f, 1.0f, 1);

    float scores[HEADS * Q_BLOCKS * KV_BLOCKS];
    rola_block_scores_ref(q, k, Q_LEN, KV_LEN, HEADS, HEAD_DIM, Q_BLOCKS,
                          KV_BLOCKS, scores);
    uint8_t block_map[HEADS * Q_BLOCKS * KV_BLOCKS];
    rola_block_map_ref(scores, HEADS, Q_BLOCKS, KV_BLOCKS, PREFIX_BLOCKS,
                       topk_ratio, 1, 0, Q_LEN, block_map);

    int video_blocks = KV_BLOCKS - PREFIX_BLOCKS;
    int keep = (int)(topk_ratio * video_blocks);
    if (keep < 1) keep = 1;
    int dense_prefix_ok = 1;
    int count_ok = 1;
    int topk_ok = 1;
    for (int head = 0; head < HEADS; head++) {
        for (int qb = 0; qb < Q_BLOCKS; qb++) {
            const uint8_t *row = block_map +
                ((size_t)head * Q_BLOCKS + qb) * KV_BLOCKS;
            int count = 0;
            for (int kb = 0; kb < KV_BLOCKS; kb++) count += row[kb] != 0;
            if (count != PREFIX_BLOCKS + keep) count_ok = 0;
            for (int kb = 0; kb < PREFIX_BLOCKS; kb++)
                if (!row[kb]) dense_prefix_ok = 0;
            for (int kb = 0; kb < KV_BLOCKS; kb++) {
                if (!row[kb] || kb < PREFIX_BLOCKS) continue;
                float selected = scores[((size_t)head * Q_BLOCKS + qb) *
                                        KV_BLOCKS + kb];
                for (int other = PREFIX_BLOCKS; other < KV_BLOCKS; other++) {
                    if (row[other]) continue;
                    float skipped = scores[((size_t)head * Q_BLOCKS + qb) *
                                           KV_BLOCKS + other];
                    if (skipped > selected) topk_ok = 0;
                }
            }
        }
    }
    PROTO_CHECK(state, dense_prefix_ok, "prefix blocks must always be dense");
    PROTO_CHECK(state, count_ok, "selected block count must be prefix + keep");
    PROTO_CHECK(state, topk_ok, "a skipped block scored above a selected one");

    /* The masked kernel must agree with the oracle that applies the same map. */
    float kv[(size_t)KV_BLOCKS * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    const size_t page_elements = (size_t)H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM;
    for (int block = 0; block < KV_BLOCKS; block++) {
        for (int token = 0; token < H3_REF_BLOCK_K; token++) {
            for (int head = 0; head < HEADS; head++) {
                for (int d = 0; d < HEAD_DIM; d++) {
                    size_t base = (size_t)block * page_elements +
                        ((size_t)token * 2 * HEADS + head) * HEAD_DIM + d;
                    kv[base] = k[((size_t)(block * H3_REF_BLOCK_K + token) * HEADS +
                                 head) * HEAD_DIM + d];
                    kv[base + (size_t)HEADS * HEAD_DIM] =
                        v[((size_t)(block * H3_REF_BLOCK_K + token) * HEADS +
                           head) * HEAD_DIM + d];
                }
            }
        }
    }
    uint32_t page_table[KV_BLOCKS];
    for (int index = 0; index < KV_BLOCKS; index++) page_table[index] = (uint32_t)index;

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 1, 1.0f / sqrtf((float)HEAD_DIM), 1 };
    float out_ref[Q_LEN * HEADS * HEAD_DIM];
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, page_table, block_map, out_ref, &config);
    paged_attention_oracle(q, kv, page_table, block_map, out_oracle, &config);
    PROTO_CHECK(state,
                compare_arrays("masked ref vs oracle", out_ref, out_oracle,
                               sizeof(out_ref) / sizeof(float), 6e-3, NULL),
                "block-sparse attention disagrees with the exact oracle");
}

/* --------------------------------------------------------------- tails -- */

static void test_tail_masking(proto_test_state *state) {
    enum { Q_LEN = 50, KV_LEN = 150, HEADS = 3, HEAD_DIM = 32 };
    const int KV_BLOCKS = (KV_LEN + H3_REF_BLOCK_K - 1) / H3_REF_BLOCK_K;
    const int Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q;
    const int PAGES = KV_BLOCKS;

    proto_rng rng; proto_rng_seed(&rng, 0xCAFE);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)PAGES * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -1.0f, 1.0f, 1);
    uint32_t page_table[KV_BLOCKS];
    for (int index = 0; index < KV_BLOCKS; index++) page_table[index] = (uint32_t)index;

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 0, 1.0f / sqrtf((float)HEAD_DIM), 1 };
    float out_ref[Q_LEN * HEADS * HEAD_DIM];
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, page_table, NULL, out_ref, &config);
    paged_attention_oracle(q, kv, page_table, NULL, out_oracle, &config);
    PROTO_CHECK(state,
                compare_arrays("tail ref vs oracle", out_ref, out_oracle,
                               sizeof(out_ref) / sizeof(float), 6e-3, NULL),
                "tail masking (partial q and kv blocks) is wrong");
}

static void test_numerical_stability(proto_test_state *state) {
    enum { Q_LEN = 32, KV_BLOCKS = 2, HEADS = 1, HEAD_DIM = 128 };
    const int KV_LEN = KV_BLOCKS * H3_REF_BLOCK_K;

    proto_rng rng; proto_rng_seed(&rng, 0xF00D);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)KV_BLOCKS * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    /* Large magnitudes with a large scale stress the running-max update. */
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -40.0f, 40.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -40.0f, 40.0f, 1);
    uint32_t page_table[KV_BLOCKS] = {0, 1};

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, 1, 0, 1.0f, 1};
    float out_ref[Q_LEN * HEADS * HEAD_DIM];
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, page_table, NULL, out_ref, &config);
    paged_attention_oracle(q, kv, page_table, NULL, out_oracle, &config);
    int finite = 1;
    for (size_t index = 0; index < sizeof(out_ref) / sizeof(float); index++)
        if (!isfinite(out_ref[index])) finite = 0;
    PROTO_CHECK(state, finite, "large logits produced a non-finite output");
    PROTO_CHECK(state,
                compare_arrays("unstable ref vs oracle", out_ref, out_oracle,
                               sizeof(out_ref) / sizeof(float), 6e-3, NULL),
                "online softmax lost accuracy with large logits");
}

static void test_empty_window(proto_test_state *state) {
    enum { Q_LEN = 8, KV_BLOCKS = 2, HEADS = 1, HEAD_DIM = 128 };
    const int KV_LEN = KV_BLOCKS * H3_REF_BLOCK_K;

    proto_rng rng; proto_rng_seed(&rng, 0xABBA);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)KV_BLOCKS * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -1.0f, 1.0f, 1);
    uint32_t page_table[KV_BLOCKS] = {0xffffffffu, 0xffffffffu};

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, 1, 0, 1.0f, 1};
    float out[Q_LEN * HEADS * HEAD_DIM];
    for (size_t index = 0; index < sizeof(out) / sizeof(float); index++) out[index] = 7.0f;
    paged_attention_ref(q, kv, page_table, NULL, out, &config);
    int all_zero = 1;
    for (size_t index = 0; index < sizeof(out) / sizeof(float); index++)
        if (out[index] != 0.0f) all_zero = 0;
    PROTO_CHECK(state, all_zero, "a fully evicted KV window must produce zeros");
}

/* ------------------------------------------------------------- dequant -- */

static void test_dequant_formula(proto_test_state *state) {
    enum { N = 5, K = 40, G = 16 };
    const int groups = (K + G - 1) / G;   /* 3, last group has 8 columns */
    proto_rng rng; proto_rng_seed(&rng, 0xD00D);
    uint8_t packed[N * (K / 2)];
    float scales[N * 3];
    uint8_t zeros[N * 3];
    for (size_t index = 0; index < sizeof(packed); index++)
        packed[index] = (uint8_t)(proto_rng_next(&rng) & 0xffu);
    for (int index = 0; index < N * 3; index++) {
        scales[index] = proto_rng_uniform(&rng, 0.01f, 0.5f);
        zeros[index] = (uint8_t)(proto_rng_next(&rng) & 0x0fu);
    }
    float out[N * K];
    dequant_w4_ref(packed, scales, zeros, N, K, G, groups, out);
    int matched = 1;
    for (int n = 0; n < N; n++) {
        for (int k = 0; k < K; k++) {
            uint8_t byte = packed[n * (K / 2) + (k >> 1)];
            float nibble = (k & 1) ? (float)(byte >> 4) : (float)(byte & 0x0f);
            int group = k / G;
            float expected = (nibble - (float)zeros[n * groups + group]) *
                             scales[n * groups + group];
            if (fabsf(out[n * K + k] - expected) > 1e-6f) matched = 0;
        }
    }
    PROTO_CHECK(state, matched, "dequant_w4_ref does not match the formula");
}

static void test_gemm_matches_oracle(proto_test_state *state) {
    enum { M = 37, N = 53, K = 45, G = 16 };
    const int groups = (K + G - 1) / G;
    proto_rng rng; proto_rng_seed(&rng, 0x1357);
    float a[M * K];
    uint8_t packed[N * (K / 2)];
    float scales[N * 4];
    uint8_t zeros[N * 4];
    float bias[N];
    fill_random(&rng, a, sizeof(a) / sizeof(a[0]), -1.0f, 1.0f, 1);
    for (size_t index = 0; index < sizeof(packed); index++)
        packed[index] = (uint8_t)(proto_rng_next(&rng) & 0xffu);
    for (int index = 0; index < N * 4; index++) {
        scales[index] = proto_rng_uniform(&rng, 0.01f, 0.2f);
        zeros[index] = (uint8_t)(proto_rng_next(&rng) & 0x0fu);
    }
    fill_random(&rng, bias, N, -0.5f, 0.5f, 1);

    gemm_ref_config config = {M, K, N, G, groups, 1};
    float out_ref[M * N];
    float out_oracle[M * N];
    linear_w4a8_ref(a, packed, scales, zeros, bias, out_ref, &config);
    linear_w4a8_oracle(a, packed, scales, zeros, bias, out_oracle, &config);
    double worst = 0.0;
    int ok = compare_arrays("gemm ref vs oracle", out_ref, out_oracle,
                            (size_t)M * N, 5e-3, &worst);
    printf("  gemm worst relative error %.3e (M=%d N=%d K=%d G=%d)\n",
           worst, M, N, K, G);
    PROTO_CHECK(state, ok, "tiled W4A8 GEMM disagrees with the exact oracle");
}

static void test_group_tail_and_alignment(proto_test_state *state) {
    /* K a multiple of the 32-wide tile and of G: exercises the fully aligned
     * path; K=40 above exercises the tail path. */
    enum { M = 64, N = 64, K = 64, G = 32 };
    const int groups = K / G;
    proto_rng rng; proto_rng_seed(&rng, 0x2468);
    float a[M * K];
    uint8_t packed[N * (K / 2)];
    float scales[N * 2];
    uint8_t zeros[N * 2];
    fill_random(&rng, a, sizeof(a) / sizeof(a[0]), -1.0f, 1.0f, 1);
    for (size_t index = 0; index < sizeof(packed); index++)
        packed[index] = (uint8_t)(proto_rng_next(&rng) & 0xffu);
    for (int index = 0; index < N * 2; index++) {
        scales[index] = proto_rng_uniform(&rng, 0.01f, 0.2f);
        zeros[index] = 8;   /* signed zero point */
    }
    gemm_ref_config config = {M, K, N, G, groups, 0};
    float out_ref[M * N];
    float out_oracle[M * N];
    linear_w4a8_ref(a, packed, scales, zeros, NULL, out_ref, &config);
    linear_w4a8_oracle(a, packed, scales, zeros, NULL, out_oracle, &config);
    PROTO_CHECK(state,
                compare_arrays("aligned gemm", out_ref, out_oracle,
                               (size_t)M * N, 5e-3, NULL),
                "aligned W4A8 GEMM disagrees with the exact oracle");

    /* A zero scale must zero the contribution of that group exactly. */
    for (int index = 0; index < N * 2; index++) scales[index] = 0.0f;
    linear_w4a8_ref(a, packed, scales, zeros, NULL, out_ref, &config);
    int all_zero = 1;
    for (size_t index = 0; index < sizeof(out_ref) / sizeof(float); index++)
        if (out_ref[index] != 0.0f) all_zero = 0;
    PROTO_CHECK(state, all_zero, "zero group scales must produce zero output");
}

static void test_leading_masked_block(proto_test_state *state) {
    /* A block map that selects only a block whose keys are all beyond kv_len.
     * The first key seen by the online softmax is then fully masked, which
     * used to evaluate exp(-inf - -inf) = NaN. */
    enum { Q_LEN = 32, KV_LEN = 64, HEADS = 1, HEAD_DIM = 128, KV_BLOCKS = 2 };
    proto_rng rng; proto_rng_seed(&rng, 0x7777);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float kv[(size_t)KV_BLOCKS * H3_REF_BLOCK_K * 2 * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, kv, sizeof(kv) / sizeof(kv[0]), -1.0f, 1.0f, 1);
    uint32_t page_table[KV_BLOCKS] = {0, 1};
    uint8_t block_map[KV_BLOCKS] = {0, 1};   /* only the out-of-range block */

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, 1, 1,
                               1.0f / sqrtf((float)HEAD_DIM), 1 };
    float out[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, kv, page_table, block_map, out, &config);
    int finite_and_zero = 1;
    for (size_t index = 0; index < sizeof(out) / sizeof(float); index++)
        if (!isfinite(out[index]) || out[index] != 0.0f) finite_and_zero = 0;
    PROTO_CHECK(state, finite_and_zero,
                "a leading fully-masked block must produce finite zeros");
}

/* ----------------------------------------------------------------- v2 -- */

/* Pack separate K/V rows [rows, heads, dim] into the interleaved page pool
 * [pages, 64, 2, heads, dim] the v1 reference and the oracle consume. Rows past
 * `rows` are zero. */
static void interleave_kv(const float *k, const float *v, int rows, int heads,
                          int head_dim, int pages, float *pool) {
    const size_t page_elements = (size_t)H3_REF_PAGE_TOKENS * 2 * heads * head_dim;
    for (int page = 0; page < pages; page++) {
        for (int token = 0; token < H3_REF_PAGE_TOKENS; token++) {
            int row = page * H3_REF_PAGE_TOKENS + token;
            for (int head = 0; head < heads; head++) {
                for (int d = 0; d < head_dim; d++) {
                    size_t base = (size_t)page * page_elements +
                        ((size_t)token * 2 * heads + head) * head_dim + d;
                    if (row < rows) {
                        pool[base] = k[((size_t)row * heads + head) * head_dim + d];
                        pool[base + (size_t)heads * head_dim] =
                            v[((size_t)row * heads + head) * head_dim + d];
                    } else {
                        pool[base] = 0.0f;
                        pool[base + (size_t)heads * head_dim] = 0.0f;
                    }
                }
            }
        }
    }
}

static void test_v2_dense_fallback(proto_test_state *state) {
    /* Dense fallback mode of h3_spark_sdpa_v2: no page table, no block map,
     * with q_len and kv_len both off the tile boundaries (tails). */
    enum { Q_LEN = 40, KV_LEN = 100, HEADS = 2, HEAD_DIM = 128 };
    const int KV_BLOCKS = (KV_LEN + H3_REF_PAGE_TOKENS - 1) / H3_REF_PAGE_TOKENS;
    const int Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q;

    proto_rng rng; proto_rng_seed(&rng, 0x2222);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float k[KV_LEN * HEADS * HEAD_DIM];
    float v[KV_LEN * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, k, sizeof(k) / sizeof(k[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, v, sizeof(v) / sizeof(v[0]), -1.0f, 1.0f, 1);

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 0, 1.0f / sqrtf((float)HEAD_DIM), 0};
    float out_v2[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref_v2(q, k, v, NULL, NULL, out_v2, &config);

    float pool[(size_t)KV_BLOCKS * H3_REF_PAGE_TOKENS * 2 * HEADS * HEAD_DIM];
    interleave_kv(k, v, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, pool);
    uint32_t identity[8];
    for (int index = 0; index < KV_BLOCKS; index++) identity[index] = (uint32_t)index;
    paged_ref_config oracle = config;
    oracle.use_page_table = 1;
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_oracle(q, pool, identity, NULL, out_oracle, &oracle);
    PROTO_CHECK(state,
                compare_arrays("v2 dense vs oracle", out_v2, out_oracle,
                               sizeof(out_v2) / sizeof(float), 6e-3, NULL),
                "v2 dense fallback disagrees with the exact oracle");
}

static void test_v2_matches_v1(proto_test_state *state) {
    /* Same keys, same order, different tiling (64 vs 32), K/V layout and
     * vectorisation: the results must agree up to floating-point rounding. */
    enum { Q_LEN = 32, KV_BLOCKS = 3, HEADS = 2, HEAD_DIM = 128 };
    const int KV_LEN = KV_BLOCKS * H3_REF_PAGE_TOKENS;

    proto_rng rng; proto_rng_seed(&rng, 0x3333);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float k[KV_LEN * HEADS * HEAD_DIM];
    float v[KV_LEN * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, k, sizeof(k) / sizeof(k[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, v, sizeof(v) / sizeof(v[0]), -1.0f, 1.0f, 1);
    float pool[(size_t)KV_BLOCKS * H3_REF_PAGE_TOKENS * 2 * HEADS * HEAD_DIM];
    interleave_kv(k, v, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, pool);
    uint32_t page_table[KV_BLOCKS] = {0, 1, 2};
    uint8_t block_map[KV_BLOCKS] = {1, 1, 1};

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, 1, 1,
                               1.0f / sqrtf((float)HEAD_DIM), 1};
    float out_v1[Q_LEN * HEADS * HEAD_DIM];
    float out_v2[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref(q, pool, page_table, block_map, out_v1, &config);
    paged_attention_ref_v2(q, k, v, page_table, block_map, out_v2, &config);
    double worst = 0.0;
    int ok = compare_arrays("v2 vs v1", out_v2, out_v1,
                            sizeof(out_v2) / sizeof(float), 1e-5, &worst);
    printf("  v2 vs v1 worst relative error %.3e\n", worst);
    PROTO_CHECK(state, ok, "v2 tiling changed the result beyond rounding");
}

static void test_v2_routed_evicted(proto_test_state *state) {
    enum { Q_LEN = 64, KV_BLOCKS = 10, HEADS = 4, HEAD_DIM = 128,
           PREFIX_BLOCKS = 2 };
    const int KV_LEN = KV_BLOCKS * H3_REF_PAGE_TOKENS;
    const int Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q;

    proto_rng rng; proto_rng_seed(&rng, 0x4444);
    float q[Q_LEN * HEADS * HEAD_DIM];
    float k[KV_LEN * HEADS * HEAD_DIM];
    float v[KV_LEN * HEADS * HEAD_DIM];
    fill_random(&rng, q, sizeof(q) / sizeof(q[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, k, sizeof(k) / sizeof(k[0]), -1.0f, 1.0f, 1);
    fill_random(&rng, v, sizeof(v) / sizeof(v[0]), -1.0f, 1.0f, 1);
    float scores[HEADS * Q_BLOCKS * KV_BLOCKS];
    rola_block_scores_ref(q, k, Q_LEN, KV_LEN, HEADS, HEAD_DIM, Q_BLOCKS,
                          KV_BLOCKS, scores);
    uint8_t block_map[HEADS * Q_BLOCKS * KV_BLOCKS];
    rola_block_map_ref(scores, HEADS, Q_BLOCKS, KV_BLOCKS, PREFIX_BLOCKS,
                       0.1f, 1, 0, Q_LEN, block_map);

    float pool[(size_t)KV_BLOCKS * H3_REF_PAGE_TOKENS * 2 * HEADS * HEAD_DIM];
    interleave_kv(k, v, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS, pool);
    uint32_t page_table[KV_BLOCKS];
    for (int index = 0; index < KV_BLOCKS; index++)
        page_table[index] = index == 7 ? 0xffffffffu : (uint32_t)index;

    paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                               Q_BLOCKS, 1, 1.0f / sqrtf((float)HEAD_DIM), 1};
    float out_v2[Q_LEN * HEADS * HEAD_DIM];
    float out_oracle[Q_LEN * HEADS * HEAD_DIM];
    paged_attention_ref_v2(q, k, v, page_table, block_map, out_v2, &config);
    paged_attention_oracle(q, pool, page_table, block_map, out_oracle, &config);
    PROTO_CHECK(state,
                compare_arrays("v2 routed+evicted vs oracle", out_v2, out_oracle,
                               sizeof(out_v2) / sizeof(float), 6e-3, NULL),
                "v2 routed/evicted path disagrees with the exact oracle");
}

int main(void) {
    proto_test_state state = {"prototypes", 0, 0};
    struct { const char *name; void (*run)(proto_test_state *); } tests[] = {
        {"paging_permutation", test_paging_permutation},
        {"eviction_equivalence", test_eviction_equivalence},
        {"rola_routing", test_rola_routing},
        {"tail_masking", test_tail_masking},
        {"numerical_stability", test_numerical_stability},
        {"empty_window", test_empty_window},
        {"leading_masked_block", test_leading_masked_block},
        {"v2_dense_fallback", test_v2_dense_fallback},
        {"v2_matches_v1", test_v2_matches_v1},
        {"v2_routed_evicted", test_v2_routed_evicted},
        {"dequant_formula", test_dequant_formula},
        {"gemm_matches_oracle", test_gemm_matches_oracle},
        {"group_tail_and_alignment", test_group_tail_and_alignment},
    };
    for (size_t index = 0; index < sizeof(tests) / sizeof(tests[0]); index++) {
        int before = state.failures;
        printf("[ RUN ] %s\n", tests[index].name);
        tests[index].run(&state);
        printf("[ %s ] %s\n", state.failures == before ? " OK " : "FAIL",
               tests[index].name);
    }
    printf("%d checks, %d failures\n", state.checks, state.failures);
    return state.failures ? 1 : 0;
}
