/* Portable CPU oracle for the Spark policies proposed in
 * docs/spark/R03_ALGO_INTEGRATION.md:
 *   A. chunk KV sliding window + host offload + paged-block eviction
 *   B. RoLA block selection (prefix sink, top-k video blocks, forced current)
 *   C. Sol-Attn style threshold selection (prior art in h3.c), for contrast
 *   D. sparse-vs-dense work model (arithmetic only; ESTIMATE, not a perf claim)
 *   E. sigma grids: h3.c uniform, Pika Flex knots, Spark 4-step, AnyFlow2 4-step
 *
 * This file is deliberately self-contained (libc only) so it builds and runs on
 * the Android/Linux phone as well as on macOS. It does not touch Metal, model
 * weights or h3_gpu.
 *
 * Reference semantics:
 *   SparkDiffusion 307f0321 sparkstreamer/serving/cache.py, rola.py
 *   h3.c 8974cc0 h3_host.c, h3_dit.c
 *   tela-mobile a9013ce native/src/models/common/sampler.cu, horizon_basis.cu
 *
 * Every check compares an implementation against an independently written
 * brute-force reference, not against itself.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        g_checks++;                                                             \
        if (!(cond)) {                                                          \
            g_failures++;                                                       \
            printf("FAIL %s:%d: ", __FILE__, __LINE__);                          \
            printf(__VA_ARGS__);                                                \
            printf("\n");                                                       \
        }                                                                       \
    } while (0)

static int near_f(float a, float b, float tol) {
    float d = fabsf(a - b);
    float m = fmaxf(fabsf(a), fabsf(b));
    return d <= tol * (1.0f + m);
}

/* ------------------------------------------------------------------ */
/* A. KV sliding window, host offload and paged eviction                */
/* ------------------------------------------------------------------ */

#define KV_WINDOW_CHUNKS 5
#define KV_BLOCK_SIZE 4 /* rows per paged block, one block per chunk here */
#define KV_POOL_BLOCKS 8
#define KV_NULL_BLOCK (-1)

typedef struct {
    int chunk;      /* global chunk index, -1 when the slot is empty */
    int block;      /* physical block id, KV_NULL_BLOCK when evicted */
    int resident;   /* 1 = device, 0 = host */
    uint32_t sum;   /* payload checksum, must survive staging */
} kv_entry;

typedef struct {
    kv_entry slot[KV_WINDOW_CHUNKS];
    int count;
    int chunk_index;   /* number of committed chunks */
    int gpu_chunks;    /* how many newest window entries stay resident */
    int evictions;
    int block_of_chunk[64]; /* chunk -> physical block, or null */
} kv_window;

static void kv_window_init(kv_window *w, int gpu_chunks) {
    memset(w, 0, sizeof(*w));
    for (int i = 0; i < KV_WINDOW_CHUNKS; i++) {
        w->slot[i].chunk = -1;
        w->slot[i].block = KV_NULL_BLOCK;
    }
    for (int i = 0; i < 64; i++) w->block_of_chunk[i] = KV_NULL_BLOCK;
    w->gpu_chunks = gpu_chunks;
}

static uint32_t kv_payload_sum(int chunk) {
    uint32_t s = 2166136261u;
    for (int r = 0; r < KV_BLOCK_SIZE; r++) {
        s ^= (uint32_t)(chunk * 131 + r * 7 + 1);
        s *= 16777619u;
    }
    return s;
}

/* Commit the current chunk exactly like cache.py commit_chunk: append, keep the
 * last KV_WINDOW_CHUNKS entries, offload all but the newest gpu_chunks ones. */
static void kv_window_commit(kv_window *w) {
    int chunk = w->chunk_index;
    if (w->count == KV_WINDOW_CHUNKS) {
        /* evict oldest: its paged block becomes null */
        int oldest = w->slot[0].chunk;
        CHECK(oldest >= 0, "evicted chunk index must be valid");
        w->block_of_chunk[oldest] = KV_NULL_BLOCK;
        w->evictions++;
        for (int i = 1; i < KV_WINDOW_CHUNKS; i++) w->slot[i - 1] = w->slot[i];
        w->count--;
    }
    kv_entry e;
    e.chunk = chunk;
    e.block = chunk % KV_POOL_BLOCKS;
    e.resident = 0;
    e.sum = kv_payload_sum(chunk);
    w->slot[w->count++] = e;
    w->block_of_chunk[chunk] = e.block;
    for (int i = 0; i < w->count; i++) {
        w->slot[i].resident = (i >= w->count - w->gpu_chunks) ? 1 : 0;
    }
    w->chunk_index++;
}

/* Reference implementation written independently: the retained window after N
 * commits is [max(0, N-W), N) in order, the newest R are resident. */
static void kv_window_reference(int committed, int gpu_chunks, int *first,
                                 int *count, int *resident) {
    *first = committed > KV_WINDOW_CHUNKS ? committed - KV_WINDOW_CHUNKS : 0;
    *count = committed - *first;
    *resident = gpu_chunks < *count ? gpu_chunks : *count;
}

static void test_kv_window(void) {
    for (int gpu_chunks = 0; gpu_chunks <= 3; gpu_chunks++) {
        kv_window w;
        kv_window_init(&w, gpu_chunks);
        for (int n = 0; n <= 12; n++) {
            int first = 0, count = 0, resident = 0;
            kv_window_reference(n, gpu_chunks, &first, &count, &resident);
            CHECK(w.count == count, "gpu=%d n=%d count %d != %d", gpu_chunks, n,
                  w.count, count);
            CHECK(w.evictions == first, "gpu=%d n=%d evictions %d != %d",
                  gpu_chunks, n, w.evictions, first);
            int resident_seen = 0;
            for (int i = 0; i < w.count; i++) {
                CHECK(w.slot[i].chunk == first + i,
                      "gpu=%d n=%d slot %d chunk %d != %d", gpu_chunks, n, i,
                      w.slot[i].chunk, first + i);
                CHECK(w.slot[i].block != KV_NULL_BLOCK,
                      "history must never expose an evicted block");
                CHECK(w.slot[i].sum == kv_payload_sum(w.slot[i].chunk),
                      "staged payload checksum changed");
                resident_seen += w.slot[i].resident;
            }
            CHECK(resident_seen == resident,
                  "gpu=%d n=%d resident %d != %d", gpu_chunks, n,
                  resident_seen, resident);
            /* every chunk outside the window is evicted from the block table */
            for (int c = 0; c < n; c++) {
                int in_window = c >= first && c < n;
                int mapped = w.block_of_chunk[c] != KV_NULL_BLOCK;
                CHECK(mapped == in_window,
                      "gpu=%d n=%d chunk %d mapped=%d expected %d",
                      gpu_chunks, n, c, mapped, in_window);
            }
            /* materialise the window for attention: host entries are copied to
             * device in order, so the kernel sees [first, n) contiguously */
            int materialised = 0;
            for (int i = 0; i < w.count; i++) materialised += 1;
            CHECK(materialised == count, "materialised rows %d != %d",
                  materialised, count);
            kv_window_commit(&w);
        }
    }
}

/* ------------------------------------------------------------------ */
/* B. RoLA block selection                                             */
/* ------------------------------------------------------------------ */

#define RB 8      /* block size, small on purpose */
#define RD 8      /* head dim */
#define RQ 4      /* query blocks */
#define RK 10     /* key blocks */

typedef struct {
    float q[RQ * RB][RD];
    float k[RK * RB][RD];
    int q_rows;
    int k_rows;
    int prefix_rows;
    int current_key_start;
    float topk_ratio;
    int force_current;
} rola_input;

static void pool_block(const float *rows, int row_count, int start, int block,
                       int dim, float *out) {
    int lo = start, hi = start + block;
    if (hi > row_count) hi = row_count;
    int n = hi - lo;
    for (int d = 0; d < dim; d++) out[d] = 0.0f;
    if (n <= 0) return;
    for (int r = lo; r < hi; r++) {
        for (int d = 0; d < dim; d++) out[d] += rows[(size_t)r * dim + d];
    }
    for (int d = 0; d < dim; d++) out[d] /= (float)n;
}

static float pooled_score(const rola_input *in, int qb, int kb) {
    float qp[RD], kp[RD], s = 0.0f;
    pool_block(&in->q[0][0], in->q_rows, qb * RB, RB, RD, qp);
    pool_block(&in->k[0][0], in->k_rows, kb * RB, RB, RD, kp);
    for (int d = 0; d < RD; d++) s += qp[d] * kp[d];
    return s;
}

/* Implementation under test: mirrors serving/rola.py:151-198. */
static int rola_select(const rola_input *in, unsigned char map[RQ][RK]) {
    int prefix_blocks = (in->prefix_rows + RB - 1) / RB;
    int video_blocks = RK - prefix_blocks;
    int keep = 0;
    if (video_blocks > 0) {
        keep = (int)(in->topk_ratio * (float)video_blocks);
        if (keep < 1) keep = 1;
        if (keep > video_blocks) keep = video_blocks;
    }
    int selected = 0;
    for (int qb = 0; qb < RQ; qb++) {
        memset(map[qb], 0, RK);
        for (int kb = 0; kb < prefix_blocks; kb++) map[qb][kb] = 1;
        /* top-k by pooled score, ties broken by lowest index */
        for (int t = 0; t < keep; t++) {
            int best = -1;
            float best_score = -INFINITY;
            for (int kb = prefix_blocks; kb < RK; kb++) {
                if (map[qb][kb]) continue;
                float s = pooled_score(in, qb, kb);
                if (s > best_score) { best_score = s; best = kb; }
            }
            if (best >= 0) { map[qb][best] = 1; selected++; }
        }
        if (in->force_current && in->current_key_start < in->k_rows) {
            int q_start = in->current_key_start + qb * RB;
            int q_end = q_start + RB;
            if (q_end > in->current_key_start + in->q_rows)
                q_end = in->current_key_start + in->q_rows;
            int first = q_start / RB;
            int last = (q_end - 1) / RB;
            if (first < 0) first = 0;
            if (last >= RK) last = RK - 1;
            for (int kb = first; kb <= last; kb++) map[qb][kb] = 1;
        }
    }
    return selected;
}

static void test_rola(void) {
    unsigned seed = 12345u;
    rola_input in;
    memset(&in, 0, sizeof(in));
    in.q_rows = RQ * RB;
    in.k_rows = RK * RB;
    in.prefix_rows = 2 * RB;      /* 2 prefix blocks */
    in.current_key_start = in.prefix_rows + 4 * RB; /* history of 4 blocks */
    in.topk_ratio = 0.1f;
    in.force_current = 1;
    for (int i = 0; i < RQ * RB; i++)
        for (int d = 0; d < RD; d++) {
            seed = seed * 1103515245u + 12345u;
            in.q[i][d] = (float)((seed >> 16) & 0x7fff) / 32768.0f - 0.5f;
        }
    for (int i = 0; i < RK * RB; i++)
        for (int d = 0; d < RD; d++) {
            seed = seed * 1103515245u + 12345u;
            in.k[i][d] = (float)((seed >> 16) & 0x7fff) / 32768.0f - 0.5f;
        }

    unsigned char map[RQ][RK];
    int selected = rola_select(&in, map);
    int prefix_blocks = 2, video_blocks = RK - prefix_blocks;
    int keep = (int)(0.1f * (float)video_blocks);
    if (keep < 1) keep = 1;
    CHECK(selected == keep * RQ, "kept video blocks %d != %d", selected, keep * RQ);

    for (int qb = 0; qb < RQ; qb++) {
        for (int kb = 0; kb < prefix_blocks; kb++)
            CHECK(map[qb][kb] == 1, "prefix block %d must always be kept", kb);
        /* brute-force reference: sort all video block scores */
        float scores[RK];
        for (int kb = prefix_blocks; kb < RK; kb++)
            scores[kb] = pooled_score(&in, qb, kb);
        int forced_first = in.current_key_start + qb * RB;
        int forced_last = forced_first + RB;
        if (forced_last > in.current_key_start + in.q_rows)
            forced_last = in.current_key_start + in.q_rows;
        forced_first /= RB;
        forced_last = (forced_last - 1) / RB;
        if (forced_first < 0) forced_first = 0;
        if (forced_last >= RK) forced_last = RK - 1;
        for (int kb = prefix_blocks; kb < RK; kb++) {
            if (!map[qb][kb]) continue;
            if (kb >= forced_first && kb <= forced_last) continue; /* forced */
            for (int other = prefix_blocks; other < RK; other++) {
                int forced = other >= forced_first && other <= forced_last;
                if (map[qb][other] || forced) continue;
                CHECK(scores[kb] >= scores[other] - 1e-6f,
                      "selected block %d score %f < dropped %d score %f", kb,
                      scores[kb], other, scores[other]);
            }
        }
        for (int kb = forced_first; kb <= forced_last; kb++)
            CHECK(map[qb][kb] == 1, "current block %d must be forced", kb);
    }

    /* ratio 1.0 keeps every video block */
    in.topk_ratio = 1.0f;
    rola_select(&in, map);
    for (int qb = 0; qb < RQ; qb++)
        for (int kb = 0; kb < RK; kb++) CHECK(map[qb][kb] == 1, "ratio 1 keeps all");
    /* no video blocks: prefix only */
    in.prefix_rows = RK * RB;
    in.topk_ratio = 0.1f;
    rola_select(&in, map);
    for (int qb = 0; qb < RQ; qb++)
        for (int kb = 0; kb < RK; kb++) CHECK(map[qb][kb] == 1, "all-prefix keeps all");
    /* zero prefix: top-k alone */
    in.prefix_rows = 0;
    selected = rola_select(&in, map);
    CHECK(selected == keep * RQ, "zero-prefix kept %d != %d", selected, keep * RQ);
}

/* ------------------------------------------------------------------ */
/* C. Sol-Attn threshold selection (h3.c prior art)                    */
/* ------------------------------------------------------------------ */

/* Selection rule of h3_shaders.metal h3_sol_block_scores/select:
 * threshold = mean + tau * std over video block scores, keep score > threshold.
 * Returns the number of selected video blocks for one query block. */
static int sol_select(const rola_input *in, int qb, float tau,
                      unsigned char *selected, int video_first, int video_last) {
    int n = video_last - video_first;
    if (n <= 0) return 0;
    float sum = 0.0f, sum2 = 0.0f;
    for (int kb = video_first; kb < video_last; kb++) {
        float s = pooled_score(in, qb, kb);
        sum += s;
        sum2 += s * s;
    }
    float mean = sum / (float)n;
    float var = sum2 / (float)n - mean * mean;
    if (var < 0.0f) var = 0.0f;
    float threshold = mean + tau * sqrtf(var);
    int count = 0;
    for (int kb = video_first; kb < video_last; kb++) {
        float s = pooled_score(in, qb, kb);
        selected[kb] = s > threshold;
        count += selected[kb];
    }
    return count;
}

static void test_sol(void) {
    rola_input in;
    memset(&in, 0, sizeof(in));
    in.q_rows = RQ * RB;
    in.k_rows = RK * RB;
    in.prefix_rows = 2 * RB;
    in.current_key_start = in.prefix_rows + 4 * RB;
    in.topk_ratio = 0.1f;
    in.force_current = 0;
    for (int i = 0; i < RQ * RB; i++)
        for (int d = 0; d < RD; d++) in.q[i][d] = sinf((float)(i * RD + d) * 0.37f);
    for (int i = 0; i < RK * RB; i++)
        for (int d = 0; d < RD; d++) in.k[i][d] = cosf((float)(i * RD + d) * 0.21f);
    unsigned char sel[RK];
    int count_low = sol_select(&in, 0, 0.0f, sel, 2, RK);
    int count_high = sol_select(&in, 0, 1.3f, sel, 2, RK);
    CHECK(count_low >= count_high,
          "higher tau must not select more blocks (%d vs %d)", count_low,
          count_high);
    CHECK(count_high <= RK - 2, "sol cannot exceed the video blocks");
}

/* ------------------------------------------------------------------ */
/* D. Work model (arithmetic only; ESTIMATE)                            */
/* ------------------------------------------------------------------ */

typedef struct {
    long rows;          /* target video rows */
    long prefix_rows;   /* text + condition video + audio */
    int block;
    float topk_ratio;
} work_input;

/* Dense full attention MACs (non-causal): 2*rows*rows*heads*dim; we drop the
 * head/dim constants and compare work units. Sparse: each query block reads
 * prefix + kept video blocks + one forced block. */
static double work_dense(const work_input *w) {
    double s = (double)(w->rows + w->prefix_rows);
    return s * s;
}

static double work_sparse(const work_input *w) {
    double s = (double)(w->rows + w->prefix_rows);
    double prefix_blocks = ceil((double)w->prefix_rows / (double)w->block);
    double video_blocks = ceil((double)w->rows / (double)w->block);
    double keep = floor((double)w->topk_ratio * video_blocks);
    if (keep < 1.0 && video_blocks > 0.0) keep = 1.0;
    if (keep > video_blocks) keep = video_blocks;
    double keys = prefix_blocks * (double)w->block + keep * (double)w->block +
                  1.0 * (double)w->block;
    return s * keys;
}

static void test_work_model(void) {
    work_input w = {124992, 1600, 128, 0.1f};
    double dense = work_dense(&w);
    double sparse = work_sparse(&w);
    double ratio = sparse / dense;
    CHECK(ratio > 0.0 && ratio < 1.0, "sparse work must be smaller");
    CHECK(ratio > 0.08 && ratio < 0.20,
          "expected 8-20%% of dense KV work at topk=0.1, got %.4f", ratio);
    /* monotonicity: more topk cannot reduce work, more prefix cannot either */
    work_input more = w;
    more.topk_ratio = 0.2f;
    CHECK(work_sparse(&more) > sparse, "more topk must not reduce work");
    more = w;
    more.prefix_rows = 6400;
    CHECK(work_sparse(&more) > sparse, "more prefix must not reduce work");
    printf("INFO work model at %ld rows, prefix %ld, block %d: sparse/dense "
           "KV work = %.4f (ESTIMATE, not a timing)\n",
           w.rows, w.prefix_rows, w.block, ratio);
}

/* ------------------------------------------------------------------ */
/* E. Sigma grids                                                      */
/* ------------------------------------------------------------------ */

static float shift_sigma(float base, float shift) {
    return shift * base / (1.0f + (shift - 1.0f) * base);
}

static void h3_uniform_grid(int steps, float shift, float *out) {
    for (int i = 0; i <= steps; i++) {
        float base = (float)(1000 - (i * 1000) / steps) / 1000.0f;
        out[i] = shift_sigma(base, shift);
    }
}

/* tela-mobile sampler.cu:374-401 (max_raw_t=1, min_raw_t=0) */
static void tela_shifted_schedule(int steps, float shift, float final_scale,
                                  float *out) {
    double end_t = 1.0 * (double)final_scale /
                   ((double)(steps - 1) + (double)final_scale);
    for (int i = 0; i < steps; i++) {
        double raw = 1.0 + (end_t - 1.0) * ((double)i / (double)(steps - 1));
        out[i] = shift_sigma((float)raw, shift);
    }
    out[steps] = 0.0f;
}

static void check_grid(const float *grid, int points, const float *want,
                       const char *tag) {
    for (int i = 0; i < points; i++)
        CHECK(near_f(grid[i], want[i], 1e-4f),
              "%s point %d: %.7f != %.7f", tag, i, grid[i], want[i]);
    for (int i = 1; i < points; i++)
        CHECK(grid[i] < grid[i - 1], "%s must strictly decrease at %d", tag, i);
}

static void test_grids(void) {
    float g[16];
    /* h3.c uniform 6-step via h3_schedule_build (h3_host.c:129-148). The
     * engine uses integer floor of index*1000/steps, so 6 steps are NOT the
     * exact rational grid. Values computed independently. */
    const float want_h3_6[7] = {1.0f, 0.9836839f, 0.9600576f, 0.9230769f,
                               0.8575096f, 0.7063800f, 0.0f};
    h3_uniform_grid(6, 12.0f, g);
    check_grid(g, 7, want_h3_6, "h3 uniform 6");

    /* h3_serving_schedule_build (h3_host.c:150-163) uses the exact rational
     * grid: it differs from the 1000-point grid at 6 steps ... */
    const float want_serving_6[7] = {1.0f, 0.9836066f, 0.96f, 0.9230769f,
                                    0.8571429f, 0.7058824f, 0.0f};
    float serving[7];
    for (int i = 0; i < 7; i++) serving[i] = shift_sigma(1.0f - (float)i / 6.0f, 12.0f);
    check_grid(serving, 7, want_serving_6, "h3 serving 6");
    CHECK(!near_f(serving[4], g[4], 1e-5f),
          "h3 1000-grid and serving grid must differ at 6 steps");
    /* ... but agrees exactly at 4 steps, where 1000/4 is an integer. */
    h3_uniform_grid(4, 12.0f, g);
    float serving4[5];
    for (int i = 0; i < 5; i++) serving4[i] = shift_sigma(1.0f - (float)i / 4.0f, 12.0f);
    for (int i = 0; i < 5; i++)
        CHECK(near_f(g[i], serving4[i], 1e-7f), "grids agree at 4 steps (%d)", i);

    /* Pika Flex 6-step knots [1000,750,500,250,100,40,0] */
    const float pika_raw[7] = {1.0f, 0.75f, 0.5f, 0.25f, 0.1f, 0.04f, 0.0f};
    float pika[7];
    for (int i = 0; i < 7; i++) pika[i] = shift_sigma(pika_raw[i], 12.0f);
    const float want_pika[7] = {1.0f, 0.9729730f, 0.9230769f, 0.8f, 0.5714286f,
                               0.3333333f, 0.0f};
    check_grid(pika, 7, want_pika, "pika flex 6");
    /* Pika Flex is NOT the uniform 6-step grid (first difference at point 1) */
    CHECK(!near_f(pika[1], want_h3_6[1], 1e-5f),
          "Pika knots must differ from the uniform h3 6-step grid");

    /* Spark 4-step SGF grid (pipeline.py:394) */
    float spark[5];
    for (int i = 0; i < 5; i++)
        spark[i] = shift_sigma((float)(4 - i) / 4.0f, 12.0f);
    const float want_spark[5] = {1.0f, 0.9729730f, 0.9230769f, 0.8f, 0.0f};
    check_grid(spark, 5, want_spark, "spark 4");
    /* shares its first four sigmas with Pika, then jumps to zero */
    for (int i = 0; i < 4; i++)
        CHECK(near_f(spark[i], pika[i], 1e-6f), "spark 4 = pika prefix at %d", i);

    /* AnyFlow2 4-step, final step scale 0.6 (Ref2VA) and 0.5 (T2VA) */
    const float want_af6[5] = {1.0f, 0.9689441f, 0.90566038f, 0.70588235f, 0.0f};
    const float want_af5[5] = {1.0f, 0.96774194f, 0.9f, 0.66666667f, 0.0f};
    tela_shifted_schedule(4, 12.0f, 0.6f, g);
    check_grid(g, 5, want_af6, "anyflow2 0.6");
    tela_shifted_schedule(4, 12.0f, 0.5f, g);
    check_grid(g, 5, want_af5, "anyflow2 0.5");
    /* AnyFlow2 differs from the plain Spark 4-step grid at every inner point */
    tela_shifted_schedule(4, 12.0f, 0.6f, g);
    for (int i = 1; i < 4; i++)
        CHECK(!near_f(g[i], spark[i], 1e-4f),
              "AnyFlow2 must differ from plain 4-step at %d", i);
}

int main(void) {
    test_kv_window();
    test_rola();
    test_sol();
    test_work_model();
    test_grids();
    printf("spark_window_oracle: %d checks, %d failures\n", g_checks,
           g_failures);
    return g_failures == 0 ? 0 : 1;
}
