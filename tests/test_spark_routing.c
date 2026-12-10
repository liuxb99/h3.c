/* Routing-quality oracle for the R04-A Sol-Attn v2 design.
 *
 * Question: at a fixed KV-block budget, how much of the true attention mass
 * does each routing rule recover, and does the answer depend on the denoising
 * sigma grid (AnyFlow2 4-step / Pika Flex 6-step / Spark 4-step)?
 *
 * This is a ROUTING-QUALITY PROXY on synthetic Q/K. It is NOT a video-quality
 * result and it says nothing about Metal speed. The point is to compare
 * selection rules and to expose grid sensitivity before a Mac experiment.
 *
 * Rules compared:
 *   oracle : the B best key blocks by true attention mass (upper bound)
 *   rola   : prefix blocks + B best by mean-pooled Q.K  (Spark RoLA rule)
 *   solv1  : prefix blocks + every block with pooled score > mean + tau*std
 *            (h3.c Sol-Attn v1 rule, tau = 1.3)
 *
 * Synthetic model: each video block has a topic vector; a row's content is
 * its topic plus noise; Q and K are the content mixed with independent noise.
 * The signal fraction grows as sigma falls (alpha = 0.10 + 0.85*(1-sigma)),
 * modelling that Q/K are less informative at high noise. This is an
 * assumption, labelled as such.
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

#define S_ROWS 512
#define D_HEAD 16
#define HEADS 2
#define BLOCK 32
#define NBLK (S_ROWS / BLOCK)          /* 16 */
#define PREFIX_ROWS 64
#define PREFIX_BLOCKS (PREFIX_ROWS / BLOCK) /* 2 */
#define VIDEO_BLOCKS (NBLK - PREFIX_BLOCKS) /* 14 */
#define TAU_V1 1.3f
#define MAX_BUDGET VIDEO_BLOCKS

typedef struct {
    float q[HEADS][S_ROWS][D_HEAD];
    float k[HEADS][S_ROWS][D_HEAD];
} qk_set;

static uint32_t g_rng;

static uint32_t next_u32(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

static float next_uniform(void) {
    return (float)(next_u32() >> 8) / 16777216.0f;
}

static float next_normal(void) {
    float u1 = next_uniform();
    float u2 = next_uniform();
    if (u1 < 1e-7f) u1 = 1e-7f;
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

/* Build one Q/K sample for a given sigma. Topics are drawn first so the same
 * topic structure is used for every sigma of a run. */
static void build_qk(qk_set *out, float sigma, uint32_t seed) {
    float topic[NBLK][D_HEAD];
    g_rng = seed;
    for (int b = 0; b < NBLK; b++)
        for (int d = 0; d < D_HEAD; d++) topic[b][d] = next_normal();
    float signal = 1.0f - sigma;
    if (signal < 0.0f) signal = 0.0f;
    if (signal > 1.0f) signal = 1.0f;
    float alpha = 0.10f + 0.85f * signal; /* synthetic assumption */
    float noise = sqrtf(1.0f - alpha);
    float gain = sqrtf(alpha);
    for (int h = 0; h < HEADS; h++) {
        for (int r = 0; r < S_ROWS; r++) {
            int b = r / BLOCK;
            for (int d = 0; d < D_HEAD; d++) {
                float content = topic[b][d] + 0.5f * next_normal();
                out->q[h][r][d] = gain * content + noise * next_normal();
                out->k[h][r][d] = gain * content + noise * next_normal();
            }
        }
    }
}

/* Exact attention mass per key block for every video query block.
 * mass[qb][kb] is the average over the block's rows of the softmax weight
 * that row puts on key block kb. */
static void exact_mass(const qk_set *set, int head, float mass[NBLK][NBLK]) {
    memset(mass, 0, sizeof(float) * NBLK * NBLK);
    float scale = 1.0f / sqrtf((float)D_HEAD);
    float *weights = malloc(sizeof(float) * S_ROWS);
    if (!weights) {
        printf("out of memory\n");
        exit(2);
    }
    for (int qb = PREFIX_BLOCKS; qb < NBLK; qb++) {
        for (int r = qb * BLOCK; r < (qb + 1) * BLOCK; r++) {
            float max_logit = -INFINITY;
            for (int c = 0; c < S_ROWS; c++) {
                float dot = 0.0f;
                for (int d = 0; d < D_HEAD; d++)
                    dot += set->q[head][r][d] * set->k[head][c][d];
                dot *= scale;
                weights[c] = dot;
                if (dot > max_logit) max_logit = dot;
            }
            float sum = 0.0f;
            for (int c = 0; c < S_ROWS; c++) {
                weights[c] = expf(weights[c] - max_logit);
                sum += weights[c];
            }
            float inv = 1.0f / sum;
            for (int c = 0; c < S_ROWS; c++)
                mass[qb][c / BLOCK] += weights[c] * inv;
        }
        for (int kb = 0; kb < NBLK; kb++) mass[qb][kb] /= (float)BLOCK;
    }
    free(weights);
}

/* Mean-pooled Q.K score, as in serving/rola.py build_rola_block_map. */
static void pooled_scores(const qk_set *set, int head, float score[NBLK][NBLK]) {
    float qp[NBLK][D_HEAD], kp[NBLK][D_HEAD];
    for (int b = 0; b < NBLK; b++) {
        for (int d = 0; d < D_HEAD; d++) qp[b][d] = kp[b][d] = 0.0f;
        for (int r = b * BLOCK; r < (b + 1) * BLOCK; r++)
            for (int d = 0; d < D_HEAD; d++) {
                qp[b][d] += set->q[head][r][d];
                kp[b][d] += set->k[head][r][d];
            }
        for (int d = 0; d < D_HEAD; d++) {
            qp[b][d] /= (float)BLOCK;
            kp[b][d] /= (float)BLOCK;
        }
    }
    for (int i = 0; i < NBLK; i++)
        for (int j = 0; j < NBLK; j++) {
            float dot = 0.0f;
            for (int d = 0; d < D_HEAD; d++) dot += qp[i][d] * kp[j][d];
            score[i][j] = dot;
        }
}

static float mass_of(const float row[NBLK], const unsigned char *selected) {
    float sum = 0.0f;
    for (int kb = 0; kb < NBLK; kb++)
        if (selected[kb]) sum += row[kb];
    return sum;
}

/* Select the `budget` highest entries of score[PREFIX_BLOCKS..NBLK), always
 * keeping the prefix. Ties are broken by lowest block index. */
static void top_budget(const float row[NBLK], int budget,
                       unsigned char *selected) {
    memset(selected, 0, NBLK);
    for (int kb = 0; kb < PREFIX_BLOCKS; kb++) selected[kb] = 1;
    for (int t = 0; t < budget; t++) {
        int best = -1;
        float best_score = -INFINITY;
        for (int kb = PREFIX_BLOCKS; kb < NBLK; kb++) {
            if (selected[kb]) continue;
            if (row[kb] > best_score) { best_score = row[kb]; best = kb; }
        }
        if (best >= 0) selected[best] = 1;
    }
}

/* Sol-Attn v1: threshold = mean + tau*std over the video blocks. */
static int sol_v1_select(const float row[NBLK], unsigned char *selected) {
    memset(selected, 0, NBLK);
    for (int kb = 0; kb < PREFIX_BLOCKS; kb++) selected[kb] = 1;
    float sum = 0.0f, sum2 = 0.0f;
    for (int kb = PREFIX_BLOCKS; kb < NBLK; kb++) {
        sum += row[kb];
        sum2 += row[kb] * row[kb];
    }
    float n = (float)VIDEO_BLOCKS;
    float mean = sum / n;
    float var = sum2 / n - mean * mean;
    if (var < 0.0f) var = 0.0f;
    float threshold = mean + TAU_V1 * sqrtf(var);
    int kept = 0;
    for (int kb = PREFIX_BLOCKS; kb < NBLK; kb++)
        if (row[kb] > threshold) { selected[kb] = 1; kept++; }
    return kept;
}

typedef struct {
    double rola[MAX_BUDGET + 1];
    double oracle[MAX_BUDGET + 1];
    double sol;
    double sol_kept;
    int samples;
} curve;

static void run_grid(const char *name, const float *sigmas, int steps,
                     curve *out) {
    memset(out, 0, sizeof(*out));
    for (int step = 0; step < steps; step++) {
        qk_set *set = malloc(sizeof(*set));
        if (!set) exit(2);
        build_qk(set, sigmas[step], 0x9e3779b9u + (uint32_t)step * 7919u);
        for (int h = 0; h < HEADS; h++) {
            float mass[NBLK][NBLK], score[NBLK][NBLK];
            exact_mass(set, h, mass);
            pooled_scores(set, h, score);
            for (int qb = PREFIX_BLOCKS; qb < NBLK; qb++) {
                unsigned char selected[NBLK];
                for (int budget = 0; budget <= MAX_BUDGET; budget++) {
                    top_budget(mass[qb], budget, selected);
                    out->oracle[budget] += mass_of(mass[qb], selected);
                    top_budget(score[qb], budget, selected);
                    out->rola[budget] += mass_of(mass[qb], selected);
                }
                int kept = sol_v1_select(score[qb], selected);
                out->sol += mass_of(mass[qb], selected);
                out->sol_kept += (double)kept;
                out->samples++;
            }
        }
        free(set);
    }
    for (int b = 0; b <= MAX_BUDGET; b++) {
        out->oracle[b] /= out->samples;
        out->rola[b] /= out->samples;
    }
    out->sol /= out->samples;
    out->sol_kept /= out->samples;
    printf("\n%s (%d steps): recall of attention mass vs video-block budget\n",
           name, steps);
    printf("  budget  frac   rola   oracle   (sol_v1: recall %.3f at %.2f blocks)\n",
           out->sol, out->sol_kept);
    for (int b = 1; b <= MAX_BUDGET; b++)
        printf("  %5d  %4.1f%%  %.3f  %.3f\n", b,
               100.0 * (double)b / (double)VIDEO_BLOCKS, out->rola[b],
               out->oracle[b]);
}

static int check_curve(const curve *c, const char *name) {
    int before = g_failures;
    CHECK(c->samples > 0, "%s has samples", name);
    for (int b = 1; b <= MAX_BUDGET; b++) {
        CHECK(c->oracle[b] >= c->rola[b] - 1e-6,
              "%s oracle is an upper bound at budget %d (%.4f vs %.4f)", name,
              b, c->oracle[b], c->rola[b]);
        CHECK(c->rola[b] >= c->rola[b - 1] - 1e-6,
              "%s rola recall non-decreasing at %d", name, b);
        CHECK(c->oracle[b] >= c->oracle[b - 1] - 1e-6,
              "%s oracle recall non-decreasing at %d", name, b);
        CHECK(c->rola[b] <= 1.0 + 1e-6 && c->oracle[b] <= 1.0 + 1e-6,
              "%s recall bounded at %d", name, b);
    }
    CHECK(fabsf((float)c->rola[MAX_BUDGET] - 1.0f) < 1e-6f,
          "%s rola recall is 1 at full budget", name);
    CHECK(fabsf((float)c->oracle[MAX_BUDGET] - 1.0f) < 1e-6f,
          "%s oracle recall is 1 at full budget", name);
    /* RoLA must beat random selection at every budget. Random keeps the
     * prefix plus a uniform fraction of the video blocks. */
    for (int b = 1; b <= MAX_BUDGET; b++) {
        double random_recall = c->oracle[PREFIX_BLOCKS] +
            (double)(b - PREFIX_BLOCKS) / (double)VIDEO_BLOCKS *
                (1.0 - c->oracle[PREFIX_BLOCKS]);
        if (b > PREFIX_BLOCKS)
            CHECK(c->rola[b] >= random_recall - 0.05,
                  "%s rola beats random at %d (%.3f vs %.3f)", name, b,
                  c->rola[b], random_recall);
    }
    return g_failures == before;
}

int main(void) {
    /* Sigma grids from the R03 oracle (h3/tela-mobile formulas). */
    const float anyflow2[5] = {1.0f, 0.9689441f, 0.90566038f, 0.70588235f,
                               0.0f};
    const float pika[7] = {1.0f, 0.9729730f, 0.9230769f, 0.8f, 0.5714286f,
                          0.3333333f, 0.0f};
    const float spark[5] = {1.0f, 0.9729730f, 0.9230769f, 0.8f, 0.0f};
    curve a, p, s;
    /* The sampler evaluates sigma[i] for i < steps (the last grid point is
     * the endpoint, never a network input). */
    run_grid("AnyFlow2 4-step", anyflow2, 4, &a);
    run_grid("Pika Flex 6-step", pika, 6, &p);
    run_grid("Spark 4-step", spark, 4, &s);
    check_curve(&a, "anyflow2");
    check_curve(&p, "pika");
    check_curve(&s, "spark");

    printf("\nGrid sensitivity of pooled routing at 4 video blocks (29%%): "
           "anyflow2 %.3f, pika %.3f, spark %.3f\n", a.rola[4], p.rola[4],
           s.rola[4]);
    printf("spark_routing_oracle: %d checks, %d failures\n", g_checks,
           g_failures);
    return g_failures == 0 ? 0 : 1;
}
