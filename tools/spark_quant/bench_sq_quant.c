/* Spark R03-C: portable benchmark for block dequant and fused matmul.
 *
 * Reports, for every supported format at one real H3 projection shape
 * (attention-output: 5376 x 7168):
 *   - packed weight footprint and the FP16-expanded footprint it replaces,
 *   - dequant-only throughput,
 *   - fused matvec and fused N=4 matmul throughput,
 *   - the materializing (expand a row, then dot) baseline for comparison.
 *
 * These are Android CPU numbers, not Mac Metal numbers.
 */
#include "sq_inventory.h"
#include "sq_quant.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define ROWS 5376u
#define COLUMNS 7168u

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rng_state = 0x9E3779B9u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static void fill_random(uint8_t *dst, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) dst[i] = (uint8_t)rng();
}

static sq_matrix build(sq_format format, uint8_t **data_out, float **scales_out) {
    const sq_format_info *info = sq_format_get(format);
    uint64_t blocks = (COLUMNS / info->block_elems) * ROWS;
    uint8_t *data = (uint8_t *)malloc((size_t)blocks * info->block_bytes);
    float *scales =
        info->needs_row_scale ? (float *)malloc(ROWS * sizeof(float)) : NULL;
    sq_matrix m = {format, data, scales, ROWS, COLUMNS};
    for (uint64_t row = 0; row < ROWS; row++) {
        if (scales) scales[row] = 0.0005f + 0.00001f * (float)(row % 97);
        uint8_t *p = data + row * (COLUMNS / info->block_elems) * info->block_bytes;
        for (uint64_t b = 0; b < COLUMNS / info->block_elems; b++) {
            uint8_t *block = p + b * info->block_bytes;
            fill_random(block, info->block_bytes);
            switch (format) {
            case SQ_FMT_INT8: break; /* plain int8 payload */
            case SQ_FMT_MXFP8:
                block[0] = (uint8_t)(118 + (rng() % 14));
                for (int i = 1; i < 33; i++)
                    if ((block[i] & 0x7F) == 0x7F) block[i] ^= 1; /* no NaN */
                break;
            case SQ_FMT_INT4: block[0] = 0x00; block[1] = 0x34; break;
            case SQ_FMT_GGUF_Q8_0: block[0] = 0x00; block[1] = 0x3A; break;
            case SQ_FMT_GGUF_Q4_K: block[0] = 0x00; block[1] = 0x36;
                                  block[2] = 0x00; block[3] = 0x30; break;
            case SQ_FMT_GGUF_Q6_K: block[208] = 0x00; block[209] = 0x38; break;
            default: break;
            }
        }
    }
    *data_out = data;
    *scales_out = scales;
    return m;
}

static double best_matvec(const sq_matrix *m, const float *x, float *y) {
    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        double start = now_seconds();
        sq_matvec(m, x, y);
        double elapsed = now_seconds() - start;
        if (elapsed < best) best = elapsed;
    }
    return best;
}

static double best_matmul(const sq_matrix *m, const float *x, float *y) {
    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        double start = now_seconds();
        sq_matmul(m, x, 4, 4, y, 4);
        double elapsed = now_seconds() - start;
        if (elapsed < best) best = elapsed;
    }
    return best;
}

static double best_materialized(const sq_matrix *m, const float *x, float *y) {
    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        double start = now_seconds();
        sq_matvec_materialized(m, x, y);
        double elapsed = now_seconds() - start;
        if (elapsed < best) best = elapsed;
    }
    return best;
}

static double best_dequant(const sq_matrix *m) {
    float *rowbuf = (float *)malloc((size_t)m->columns * sizeof(float));
    double best = 1e9;
    float sink = 0.0f;
    for (int rep = 0; rep < 3; rep++) {
        double start = now_seconds();
        for (uint64_t row = 0; row < m->rows; row++) {
            sq_dequant_row(m, row, rowbuf);
            sink += rowbuf[0] + rowbuf[m->columns - 1];
        }
        double elapsed = now_seconds() - start;
        if (elapsed < best) best = elapsed;
    }
    if (sink == 12345.0f) fprintf(stderr, "unreachable %f\n", sink);
    free(rowbuf);
    return best;
}

int main(void) {
    float *x = (float *)malloc(COLUMNS * sizeof(float));
    float *x4 = (float *)malloc((size_t)COLUMNS * 4 * sizeof(float));
    float *y = (float *)malloc(ROWS * sizeof(float));
    float *y4 = (float *)malloc((size_t)ROWS * 4 * sizeof(float));
    for (uint64_t k = 0; k < COLUMNS; k++)
        x[k] = (float)((int)(rng() % 200) - 100) / 100.0f;
    for (uint64_t k = 0; k < COLUMNS * 4; k++)
        x4[k] = (float)((int)(rng() % 200) - 100) / 100.0f;

    printf("Spark R03-C portable benchmark: %ux%u projection, 1 thread\n",
           ROWS, COLUMNS);
    printf("macs per matvec = %.3f G, fp16-expanded weights = %.2f MiB\n",
           (double)ROWS * COLUMNS / 1e9,
           (double)ROWS * COLUMNS * 2 / (1024.0 * 1024.0));
    printf("%-12s %10s %10s %10s %10s %10s %10s\n", "format", "packedMiB",
           "deqGB/s", "mvGF/s", "mvSlowGF/s", "mm4GF/s", "chk");

    for (int f = 0; f < SQ_FMT_COUNT; f++) {
        sq_format format = (sq_format)f;
        const sq_format_info *info = sq_format_get(format);
        uint8_t *data;
        float *scales;
        sq_matrix m = build(format, &data, &scales);
        double dequant = best_dequant(&m);
        double matvec = best_matvec(&m, x, y);
        double matmul = best_matmul(&m, x4, y4);
        double slow = best_materialized(&m, x, y);
        double macs = (double)ROWS * COLUMNS;
        double packed_mib =
            (double)sq_matrix_data_bytes(&m) / (1024.0 * 1024.0);
        printf("%-12s %10.2f %10.2f %10.3f %10.3f %10.3f %10.4f\n", info->name,
               packed_mib,
               (double)sq_matrix_data_bytes(&m) / dequant / 1e9,
               2.0 * macs / matvec / 1e9,
               2.0 * macs / slow / 1e9,
               4.0 * 2.0 * macs / matmul / 1e9,
               (double)y[0] + (double)y4[0]);
        free(data);
        free(scales);
    }

    printf("\n");
    sq_h3_inventory_report(stdout);
    printf("\nNOTE: Android CPU (portable C) numbers, not Mac Metal results.\n");

    free(x);
    free(x4);
    free(y);
    free(y4);
    return 0;
}
