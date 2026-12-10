/* Spark R04-C: Android CPU measurements for W4A8 repacking and the fused
 * reference matmul. Portable C, single threaded - not Mac numbers. */
#define _POSIX_C_SOURCE 200809L
#include "../../h3_spark_w4a8.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint32_t rng_state = 0x51ED270Bu;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}
static float random_float(void) {
    return (float)((int)(rng() % 2001) - 1000) / 500.0f;
}

static void build_matrix(h3_w4a8_tensor *tensor, uint32_t rows,
                         uint32_t columns, uint32_t group) {
    uint32_t groups = (columns + group - 1) / group;
    tensor->packed = calloc((size_t)rows * ((columns + 1) / 2), 1);
    tensor->scales = calloc((size_t)rows * groups, sizeof(float));
    tensor->zeros = calloc((size_t)rows * groups, 1);
    tensor->matrix.rows = rows;
    tensor->matrix.columns = columns;
    tensor->matrix.group_size = group;
    tensor->matrix.groups = groups;
    tensor->matrix.packed = tensor->packed;
    tensor->matrix.scales = tensor->scales;
    tensor->matrix.zeros = tensor->zeros;
    float *row = malloc((size_t)columns * sizeof(float));
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t k = 0; k < columns; k++) row[k] = random_float();
        h3_w4a8_quantize_row(row, columns, group,
                             tensor->packed + (size_t)r * ((columns + 1) / 2),
                             tensor->scales + (size_t)r * groups,
                             tensor->zeros + (size_t)r * groups);
    }
    free(row);
}

static void free_matrix(h3_w4a8_tensor *tensor) { h3_w4a8_tensor_free(tensor); }

static void bench_repack(void) {
    const uint32_t rows = 1024, columns = 7168;
    float *row = malloc((size_t)columns * sizeof(float));
    uint8_t *packed = malloc((columns + 1) / 2);
    float *scales = malloc((size_t)((columns + 15) / 16) * sizeof(float));
    uint8_t *zeros = malloc((columns + 15) / 16);
    for (uint32_t k = 0; k < columns; k++) row[k] = random_float();
    printf("repack throughput, %u x %u BF16-style source rows\n", rows, columns);
    printf("  %-8s %10s %12s %12s\n", "group", "seconds", "source MB/s",
           "packed MB/s");
    for (uint32_t group = 16; group <= 64; group *= 2) {
        uint32_t groups = (columns + group - 1) / group;
        double best = 1e9;
        uint64_t saturated = 0;
        for (int rep = 0; rep < 3; rep++) {
            double start = now_seconds();
            for (uint32_t r = 0; r < rows; r++)
                saturated += h3_w4a8_quantize_row(row, columns, group, packed,
                                                  scales, zeros);
            double elapsed = now_seconds() - start;
            if (elapsed < best) best = elapsed;
        }
        double source_mb = (double)rows * columns * 4.0 / (1024.0 * 1024.0);
        double packed_mb = (double)rows *
            (((double)(columns + 1) / 2.0) + (double)groups * 5.0) /
            (1024.0 * 1024.0);
        printf("  %-8u %10.4f %12.1f %12.1f  (sat %llu)\n", group, best,
               source_mb / best, packed_mb / best,
               (unsigned long long)saturated);
    }
    free(row); free(packed); free(scales); free(zeros);
}

static void bench_matmul(uint32_t activations, uint32_t output_dim,
                         uint32_t input_dim, uint32_t group) {
    h3_w4a8_tensor weights;
    build_matrix(&weights, output_dim, input_dim, group);
    float *x = malloc((size_t)activations * input_dim * sizeof(float));
    int8_t *a8 = malloc((size_t)activations * input_dim);
    float *a_scale = malloc((size_t)activations * sizeof(float));
    float *y = malloc((size_t)activations * output_dim * sizeof(float));
    for (uint32_t m = 0; m < activations; m++) {
        for (uint32_t k = 0; k < input_dim; k++)
            x[(size_t)m * input_dim + k] = random_float();
        h3_w4a8_quantize_activation(x + (size_t)m * input_dim, input_dim,
                                   a8 + (size_t)m * input_dim, &a_scale[m]);
    }
    double best = 1e9;
    for (int rep = 0; rep < 3; rep++) {
        double start = now_seconds();
        h3_w4a8_matmul_ref(&weights.matrix, a8, a_scale, activations, y,
                           output_dim);
        double elapsed = now_seconds() - start;
        if (elapsed < best) best = elapsed;
    }
    double gflop = 2.0 * (double)activations * output_dim * input_dim / 1e9;
    uint64_t packed_bytes =
        (uint64_t)output_dim * ((input_dim + 1) / 2) +
        (uint64_t)output_dim * weights.matrix.groups * 5u;
    printf("  M=%-3u N=%-6u K=%-5u G=%-2u  %8.4f s  %7.3f GFLOP/s  "
           "packed %6.2f MiB (%.2f bits/weight)  y0=%.4f\n",
           activations, output_dim, input_dim, group, best, gflop / best,
           (double)packed_bytes / (1024.0 * 1024.0),
           8.0 * (double)packed_bytes /
               ((double)output_dim * input_dim),
           (double)y[0]);
    free(x); free(a8); free(a_scale); free(y);
    free_matrix(&weights);
}

int main(void) {
    bench_repack();
    printf("fused W4A8 reference matmul\n");
    bench_matmul(1, 3584, 5376, 32);
    bench_matmul(4, 3584, 5376, 32);
    bench_matmul(4, 3584, 5376, 16);
    bench_matmul(4, 3584, 5376, 64);
    bench_matmul(8, 1024, 2048, 32);
    printf("NOTE: Android CPU (portable C, single thread), not Mac Metal.\n");
    return 0;
}
