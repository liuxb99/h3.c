/* Spark R04-C: parity tests for the W4A8 block format, fused reference
 * matmul, packed container and MLP skeleton.
 *
 * These are portable C tests: they never touch Metal. They compare the fused
 * INT32-accumulating path against an exact double-precision oracle built from
 * the same quantized values, and report the end-to-end error against a plain
 * float (BF16-style) reference.
 */
#include "../h3_spark_w4a8.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures;
static int g_checks;

#define CHECK(cond)                                                        \
    do {                                                                   \
        g_checks++;                                                        \
        if (!(cond)) {                                                     \
            g_failures++;                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                  \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                               \
    do {                                                                   \
        double va_ = (double)(a), vb_ = (double)(b);                        \
        g_checks++;                                                        \
        if (!(fabs(va_ - vb_) <= (tol) * (1.0 + fabs(vb_)))) {              \
            g_failures++;                                                  \
            fprintf(stderr, "FAIL %s:%d: %s=%.9g != %s=%.9g\n", __FILE__,   \
                    __LINE__, #a, va_, #b, vb_);                            \
        }                                                                  \
    } while (0)

static uint32_t rng_state = 0xC0FFEE01u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

static float random_float(void) {
    return (float)((int)(rng() % 2001) - 1000) / 500.0f;
}

/* Independent nibble reader (the library's own is static). */
static uint8_t nibble(const uint8_t *packed, uint32_t k) {
    return (k & 1u) ? (uint8_t)(packed[k >> 1] >> 4)
                    : (uint8_t)(packed[k >> 1] & 0x0Fu);
}

/* ------------------------------------------------------------------ */
/* Quantize / dequantize                                               */
/* ------------------------------------------------------------------ */

static void check_row_roundtrip(const float *row, uint32_t columns,
                                uint32_t group_size) {
    uint32_t groups = (columns + group_size - 1) / group_size;
    uint8_t *packed = calloc((columns + 1) / 2, 1);
    float *scales = calloc(groups, sizeof(float));
    uint8_t *zeros = calloc(groups, 1);
    float *out = calloc(columns, sizeof(float));
    h3_w4a8_quantize_row(row, columns, group_size, packed, scales, zeros);
    h3_w4a8_matrix matrix = {1, columns, group_size, groups, packed, scales,
                             zeros};
    h3_w4a8_dequant_row(&matrix, 0, out);
    for (uint32_t g = 0; g < groups; g++) {
        uint32_t start = g * group_size;
        uint32_t count = columns - start < group_size ? columns - start
                                                      : group_size;
        for (uint32_t i = 0; i < count; i++) {
            double difference = fabs((double)row[start + i] -
                                     (double)out[start + i]);
            /* Rounding to a 4-bit level: at most half a step, with a
             * small allowance for the fp32 scale itself. */
            CHECK(difference <= (double)scales[g] * 0.51 + 1e-30);
        }
        CHECK(scales[g] >= 0.0f);
        CHECK(isfinite(scales[g]));
    }
    free(packed);
    free(scales);
    free(zeros);
    free(out);
}

static void test_quantize_roundtrip(void) {
    uint32_t group_sizes[] = {16, 32, 64};
    uint32_t column_counts[] = {32, 37, 45, 64, 100, 256};
    for (unsigned g = 0; g < sizeof(group_sizes) / sizeof(*group_sizes); g++) {
        for (unsigned c = 0; c < sizeof(column_counts) / sizeof(*column_counts);
             c++) {
            uint32_t columns = column_counts[c];
            float *row = malloc((size_t)columns * sizeof(float));
            for (uint32_t i = 0; i < columns; i++) row[i] = random_float();
            check_row_roundtrip(row, columns, group_sizes[g]);
            free(row);
        }
    }
}

static void test_scale_extremes(void) {
    uint32_t columns = 64;
    float *row = malloc((size_t)columns * sizeof(float));
    /* Huge dynamic range in one row. */
    for (uint32_t i = 0; i < columns; i++)
        row[i] = (i & 1u) ? 1e30f : -1e30f;
    check_row_roundtrip(row, columns, 32);
    /* Denormal range. */
    for (uint32_t i = 0; i < columns; i++)
        row[i] = (i & 1u) ? 1e-30f : -1e-30f;
    check_row_roundtrip(row, columns, 32);
    /* Constant positive, constant negative and all-zero rows must be exact. */
    for (uint32_t i = 0; i < columns; i++) row[i] = 3.25f;
    check_row_roundtrip(row, columns, 32);
    for (uint32_t i = 0; i < columns; i++) row[i] = -0.125f;
    check_row_roundtrip(row, columns, 32);
    for (uint32_t i = 0; i < columns; i++) row[i] = 0.0f;
    check_row_roundtrip(row, columns, 32);
    {
        uint8_t packed[32] = {0};
        float scales[2] = {0};
        uint8_t zeros[2] = {0};
        float out[64];
        h3_w4a8_quantize_row(row, 64, 32, packed, scales, zeros);
        h3_w4a8_matrix matrix = {1, 64, 32, 2, packed, scales, zeros};
        h3_w4a8_dequant_row(&matrix, 0, out);
        for (int i = 0; i < 64; i++) CHECK(out[i] == 0.0f);
        CHECK(scales[0] == 0.0f && scales[1] == 0.0f);
    }
    free(row);
}

static void test_activation_quantization(void) {
    uint32_t columns = 100;
    float *x = malloc((size_t)columns * sizeof(float));
    int8_t *q = malloc(columns);
    for (uint32_t i = 0; i < columns; i++)
        x[i] = random_float() * (i == 7 ? 1000.0f : 1.0f);
    float scale;
    h3_w4a8_quantize_activation(x, columns, q, &scale);
    CHECK(scale > 0.0f);
    for (uint32_t i = 0; i < columns; i++) {
        CHECK(q[i] >= -127 && q[i] <= 127);
        CHECK(fabs((double)x[i] - (double)q[i] * scale) <= scale * 0.51);
    }
    for (uint32_t i = 0; i < columns; i++) x[i] = 0.0f;
    h3_w4a8_quantize_activation(x, columns, q, &scale);
    CHECK(scale == 0.0f);
    for (uint32_t i = 0; i < columns; i++) CHECK(q[i] == 0);
    free(x);
    free(q);
}

/* ------------------------------------------------------------------ */
/* Fused matmul parity                                                 */
/* ------------------------------------------------------------------ */

/* Exact double oracle: dequantize every weight, multiply by the dequantized
 * INT8 activations. Same quantized operands, no float accumulation. */
static void oracle_matmul(const h3_w4a8_matrix *w, const int8_t *a8,
                          const float *a_scale, uint32_t rows, double *y) {
    for (uint32_t n = 0; n < w->rows; n++) {
        for (uint32_t m = 0; m < rows; m++) {
            double sum = 0.0;
            for (uint32_t k = 0; k < w->columns; k++) {
                uint32_t g = k / w->group_size;
                double weight = ((double)nibble(
                                     w->packed + (size_t)n * ((w->columns + 1) / 2), k) -
                                 (double)w->zeros[(size_t)n * w->groups + g]) *
                                (double)w->scales[(size_t)n * w->groups + g];
                sum += weight * (double)a8[(size_t)m * w->columns + k];
            }
            y[(size_t)m * w->rows + n] = sum * (double)a_scale[m];
        }
    }
}

/* Plain float reference (the "BF16 path" analogue) over the unquantized
 * weights and activations, to report the end-to-end W4A8 error. */
static void float_reference(const float *weights, const float *x,
                            uint32_t rows, uint32_t output_dim,
                            uint32_t input_dim, float *y) {
    for (uint32_t m = 0; m < rows; m++)
        for (uint32_t n = 0; n < output_dim; n++) {
            double sum = 0.0;
            for (uint32_t k = 0; k < input_dim; k++)
                sum += (double)weights[(size_t)n * input_dim + k] *
                       (double)x[(size_t)m * input_dim + k];
            y[(size_t)m * output_dim + n] = (float)sum;
        }
}

static void test_matmul_parity(uint32_t rows, uint32_t input_dim,
                               uint32_t output_dim, uint32_t group_size,
                               int extreme_scales) {
    h3_w4a8_matrix w;
    w.rows = output_dim;
    w.columns = input_dim;
    w.group_size = group_size;
    w.groups = (input_dim + group_size - 1) / group_size;
    uint8_t *packed = calloc((size_t)output_dim * ((input_dim + 1) / 2), 1);
    float *scales = calloc((size_t)output_dim * w.groups, sizeof(float));
    uint8_t *zeros = calloc((size_t)output_dim * w.groups, 1);
    float *weights = malloc((size_t)output_dim * input_dim * sizeof(float));
    float *row = malloc((size_t)input_dim * sizeof(float));
    for (uint32_t n = 0; n < output_dim; n++) {
        for (uint32_t k = 0; k < input_dim; k++) {
            float value = random_float();
            if (extreme_scales && (n % 7) == 0) value *= 1e20f;
            if (extreme_scales && (n % 11) == 0) value *= 1e-20f;
            if (extreme_scales && (n % 13) == 0) value = 0.0f;
            row[k] = value;
            weights[(size_t)n * input_dim + k] = value;
        }
        h3_w4a8_quantize_row(row, input_dim, group_size,
                             packed + (size_t)n * ((input_dim + 1) / 2),
                             scales + (size_t)n * w.groups,
                             zeros + (size_t)n * w.groups);
    }
    w.packed = packed;
    w.scales = scales;
    w.zeros = zeros;

    float *x = malloc((size_t)rows * input_dim * sizeof(float));
    int8_t *a8 = malloc((size_t)rows * input_dim);
    float *a_scale = malloc((size_t)rows * sizeof(float));
    for (uint32_t m = 0; m < rows; m++) {
        for (uint32_t k = 0; k < input_dim; k++)
            x[(size_t)m * input_dim + k] = random_float();
        h3_w4a8_quantize_activation(x + (size_t)m * input_dim, input_dim,
                                   a8 + (size_t)m * input_dim, &a_scale[m]);
    }
    float *fused = malloc((size_t)rows * output_dim * sizeof(float));
    h3_w4a8_matmul_ref(&w, a8, a_scale, rows, fused, output_dim);
    double *oracle = malloc((size_t)rows * output_dim * sizeof(double));
    oracle_matmul(&w, a8, a_scale, rows, oracle);
    for (size_t i = 0; i < (size_t)rows * output_dim; i++)
        CHECK_NEAR(fused[i], oracle[i], 2e-6);

    /* End-to-end error against the float reference on the same inputs. */
    float *reference = malloc((size_t)rows * output_dim * sizeof(float));
    float_reference(weights, x, rows, output_dim, input_dim, reference);
    h3_w4a8_error error =
        h3_w4a8_measure_error(fused, reference, (size_t)rows * output_dim);
    double squared = 0.0;
    for (size_t i = 0; i < (size_t)rows * output_dim; i++)
        squared += (double)reference[i] * (double)reference[i];
    double reference_rms = sqrt(squared / ((double)rows * output_dim));
    /* W4 plus INT8 activations: single-digit RMS percent is expected. The
     * max relative error is unbounded near zero outputs, so the absolute
     * error is judged against the output RMS instead. */
    CHECK(error.rms_relative < 0.15);
    CHECK(error.max_absolute <= reference_rms);
    printf("  parity %ux%ux%u G%u%s: rms %.4f maxrel %.3f maxabs %.4g\n",
           rows, output_dim, input_dim, group_size,
           extreme_scales ? " (extremes)" : "", error.rms_relative,
           error.max_relative, error.max_absolute);

    free(packed); free(scales); free(zeros); free(weights); free(row);
    free(x); free(a8); free(a_scale); free(fused); free(oracle); free(reference);
}

static void test_matmul_parity_suite(void) {
    test_matmul_parity(3, 45, 7, 16, 0);   /* block tail, odd K */
    test_matmul_parity(5, 64, 9, 32, 0);   /* aligned */
    test_matmul_parity(2, 100, 6, 64, 0);  /* tail group */
    test_matmul_parity(4, 128, 8, 32, 1);  /* scale extremes, zero rows */
    test_matmul_parity(1, 256, 5, 32, 0);  /* single activation row */
}

/* ------------------------------------------------------------------ */
/* Container                                                           */
/* ------------------------------------------------------------------ */

static void fill_tensor_payload(h3_w4a8_tensor *tensor,
                                const h3_w4a8_entry *entry) {
    for (uint64_t i = 0; i < entry->packed_bytes; i++)
        tensor->packed[i] = (uint8_t)rng();
    for (uint64_t i = 0; i < entry->scales_bytes / sizeof(float); i++)
        ((float *)tensor->scales)[i] = random_float();
    for (uint64_t i = 0; i < entry->zeros_bytes; i++)
        tensor->zeros[i] = (uint8_t)(rng() % 16u);
}

static void test_container(void) {
    h3_w4a8_manifest manifest;
    manifest.count = 2;
    manifest.entries = calloc(2, sizeof(h3_w4a8_entry));
    h3_w4a8_entry *a = &manifest.entries[0];
    h3_w4a8_entry *b = &manifest.entries[1];
    snprintf(a->name, sizeof(a->name), "blocks.0.mlp.fc1.weight");
    a->rows = 8; a->columns = 45; a->group_size = 16;
    a->groups = 3; a->packed_bytes = 8 * 23; a->scales_bytes = 8 * 3 * 4;
    a->zeros_bytes = 8 * 3;
    snprintf(b->name, sizeof(b->name), "blocks.0.mlp.fc2.weight");
    b->rows = 3; b->columns = 64; b->group_size = 32;
    b->groups = 2; b->packed_bytes = 3 * 32; b->scales_bytes = 3 * 2 * 4;
    b->zeros_bytes = 3 * 2;
    uint64_t cursor = h3_w4a8_align(16 + 2 * H3_W4A8_ENTRY_BYTES);
    for (int i = 0; i < 2; i++) {
        h3_w4a8_entry *e = &manifest.entries[i];
        e->packed_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->packed_bytes);
        e->scales_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->scales_bytes);
        e->zeros_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->zeros_bytes);
    }
    h3_w4a8_tensor *payload = calloc(2, sizeof(h3_w4a8_tensor));
    for (int i = 0; i < 2; i++) {
        h3_w4a8_entry *e = &manifest.entries[i];
        payload[i].packed = malloc((size_t)e->packed_bytes);
        payload[i].scales = malloc((size_t)e->scales_bytes);
        payload[i].zeros = malloc((size_t)e->zeros_bytes);
        fill_tensor_payload(&payload[i], e);
        e->checksum = h3_w4a8_tensor_checksum(
            payload[i].packed, (size_t)e->packed_bytes, payload[i].scales,
            (size_t)e->scales_bytes, payload[i].zeros, (size_t)e->zeros_bytes);
    }

    FILE *file = tmpfile();
    CHECK(file != NULL);
    char error[256];
    CHECK(h3_w4a8_write_header(file, &manifest, error, sizeof(error)));
    for (int i = 0; i < 2; i++) {
        h3_w4a8_entry *e = &manifest.entries[i];
        CHECK(fseek(file, (long)e->packed_offset, SEEK_SET) == 0);
        CHECK(fwrite(payload[i].packed, 1, (size_t)e->packed_bytes, file) ==
              (size_t)e->packed_bytes);
        CHECK(fseek(file, (long)e->scales_offset, SEEK_SET) == 0);
        CHECK(fwrite(payload[i].scales, 1, (size_t)e->scales_bytes, file) ==
              (size_t)e->scales_bytes);
        CHECK(fseek(file, (long)e->zeros_offset, SEEK_SET) == 0);
        CHECK(fwrite(payload[i].zeros, 1, (size_t)e->zeros_bytes, file) ==
              (size_t)e->zeros_bytes);
    }
    CHECK(fflush(file) == 0);

    h3_w4a8_manifest read_manifest;
    CHECK(fseek(file, 0, SEEK_SET) == 0);
    CHECK(h3_w4a8_read_header(file, &read_manifest, error, sizeof(error)));
    CHECK(read_manifest.count == 2);
    fflush(file);
    CHECK(h3_w4a8_validate_manifest(&read_manifest, cursor, error,
                                   sizeof(error)));
    CHECK(strcmp(read_manifest.entries[0].name, a->name) == 0);
    CHECK(read_manifest.entries[0].checksum == a->checksum);

    h3_w4a8_tensor loaded;
    CHECK(h3_w4a8_tensor_load(file, &read_manifest.entries[0], &loaded, error,
                              sizeof(error)));
    CHECK(memcmp(loaded.packed, payload[0].packed, (size_t)a->packed_bytes) ==
          0);
    CHECK(loaded.matrix.rows == a->rows && loaded.matrix.columns == a->columns);
    h3_w4a8_tensor_free(&loaded);

    /* Corrupt one payload byte: the checksum must catch it. */
    CHECK(fseek(file, (long)a->packed_offset + 3, SEEK_SET) == 0);
    fputc(0x5A ^ (int)payload[0].packed[3], file);
    CHECK(fflush(file) == 0);
    CHECK(!h3_w4a8_tensor_load(file, &read_manifest.entries[0], &loaded,
                               error, sizeof(error)));
    /* Corrupt a manifest field: structural validation must catch it. */
    read_manifest.entries[1].groups++;
    CHECK(!h3_w4a8_validate_manifest(&read_manifest, cursor, error,
                                    sizeof(error)));

    h3_w4a8_manifest_free(&read_manifest);
    fclose(file);
    for (int i = 0; i < 2; i++) {
        free(payload[i].packed);
        free(payload[i].scales);
        free(payload[i].zeros);
    }
    free(payload);
    h3_w4a8_manifest_free(&manifest);
}

/* ------------------------------------------------------------------ */
/* MLP skeleton                                                        */
/* ------------------------------------------------------------------ */

static void build_mlp(h3_w4a8_mlp *mlp, uint32_t hidden, uint32_t ffn,
                      uint32_t group) {
    memset(mlp, 0, sizeof(*mlp));
    h3_w4a8_tensor *tensors[2] = {&mlp->fc1, &mlp->fc2};
    uint32_t rows[2] = {2 * ffn, hidden};
    uint32_t columns[2] = {hidden, ffn};
    for (int t = 0; t < 2; t++) {
        h3_w4a8_tensor *tensor = tensors[t];
        uint32_t groups = (columns[t] + group - 1) / group;
        tensor->packed = calloc((size_t)rows[t] * ((columns[t] + 1) / 2), 1);
        tensor->scales = calloc((size_t)rows[t] * groups, sizeof(float));
        tensor->zeros = calloc((size_t)rows[t] * groups, 1);
        tensor->matrix.rows = rows[t];
        tensor->matrix.columns = columns[t];
        tensor->matrix.group_size = group;
        tensor->matrix.groups = groups;
        tensor->matrix.packed = tensor->packed;
        tensor->matrix.scales = tensor->scales;
        tensor->matrix.zeros = tensor->zeros;
        float *row = malloc((size_t)columns[t] * sizeof(float));
        for (uint32_t r = 0; r < rows[t]; r++) {
            for (uint32_t k = 0; k < columns[t]; k++) row[k] = random_float();
            h3_w4a8_quantize_row(row, columns[t], group,
                                 tensor->packed + (size_t)r * ((columns[t] + 1) / 2),
                                 tensor->scales + (size_t)r * groups,
                                 tensor->zeros + (size_t)r * groups);
        }
        free(row);
    }
}

static void test_mlp_forward(void) {
    const uint32_t hidden = 32, ffn = 48, group = 16, rows = 3;
    h3_w4a8_mlp mlp;
    build_mlp(&mlp, hidden, ffn, group);
    float *x = malloc((size_t)rows * hidden * sizeof(float));
    for (uint32_t i = 0; i < rows * hidden; i++) x[i] = random_float();
    float *out = malloc((size_t)rows * hidden * sizeof(float));
    CHECK(h3_w4a8_mlp_forward_ref(&mlp, x, rows, hidden, ffn, out));

    /* Double-precision reference built from the dequantized weights and the
     * same INT8 activation quantization. */
    double *fc1 = malloc((size_t)rows * 2 * ffn * sizeof(double));
    double *activated = malloc((size_t)rows * ffn * sizeof(double));
    float *activated_f = malloc((size_t)rows * ffn * sizeof(float));
    double *want = malloc((size_t)rows * hidden * sizeof(double));
    float *row_w = malloc((size_t)hidden * sizeof(float));
    float *row_a = malloc((size_t)ffn * sizeof(float));
    int8_t *a8 = malloc((size_t)rows * (hidden > ffn ? hidden : ffn));
    float *scale = malloc((size_t)rows * sizeof(float));
    for (uint32_t r = 0; r < 2 * ffn; r++) {
        h3_w4a8_dequant_row(&mlp.fc1.matrix, r, row_w);
        for (uint32_t m = 0; m < rows; m++) {
            h3_w4a8_quantize_activation(x + (size_t)m * hidden, hidden,
                                       a8 + (size_t)m * hidden, &scale[m]);
            double sum = 0.0;
            for (uint32_t k = 0; k < hidden; k++)
                sum += (double)row_w[k] *
                       (double)a8[(size_t)m * hidden + k] * scale[m];
            fc1[(size_t)m * 2 * ffn + r] = sum;
        }
    }
    for (uint32_t m = 0; m < rows; m++) {
        for (uint32_t i = 0; i < ffn; i++) {
            double gate = fc1[(size_t)m * 2 * ffn + i];
            double up = fc1[(size_t)m * 2 * ffn + ffn + i];
            activated[(size_t)m * ffn + i] = gate / (1.0 + exp(-gate)) * up;
            activated_f[(size_t)m * ffn + i] =
                (float)activated[(size_t)m * ffn + i];
        }
        h3_w4a8_quantize_activation(activated_f + (size_t)m * ffn, ffn,
                                   a8 + (size_t)m * ffn, &scale[m]);
    }
    for (uint32_t n = 0; n < hidden; n++) {
        h3_w4a8_dequant_row(&mlp.fc2.matrix, n, row_a);
        for (uint32_t m = 0; m < rows; m++) {
            double sum = 0.0;
            for (uint32_t k = 0; k < ffn; k++)
                sum += (double)row_a[k] *
                       (double)a8[(size_t)m * ffn + k] * scale[m];
            want[(size_t)m * hidden + n] = sum;
        }
    }
    for (uint32_t i = 0; i < rows * hidden; i++)
        CHECK_NEAR(out[i], want[i], 2e-5);
    free(x); free(out); free(fc1); free(activated); free(want);
    free(row_w); free(row_a); free(a8); free(scale); free(activated_f);
    h3_w4a8_mlp_free(&mlp);
}

int main(void) {
    test_quantize_roundtrip();
    test_scale_extremes();
    test_activation_quantization();
    test_matmul_parity_suite();
    test_container();
    test_mlp_forward();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
