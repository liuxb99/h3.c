#include "dequant_ref.h"
#include "proto_common.h"

#include <stdlib.h>
#include <string.h>

/* The shader's MMA operand is `half`. Mirror that rounding when the compiler
 * has IEEE binary16 (GCC and Clang on AArch64 both do); otherwise fall back to
 * the unrounded value and say so in the test output. */
#if defined(__FLT16_MANT_DIG__)
static inline float half_round(float value) { return (float)(_Float16)value; }
#else
static inline float half_round(float value) { return value; }
#endif

static inline float unpack_nibble(uint8_t byte, int k) {
    return (k & 1) ? (float)(byte >> 4) : (float)(byte & 0x0f);
}

void dequant_w4_ref(const uint8_t *packed, const float *scales,
                    const uint8_t *zeros, int output_dim, int input_dim,
                    int group_size, int groups, float *out) {
    for (int n = 0; n < output_dim; n++) {
        for (int k = 0; k < input_dim; k++) {
            float quantised = unpack_nibble(packed[n * (input_dim / 2) + (k >> 1)], k);
            int group = k / group_size;
            if (group >= groups) group = groups - 1;
            float zero = (float)zeros[n * groups + group];
            float scale = scales[n * groups + group];
            out[(size_t)n * input_dim + k] = (quantised - zero) * scale;
        }
    }
}

void linear_w4a8_ref(const float *a, const uint8_t *packed, const float *scales,
                     const uint8_t *zeros, const float *bias, float *c,
                     const gemm_ref_config *config) {
    const int rows = config->rows;
    const int input_dim = config->input_dim;
    const int output_dim = config->output_dim;
    const int group_size = config->group_size;
    const int groups = config->groups;

    float *a_tile = malloc(sizeof(float) * H3_GEMM_REF_BM * H3_GEMM_REF_BK);
    float *b_tile = malloc(sizeof(float) * H3_GEMM_REF_BK * H3_GEMM_REF_BN);
    float *c_tile = malloc(sizeof(float) * H3_GEMM_REF_BM * H3_GEMM_REF_BN);
    if (!a_tile || !b_tile || !c_tile) abort();

    for (int m0 = 0; m0 < rows; m0 += H3_GEMM_REF_BM) {
        for (int n0 = 0; n0 < output_dim; n0 += H3_GEMM_REF_BN) {
            memset(c_tile, 0, sizeof(float) * H3_GEMM_REF_BM * H3_GEMM_REF_BN);
            for (int k0 = 0; k0 < input_dim; k0 += H3_GEMM_REF_BK) {
                for (int index = 0; index < H3_GEMM_REF_BM * H3_GEMM_REF_BK;
                     index++) {
                    int m = index / H3_GEMM_REF_BK;
                    int kk = index % H3_GEMM_REF_BK;
                    int row = m0 + m;
                    int column = k0 + kk;
                    a_tile[index] = (row < rows && column < input_dim) ?
                        half_round(a[(size_t)row * input_dim + column]) : 0.0f;
                }
                for (int index = 0; index < H3_GEMM_REF_BK * H3_GEMM_REF_BN;
                     index++) {
                    int kk = index / H3_GEMM_REF_BN;
                    int n = index % H3_GEMM_REF_BN;
                    int column = k0 + kk;
                    int out_row = n0 + n;
                    float value = 0.0f;
                    if (out_row < output_dim && column < input_dim) {
                        uint8_t byte =
                            packed[(size_t)out_row * (input_dim / 2) + (column >> 1)];
                        float quantised = unpack_nibble(byte, column);
                        int group = column / group_size;
                        if (group >= groups) group = groups - 1;
                        float zero = (float)zeros[(size_t)out_row * groups + group];
                        float scale = scales[(size_t)out_row * groups + group];
                        value = (quantised - zero) * scale;
                    }
                    b_tile[(size_t)kk * H3_GEMM_REF_BN + n] = half_round(value);
                }
                for (int m = 0; m < H3_GEMM_REF_BM; m++) {
                    for (int n = 0; n < H3_GEMM_REF_BN; n++) {
                        float sum = 0.0f;
                        for (int kk = 0; kk < H3_GEMM_REF_BK; kk++)
                            sum += a_tile[m * H3_GEMM_REF_BK + kk] *
                                   b_tile[(size_t)kk * H3_GEMM_REF_BN + n];
                        c_tile[m * H3_GEMM_REF_BN + n] += sum;
                    }
                }
            }
            for (int m = 0; m < H3_GEMM_REF_BM; m++) {
                for (int n = 0; n < H3_GEMM_REF_BN; n++) {
                    int row = m0 + m;
                    int column = n0 + n;
                    if (row >= rows || column >= output_dim) continue;
                    float value = c_tile[m * H3_GEMM_REF_BN + n];
                    if (config->has_bias) value += bias[column];
                    c[(size_t)row * output_dim + column] = value;
                }
            }
        }
    }
    free(a_tile);
    free(b_tile);
    free(c_tile);
}

void linear_w4a8_oracle(const float *a, const uint8_t *packed,
                        const float *scales, const uint8_t *zeros,
                        const float *bias, float *c,
                        const gemm_ref_config *config) {
    const int rows = config->rows;
    const int input_dim = config->input_dim;
    const int output_dim = config->output_dim;
    const int group_size = config->group_size;
    const int groups = config->groups;

    float *weights = malloc(sizeof(float) * (size_t)output_dim * input_dim);
    if (!weights) abort();
    dequant_w4_ref(packed, scales, zeros, output_dim, input_dim, group_size,
                   groups, weights);
    for (int row = 0; row < rows; row++) {
        for (int column = 0; column < output_dim; column++) {
            double sum = 0.0;
            for (int k = 0; k < input_dim; k++)
                sum += (double)a[(size_t)row * input_dim + k] *
                       (double)weights[(size_t)column * input_dim + k];
            if (config->has_bias) sum += (double)bias[column];
            c[(size_t)row * output_dim + column] = (float)sum;
        }
    }
    free(weights);
}
