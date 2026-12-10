/* CPU reference for shaders/spark/h3_linear_w4a8_bf16.metal. */
#ifndef H3_DEQUANT_REF_H
#define H3_DEQUANT_REF_H

#include <stdint.h>

/* Blocking constants must match the shader's #defines. */
#define H3_GEMM_REF_BM 64
#define H3_GEMM_REF_BN 64
#define H3_GEMM_REF_BK 32

typedef struct {
    int rows;        /* M */
    int input_dim;   /* K */
    int output_dim;  /* N */
    int group_size;  /* G */
    int groups;      /* ceil(K / G) */
    int has_bias;
} gemm_ref_config;

/* Expand packed INT4 weights [N, K/2] with group scales/zeros into [N, K]. */
void dequant_w4_ref(const uint8_t *packed, const float *scales,
                    const uint8_t *zeros, int output_dim, int input_dim,
                    int group_size, int groups, float *out);

/* Tiled implementation mirroring the shader: half-rounded MMA operands,
 * threadgroup-sized tiles, float accumulation. */
void linear_w4a8_ref(const float *a, const uint8_t *packed, const float *scales,
                     const uint8_t *zeros, const float *bias, float *c,
                     const gemm_ref_config *config);

/* Exact double-precision oracle with no MMA operand rounding. */
void linear_w4a8_oracle(const float *a, const uint8_t *packed,
                        const float *scales, const uint8_t *zeros,
                        const float *bias, float *c,
                        const gemm_ref_config *config);

#endif
