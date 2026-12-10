/* Spark R04-C: W4A8 integration skeleton for the H3 DiT MLP.
 *
 * Weight format (matches the R03-B Metal prototype
 * shaders/spark/h3_linear_w4a8_bf16.metal, with FP32 instead of FP16 scales):
 *   - INT4 nibbles, two per byte, low nibble = even k.
 *   - One fp32 scale and one uint8 zero point per (output row, group of G
 *     consecutive k). G is a power of two, default 32.
 *   - dequant: w[n,k] = ((nibble - zero[n,k/G]) * scale[n,k/G]).
 * Activations are dynamically quantized to INT8 per row (one fp32 scale),
 * matching h3.c's existing activation quantization scheme.
 *
 * The fused reference below never expands a weight matrix: each group of G
 * nibbles is decoded once into a small stack buffer and accumulated in INT32
 * before the fp32 scale is applied.
 */
#ifndef H3_SPARK_W4A8_H
#define H3_SPARK_W4A8_H

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define H3_W4A8_DEFAULT_GROUP 32u
#define H3_W4A8_MAX_GROUP 128u
#define H3_W4A8_NAME_MAX 128u
#define H3_W4A8_ALIGNMENT 256u
#define H3_W4A8_VERSION 1u
#define H3_W4A8_HEADER_BYTES 16u
#define H3_W4A8_ENTRY_BYTES 200u

typedef struct {
    uint32_t rows;       /* output rows N */
    uint32_t columns;    /* input columns K */
    uint32_t group_size; /* G */
    uint32_t groups;     /* ceil(K / G) */
    const uint8_t *packed; /* rows * ((columns + 1) / 2) */
    const float *scales;  /* rows * groups */
    const uint8_t *zeros; /* rows * groups */
} h3_w4a8_matrix;

/* Quantize one row of `columns` floats. `packed` receives
 * (columns + 1) / 2 bytes, `scales` and `zeros` receive groups entries.
 * Values must be finite. Returns the number of saturated nibbles. */
uint32_t h3_w4a8_quantize_row(const float *row, uint32_t columns,
                             uint32_t group_size, uint8_t *packed,
                             float *scales, uint8_t *zeros);

/* Expand one row into `out[columns]` floats (test/debug helper only). */
void h3_w4a8_dequant_row(const h3_w4a8_matrix *matrix, uint32_t row,
                        float *out);

/* Symmetric INT8 activation quantization with one fp32 scale per row. */
void h3_w4a8_quantize_activation(const float *x, uint32_t columns, int8_t *q,
                                float *scale);

/* Fused W4A8 matmul reference:
 *   Y[m,n] = activation_scale[m] *
 *            sum_g scale_w[n,g] * (sum_{k in g} a8[m,k] * (q[n,k]-zero[n,g]))
 * `y` is [activation_rows, y_stride] floats. Weights are read once per
 * output row; nothing larger than one group is materialized. */
void h3_w4a8_matmul_ref(const h3_w4a8_matrix *weights, const int8_t *a8,
                        const float *activation_scales, uint32_t
                        activation_rows, float *y, uint32_t y_stride);

/* BF16 conversion helpers shared by the engine hook and the tools. */
float h3_w4a8_bf16_to_float(uint16_t value);
uint16_t h3_w4a8_float_to_bf16(float value);

/* Error statistics for parity tests. */
typedef struct {
    double max_relative;
    double rms_relative;
    double max_absolute;
    uint64_t count;
} h3_w4a8_error;

h3_w4a8_error h3_w4a8_measure_error(const float *got, const float *want,
                                   size_t count);

/* ------------------------------------------------------------------ */
/* Packed container                                                    */
/* ------------------------------------------------------------------ */

typedef struct {
    char name[H3_W4A8_NAME_MAX];
    uint32_t rows;
    uint32_t columns;
    uint32_t group_size;
    uint32_t groups;
    uint64_t packed_offset;
    uint64_t scales_offset;
    uint64_t zeros_offset;
    uint64_t packed_bytes;
    uint64_t scales_bytes;
    uint64_t zeros_bytes;
    uint32_t checksum; /* FNV-1a over packed, scales, zeros */
    uint32_t reserved;
} h3_w4a8_entry;

typedef struct {
    uint32_t count;
    h3_w4a8_entry *entries;
} h3_w4a8_manifest;

uint64_t h3_w4a8_align(uint64_t value);
uint32_t h3_w4a8_checksum(const void *data, size_t size);
/* FNV-1a over packed || scales || zeros, the value stored per entry. */
uint32_t h3_w4a8_tensor_checksum(const void *packed, size_t packed_bytes,
                                const void *scales, size_t scales_bytes,
                                const void *zeros, size_t zeros_bytes);

int h3_w4a8_write_header(FILE *file, const h3_w4a8_manifest *manifest,
                         char *error, size_t error_size);
int h3_w4a8_read_header(FILE *file, h3_w4a8_manifest *manifest, char *error,
                        size_t error_size);
/* Structural checks: alignment, non-overlap, sizes consistent with shapes,
 * all regions inside `file_size`. */
int h3_w4a8_validate_manifest(const h3_w4a8_manifest *manifest,
                             uint64_t file_size, char *error,
                             size_t error_size);
const h3_w4a8_entry *h3_w4a8_find(const h3_w4a8_manifest *manifest,
                                 const char *name);
void h3_w4a8_manifest_free(h3_w4a8_manifest *manifest);

/* Read one tensor's three regions and verify the stored checksum. */
typedef struct {
    uint8_t *packed;
    float *scales;
    uint8_t *zeros;
    h3_w4a8_matrix matrix;
} h3_w4a8_tensor;

int h3_w4a8_tensor_load(FILE *file, const h3_w4a8_entry *entry,
                        h3_w4a8_tensor *tensor, char *error,
                        size_t error_size);
void h3_w4a8_tensor_free(h3_w4a8_tensor *tensor);

/* ------------------------------------------------------------------ */
/* DiT MLP integration                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    h3_w4a8_tensor fc1; /* [2*FFN, HIDDEN] */
    h3_w4a8_tensor fc2; /* [HIDDEN, FFN]  */
} h3_w4a8_mlp;

/* Load `prefix + "fc1.weight"` and `prefix + "fc2.weight"`. */
int h3_w4a8_mlp_load(FILE *file, const h3_w4a8_manifest *manifest,
                    const char *prefix, h3_w4a8_mlp *mlp, char *error,
                    size_t error_size);
void h3_w4a8_mlp_free(h3_w4a8_mlp *mlp);

/* Reference forward on host memory: hidden[rows][hidden_dim] ->
 * out[rows][hidden_dim] with SwiGLU. Allocates temporaries proportional to
 * rows * FFN, never a dequantized weight matrix. */
int h3_w4a8_mlp_forward_ref(const h3_w4a8_mlp *mlp, const float *hidden,
                           uint32_t rows, uint32_t hidden_dim,
                           uint32_t ffn_dim, float *out);

#endif /* H3_SPARK_W4A8_H */
