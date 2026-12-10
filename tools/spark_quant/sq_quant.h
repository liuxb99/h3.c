/* Spark R03-C: shared block-dequant abstraction and fused matmul.
 *
 * One packed-weight layout interface covers MXFP8 (E4M3 + E8M0 scale per 32),
 * INT8 (per-row scale, matching h3.c's per-output-channel scheme), INT4
 * (symmetric 32-element blocks, fp16 scale) and three GGUF block formats
 * (Q8_0, Q4_K, Q6_K, exactly the layouts in llama.cpp ggml-common.h).
 *
 * Every consumer dequantizes ONE block into a small stack buffer at a time.
 * No API in this header ever materializes a full FP16/BF16 copy of a weight
 * matrix; sq_matvec_materialized exists only as an A/B baseline for tests and
 * benchmarks and is named accordingly.
 *
 * Portable C11, no dependencies beyond libm.
 */
#ifndef SQ_QUANT_H
#define SQ_QUANT_H

#include <stddef.h>
#include <stdint.h>

typedef enum {
    /* 32 int8 values per block, one fp32 scale per output row. */
    SQ_FMT_INT8 = 0,
    /* 32 E4M3 values + one E8M0 scale byte per block (OCP MXFP8). */
    SQ_FMT_MXFP8,
    /* 32 signed 4-bit values (low nibble first) + one fp16 scale per block. */
    SQ_FMT_INT4,
    /* GGUF Q8_0: fp16 d + 32 int8, 34 bytes / 32 values. */
    SQ_FMT_GGUF_Q8_0,
    /* GGUF Q4_K: fp16 d/dmin + 12 packed 6-bit scales/mins + 128 nibbles. */
    SQ_FMT_GGUF_Q4_K,
    /* GGUF Q6_K: 128 4-bit lows + 64 2-bit highs + 16 int8 scales + fp16 d. */
    SQ_FMT_GGUF_Q6_K,
    SQ_FMT_COUNT
} sq_format;

/* Largest block any supported format decodes at once (Q4_K / Q6_K). */
#define SQ_MAX_BLOCK_ELEMS 256
/* Output-columns per fused matmul pass (one dequant shared by N accumulators). */
#define SQ_MATMUL_N 4

typedef struct {
    const char *name;
    uint32_t block_elems; /* values per packed block */
    uint32_t block_bytes; /* packed bytes per block */
    int needs_row_scale;  /* scale lives once per row, not inside the block */
} sq_format_info;

const sq_format_info *sq_format_get(sq_format format);

/* Decode one block. `src` must point at block_bytes bytes. `row_scale` is
 * consumed only when the format needs one (INT8); pass 1.0f otherwise.
 * `dst` must hold block_elems floats. */
void sq_dequant_block(sq_format format, const uint8_t *src, float row_scale,
                      float *dst);

typedef struct {
    sq_format format;
    const uint8_t *data;      /* packed blocks, row-major */
    const float *row_scales;  /* rows entries when the format needs them */
    uint64_t rows;
    uint64_t columns;         /* multiple of block_elems */
} sq_matrix;

int sq_matrix_valid(const sq_matrix *matrix);
uint64_t sq_matrix_data_bytes(const sq_matrix *matrix);

/* Locate one weight row: packed pointer and the row scale to feed into
 * sq_dequant_block. */
void sq_matrix_row(const sq_matrix *matrix, uint64_t row,
                   const uint8_t **row_data, float *row_scale);

/* Materialize ONE row as float (used by tests and the A/B baseline). */
void sq_dequant_row(const sq_matrix *matrix, uint64_t row, float *dst);

/* Fused y[r] = sum_k W[r,k] * x[k]. Each weight block is dequantized once into
 * a stack buffer and immediately consumed; peak extra memory is one block. */
void sq_matvec(const sq_matrix *matrix, const float *x, float *y);

/* Fused Y[r,j] = sum_k W[r,k] * X[k,j] for j < n (n <= SQ_MATMUL_N).
 * X has row stride ldx (X[k*ldx + j]), Y has row stride ldy. Each dequantized
 * block feeds n accumulators, so dequant work is amortized over n columns. */
void sq_matmul(const sq_matrix *matrix, const float *x, uint64_t n,
               uint64_t ldx, float *y, uint64_t ldy);

/* A/B baseline only: expand the whole matrix to float, then multiply. */
void sq_matvec_materialized(const sq_matrix *matrix, const float *x, float *y);

/* Scalar decoders, exposed for tests. */
float sq_half_to_float(uint16_t half);
float sq_e4m3_to_float(uint8_t value);
float sq_e8m0_to_float(uint8_t value);

#endif /* SQ_QUANT_H */
