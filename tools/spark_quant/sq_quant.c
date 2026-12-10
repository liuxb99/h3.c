/* Spark R03-C: portable block dequantizers.
 *
 * GGUF layouts follow llama.cpp ggml-common.h at commit
 * 40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3 (ggml/src/ggml-common.h):
 *   block_q8_0 : ggml_half d; int8_t qs[32];                      34 B / 32
 *   block_q4_K : union {d,dmin}; uint8_t scales[12]; qs[128];    144 B / 256
 *   block_q6_K : uint8_t ql[128]; qh[64]; int8_t scales[16]; d;  210 B / 256
 * The dequant arithmetic mirrors llama.cpp's dequantize_row_q8_0,
 * dequantize_row_q4_K and dequantize_row_q6_K (ggml/src/ggml-quants.c).
 */
#include "sq_quant.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const sq_format_info g_formats[SQ_FMT_COUNT] = {
    [SQ_FMT_INT8] = {"int8-row", 32, 32, 1},
    [SQ_FMT_MXFP8] = {"mxfp8", 32, 33, 0},
    [SQ_FMT_INT4] = {"int4", 32, 18, 0},
    [SQ_FMT_GGUF_Q8_0] = {"gguf-q8_0", 32, 34, 0},
    [SQ_FMT_GGUF_Q4_K] = {"gguf-q4_k", 256, 144, 0},
    [SQ_FMT_GGUF_Q6_K] = {"gguf-q6_k", 256, 210, 0},
};

const sq_format_info *sq_format_get(sq_format format) {
    if (format < 0 || format >= SQ_FMT_COUNT) return NULL;
    return &g_formats[format];
}

float sq_half_to_float(uint16_t half) {
    uint32_t sign = (uint32_t)(half >> 15) & 1u;
    uint32_t exponent = (uint32_t)(half >> 10) & 0x1Fu;
    uint32_t mantissa = (uint32_t)half & 0x3FFu;
    float value;
    if (exponent == 0) {
        value = ldexpf((float)mantissa, -24);
    } else if (exponent == 31) {
        value = mantissa ? NAN : INFINITY;
    } else {
        value = ldexpf(1.0f + (float)mantissa / 1024.0f, (int)exponent - 15);
    }
    return sign ? -value : value;
}

/* 2^exponent for exponent in [-149, 127], exact. */
static float pow2i(int exponent) {
    union { uint32_t bits; float value; } v;
    if (exponent >= -126) {
        v.bits = (uint32_t)(exponent + 127) << 23;
    } else {
        v.bits = 1u << (exponent + 149); /* subnormal */
    }
    return v.value;
}

/* OCP FP8 E4M3 (bias 7, finite range, 0x7F/0xFF are NaN). */
float sq_e4m3_to_float(uint8_t value) {
    uint32_t sign = (uint32_t)(value >> 7) & 1u;
    uint32_t exponent = (uint32_t)(value >> 3) & 0xFu;
    uint32_t mantissa = (uint32_t)value & 0x7u;
    union { uint32_t bits; float value; } v;
    if (exponent == 0) {
        float result = (float)mantissa * 0x1p-9f;
        return sign ? -result : result;
    }
    if (exponent == 15 && mantissa == 7) return NAN;
    v.bits = (sign << 31) | ((exponent - 7 + 127) << 23) | (mantissa << 20);
    return v.value;
}

/* OCP E8M0: power-of-two scale, 0xFF is NaN. */
float sq_e8m0_to_float(uint8_t value) {
    if (value == 0xFF) return NAN;
    return pow2i((int)value - 127);
}

/* Mirrors get_scale_min_k4() from llama.cpp ggml-quants.c. */
static void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void sq_dequant_block(sq_format format, const uint8_t *src, float row_scale,
                      float *dst) {
    switch (format) {
    case SQ_FMT_INT8:
        for (uint32_t i = 0; i < 32; i++)
            dst[i] = (float)(int8_t)src[i] * row_scale;
        break;
    case SQ_FMT_MXFP8: {
        float scale = sq_e8m0_to_float(src[0]);
        for (uint32_t i = 0; i < 32; i++)
            dst[i] = sq_e4m3_to_float(src[1 + i]) * scale;
        break;
    }
    case SQ_FMT_INT4: {
        float scale = sq_half_to_float((uint16_t)(src[0] | ((uint16_t)src[1] << 8)));
        for (uint32_t i = 0; i < 16; i++) {
            int lo = src[2 + i] & 0xF;
            int hi = src[2 + i] >> 4;
            lo = (lo ^ 8) - 8; /* sign-extend 4 bits */
            hi = (hi ^ 8) - 8;
            dst[2 * i] = (float)lo * scale;
            dst[2 * i + 1] = (float)hi * scale;
        }
        break;
    }
    case SQ_FMT_GGUF_Q8_0: {
        float d = sq_half_to_float((uint16_t)(src[0] | ((uint16_t)src[1] << 8)));
        for (uint32_t i = 0; i < 32; i++)
            dst[i] = (float)(int8_t)src[2 + i] * d;
        break;
    }
    case SQ_FMT_GGUF_Q4_K: {
        float d = sq_half_to_float((uint16_t)(src[0] | ((uint16_t)src[1] << 8)));
        float dmin =
            sq_half_to_float((uint16_t)(src[2] | ((uint16_t)src[3] << 8)));
        const uint8_t *scales = src + 4;
        const uint8_t *q = src + 16;
        int is = 0;
        uint32_t out = 0;
        uint8_t sc, m;
        for (int j = 0; j < 256; j += 64) {
            scale_min_k4(is + 0, scales, &sc, &m);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)m;
            scale_min_k4(is + 1, scales, &sc, &m);
            float d2 = d * (float)sc;
            float m2 = dmin * (float)m;
            for (int l = 0; l < 32; ++l) dst[out++] = d1 * (float)(q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) dst[out++] = d2 * (float)(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
        break;
    }
    case SQ_FMT_GGUF_Q6_K: {
        float d = sq_half_to_float((uint16_t)(src[208] | ((uint16_t)src[209] << 8)));
        const uint8_t *ql = src;
        const uint8_t *qh = src + 128;
        const int8_t *sc = (const int8_t *)(src + 192);
        uint32_t out = 0;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int q1 = (int)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                dst[out + l + 0] = d * (float)sc[is + 0] * (float)q1;
                dst[out + l + 32] = d * (float)sc[is + 2] * (float)q2;
                dst[out + l + 64] = d * (float)sc[is + 4] * (float)q3;
                dst[out + l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            out += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        break;
    }
    default:
        break;
    }
}

int sq_matrix_valid(const sq_matrix *matrix) {
    const sq_format_info *info;
    if (!matrix || !matrix->data || !matrix->rows || !matrix->columns) return 0;
    info = sq_format_get(matrix->format);
    if (!info) return 0;
    if (matrix->columns % info->block_elems) return 0;
    if (info->needs_row_scale && !matrix->row_scales) return 0;
    return 1;
}

uint64_t sq_matrix_data_bytes(const sq_matrix *matrix) {
    const sq_format_info *info = sq_format_get(matrix->format);
    uint64_t blocks_per_row, blocks;
    if (!info) return 0;
    blocks_per_row = matrix->columns / info->block_elems;
    blocks = blocks_per_row * matrix->rows;
    return blocks * info->block_bytes +
           (info->needs_row_scale ? matrix->rows * sizeof(float) : 0);
}

void sq_matrix_row(const sq_matrix *matrix, uint64_t row,
                   const uint8_t **row_data, float *row_scale) {
    const sq_format_info *info = sq_format_get(matrix->format);
    uint64_t blocks_per_row = matrix->columns / info->block_elems;
    *row_data = matrix->data + row * blocks_per_row * info->block_bytes;
    *row_scale = info->needs_row_scale ? matrix->row_scales[row] : 1.0f;
}

void sq_dequant_row(const sq_matrix *matrix, uint64_t row, float *dst) {
    const sq_format_info *info = sq_format_get(matrix->format);
    const uint8_t *data;
    float row_scale;
    float block[SQ_MAX_BLOCK_ELEMS];
    sq_matrix_row(matrix, row, &data, &row_scale);
    for (uint64_t k = 0; k < matrix->columns; k += info->block_elems) {
        sq_dequant_block(matrix->format, data, row_scale, block);
        memcpy(dst + k, block, info->block_elems * sizeof(float));
        data += info->block_bytes;
    }
}

void sq_matvec(const sq_matrix *matrix, const float *x, float *y) {
    const sq_format_info *info = sq_format_get(matrix->format);
    float block[SQ_MAX_BLOCK_ELEMS];
    for (uint64_t row = 0; row < matrix->rows; row++) {
        const uint8_t *data;
        float row_scale;
        float sum = 0.0f;
        sq_matrix_row(matrix, row, &data, &row_scale);
        for (uint64_t k = 0; k < matrix->columns; k += info->block_elems) {
            sq_dequant_block(matrix->format, data, row_scale, block);
            data += info->block_bytes;
            for (uint32_t i = 0; i < info->block_elems; i++)
                sum += block[i] * x[k + i];
        }
        y[row] = sum;
    }
}

void sq_matmul(const sq_matrix *matrix, const float *x, uint64_t n,
               uint64_t ldx, float *y, uint64_t ldy) {
    const sq_format_info *info = sq_format_get(matrix->format);
    float block[SQ_MAX_BLOCK_ELEMS];
    if (n > SQ_MATMUL_N) n = SQ_MATMUL_N;
    for (uint64_t row = 0; row < matrix->rows; row++) {
        const uint8_t *data;
        float row_scale;
        float acc[SQ_MATMUL_N] = {0.0f, 0.0f, 0.0f, 0.0f};
        sq_matrix_row(matrix, row, &data, &row_scale);
        if (n == 4) {
            for (uint64_t k = 0; k < matrix->columns; k += info->block_elems) {
                sq_dequant_block(matrix->format, data, row_scale, block);
                data += info->block_bytes;
                for (uint32_t i = 0; i < info->block_elems; i++) {
                    float w = block[i];
                    const float *xk = x + (k + i) * ldx;
                    acc[0] += w * xk[0];
                    acc[1] += w * xk[1];
                    acc[2] += w * xk[2];
                    acc[3] += w * xk[3];
                }
            }
        } else {
            for (uint64_t k = 0; k < matrix->columns; k += info->block_elems) {
                sq_dequant_block(matrix->format, data, row_scale, block);
                data += info->block_bytes;
                for (uint32_t i = 0; i < info->block_elems; i++) {
                    float w = block[i];
                    const float *xk = x + (k + i) * ldx;
                    for (uint64_t j = 0; j < n; j++) acc[j] += w * xk[j];
                }
            }
        }
        for (uint64_t j = 0; j < n; j++) y[row * ldy + j] = acc[j];
    }
}

void sq_matvec_materialized(const sq_matrix *matrix, const float *x, float *y) {
    float *expanded = (float *)malloc((size_t)matrix->columns * sizeof(float));
    if (!expanded) {
        for (uint64_t row = 0; row < matrix->rows; row++) y[row] = NAN;
        return;
    }
    for (uint64_t row = 0; row < matrix->rows; row++) {
        float sum = 0.0f;
        sq_dequant_row(matrix, row, expanded);
        for (uint64_t k = 0; k < matrix->columns; k++) sum += expanded[k] * x[k];
        y[row] = sum;
    }
    free(expanded);
}
