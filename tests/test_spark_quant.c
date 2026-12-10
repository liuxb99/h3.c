/* Spark R03-C: unit tests for the portable block-dequant and fused-matmul
 * reference.
 *
 * The GGUF oracles below are adapted from llama.cpp ggml-quants.c at commit
 * 40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3 (dequantize_row_q8_0,
 * dequantize_row_q4_K, get_scale_min_k4, dequantize_row_q6_K), so the
 * library is checked against upstream semantics rather than against itself.
 */
#include "../tools/spark_quant/sq_quant.h"
#include "../tools/spark_quant/sq_inventory.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures;
static int g_checks;

#define CHECK(cond)                                                          \
    do {                                                                     \
        g_checks++;                                                          \
        if (!(cond)) {                                                       \
            g_failures++;                                                    \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                    \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                 \
    do {                                                                     \
        double va_ = (double)(a), vb_ = (double)(b);                          \
        g_checks++;                                                          \
        if (!(fabs(va_ - vb_) <= (tol) * (1.0 + fabs(vb_)))) {                \
            g_failures++;                                                    \
            fprintf(stderr, "FAIL %s:%d: %s=%.9g != %s=%.9g\n", __FILE__,     \
                    __LINE__, #a, va_, #b, vb_);                              \
        }                                                                    \
    } while (0)

static uint32_t rng_state = 0x12345678u;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 17;
    rng_state ^= rng_state << 5;
    return rng_state;
}

/* ------------------------------------------------------------------ */
/* Known-value decoder tests                                           */
/* ------------------------------------------------------------------ */

static void test_half(void) {
    CHECK(sq_half_to_float(0x3C00) == 1.0f);
    CHECK(sq_half_to_float(0xC000) == -2.0f);
    CHECK(sq_half_to_float(0x0000) == 0.0f);
    CHECK(sq_half_to_float(0x3800) == 0.5f);
    CHECK_NEAR(sq_half_to_float(0x0001), 5.96046448e-8, 1e-6);
    CHECK_NEAR(sq_half_to_float(0x7BFF), 65504.0, 1e-6);
    CHECK(isnan(sq_half_to_float(0x7E00)));
}

static void test_e4m3(void) {
    CHECK(sq_e4m3_to_float(0x00) == 0.0f);
    CHECK(sq_e4m3_to_float(0x38) == 1.0f);
    CHECK(sq_e4m3_to_float(0x30) == 0.5f);
    CHECK(sq_e4m3_to_float(0x40) == 2.0f);
    CHECK(sq_e4m3_to_float(0x3C) == 1.5f);
    CHECK(sq_e4m3_to_float(0xB8) == -1.0f);
    CHECK(sq_e4m3_to_float(0x7E) == 448.0f);
    CHECK(sq_e4m3_to_float(0x78) == 256.0f);
    CHECK(sq_e4m3_to_float(0x01) == ldexpf(1.0f, -9));
    CHECK(sq_e4m3_to_float(0x08) == ldexpf(1.0f, -6));
    CHECK(isnan(sq_e4m3_to_float(0x7F)));
}

static void test_e8m0(void) {
    CHECK(sq_e8m0_to_float(127) == 1.0f);
    CHECK(sq_e8m0_to_float(128) == 2.0f);
    CHECK(sq_e8m0_to_float(126) == 0.5f);
    CHECK(sq_e8m0_to_float(0) == ldexpf(1.0f, -127));
    CHECK(isnan(sq_e8m0_to_float(0xFF)));
}

static void test_mxfp8_block(void) {
    uint8_t block[33];
    float out[32];
    block[0] = 128; /* scale 2.0 */
    block[1] = 0x38; /* 1.0 */
    block[2] = 0xB0; /* -0.5 */
    block[3] = 0x40; /* 2.0 */
    for (int i = 4; i < 33; i++) block[i] = 0;
    sq_dequant_block(SQ_FMT_MXFP8, block, 1.0f, out);
    CHECK(out[0] == 2.0f);
    CHECK(out[1] == -1.0f);
    CHECK(out[2] == 4.0f);
    CHECK(out[3] == 0.0f);
}

static void test_int8_block(void) {
    uint8_t block[32];
    float out[32];
    for (int i = 0; i < 32; i++) block[i] = (uint8_t)(int8_t)(i - 16);
    sq_dequant_block(SQ_FMT_INT8, block, 0.5f, out);
    CHECK(out[0] == -8.0f);
    CHECK(out[16] == 0.0f);
    CHECK(out[31] == 7.5f);
}

static void test_int4_block(void) {
    uint8_t block[18];
    float out[32];
    memset(block, 0, sizeof(block));
    block[0] = 0x00; /* fp16 0.5 = 0x3800, little endian */
    block[1] = 0x38;
    block[2] = 0x21; /* elem0 = 1, elem1 = 2 */
    block[3] = 0xEF; /* elem2 = -1, elem3 = -1 (0xF sign-extends) */
    sq_dequant_block(SQ_FMT_INT4, block, 1.0f, out);
    CHECK(out[0] == 0.5f);
    CHECK(out[1] == 1.0f);
    CHECK(out[2] == -0.5f);
    CHECK(out[3] == -1.0f);
    CHECK(out[4] == 0.0f);
}

static void test_q8_0_block(void) {
    uint8_t block[34];
    float out[32];
    block[0] = 0x00; /* d = 1.0 */
    block[1] = 0x3C;
    for (int i = 0; i < 32; i++) block[2 + i] = (uint8_t)(int8_t)(i - 16);
    sq_dequant_block(SQ_FMT_GGUF_Q8_0, block, 1.0f, out);
    for (int i = 0; i < 32; i++) CHECK(out[i] == (float)(i - 16));
}

/* ------------------------------------------------------------------ */
/* llama.cpp-derived GGUF oracles                                      */
/* ------------------------------------------------------------------ */

static void oracle_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d,
                                    uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

static void oracle_q4_K(const uint8_t *block, float *y) {
    const uint8_t *q = block + 16;
    float d = sq_half_to_float((uint16_t)(block[0] | ((uint16_t)block[1] << 8)));
    float min =
        sq_half_to_float((uint16_t)(block[2] | ((uint16_t)block[3] << 8)));
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
        oracle_get_scale_min_k4(is + 0, block + 4, &sc, &m);
        float d1 = d * sc, m1 = min * m;
        oracle_get_scale_min_k4(is + 1, block + 4, &sc, &m);
        float d2 = d * sc, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

static void oracle_q6_K(const uint8_t *block, float *y) {
    float d = sq_half_to_float((uint16_t)(block[208] | ((uint16_t)block[209] << 8)));
    const uint8_t *ql = block;
    const uint8_t *qh = block + 128;
    const int8_t *sc = (const int8_t *)(block + 192);
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            int is = l / 16;
            int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * sc[is + 0] * q1;
            y[l + 32] = d * sc[is + 2] * q2;
            y[l + 64] = d * sc[is + 4] * q3;
            y[l + 96] = d * sc[is + 6] * q4;
        }
        y += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

static void oracle_q8_0(const uint8_t *block, float *y) {
    float d = sq_half_to_float((uint16_t)(block[0] | ((uint16_t)block[1] << 8)));
    for (int j = 0; j < 32; j++) y[j] = (float)(int8_t)block[2 + j] * d;
}

/* Fill a packed row with pseudo-random bytes but sane fp16 scales, so the
 * oracles never see NaN. */
static void fill_random(uint8_t *dst, size_t bytes) {
    for (size_t i = 0; i < bytes; i++) dst[i] = (uint8_t)rng();
}

static void sane_q4_K(uint8_t *block) {
    block[0] = 0x00; block[1] = 0x38; /* d = 0.5 */
    block[2] = 0x00; block[3] = 0x30; /* dmin = 0.25 */
    fill_random(block + 4, 140);
}

static void sane_q6_K(uint8_t *block) {
    fill_random(block, 208);
    block[208] = 0x00; block[209] = 0x3C; /* d = 1.0 */
}

static void sane_q8_0(uint8_t *block) {
    block[0] = 0x00; block[1] = 0x3C;
    fill_random(block + 2, 32);
}

static void test_gguf_blocks_match_upstream(void) {
    uint8_t block[210];
    float got[SQ_MAX_BLOCK_ELEMS], want[SQ_MAX_BLOCK_ELEMS];
    for (int round = 0; round < 8; round++) {
        sane_q4_K(block);
        sq_dequant_block(SQ_FMT_GGUF_Q4_K, block, 1.0f, got);
        oracle_q4_K(block, want);
        for (int i = 0; i < 256; i++) CHECK(got[i] == want[i]);

        sane_q6_K(block);
        sq_dequant_block(SQ_FMT_GGUF_Q6_K, block, 1.0f, got);
        oracle_q6_K(block, want);
        for (int i = 0; i < 256; i++) CHECK(got[i] == want[i]);

        sane_q8_0(block);
        sq_dequant_block(SQ_FMT_GGUF_Q8_0, block, 1.0f, got);
        oracle_q8_0(block, want);
        for (int i = 0; i < 32; i++) CHECK(got[i] == want[i]);
    }
}

/* ------------------------------------------------------------------ */
/* Matrix / fused-path tests                                          */
/* ------------------------------------------------------------------ */

static sq_matrix make_matrix(sq_format format, uint64_t rows, uint64_t columns,
                             uint8_t **data_out, float **scales_out) {
    const sq_format_info *info = sq_format_get(format);
    uint64_t blocks = (columns / info->block_elems) * rows;
    uint8_t *data = (uint8_t *)malloc((size_t)blocks * info->block_bytes);
    float *scales = info->needs_row_scale
                        ? (float *)malloc((size_t)rows * sizeof(float))
                        : NULL;
    sq_matrix matrix = {format, data, scales, rows, columns};
    uint64_t k = 0;
    for (uint64_t row = 0; row < rows; row++) {
        if (scales) scales[row] = 0.25f + 0.01f * (float)row;
        for (uint64_t b = 0; b < columns / info->block_elems; b++, k++) {
            uint8_t *block = data + k * info->block_bytes;
            switch (format) {
            case SQ_FMT_INT8: fill_random(block, 32); break;
            case SQ_FMT_MXFP8:
                block[0] = (uint8_t)(120 + (rng() % 12));
                fill_random(block + 1, 32);
                for (int i = 1; i < 33; i++)
                    if ((block[i] & 0x7F) == 0x7F) block[i] ^= 1; /* no NaN */
                break;
            case SQ_FMT_INT4:
                block[0] = 0x00; block[1] = 0x38; /* 0.5 */
                fill_random(block + 2, 16);
                break;
            case SQ_FMT_GGUF_Q8_0: sane_q8_0(block); break;
            case SQ_FMT_GGUF_Q4_K: sane_q4_K(block); break;
            case SQ_FMT_GGUF_Q6_K: sane_q6_K(block); break;
            default: break;
            }
        }
    }
    *data_out = data;
    *scales_out = scales;
    return matrix;
}

static void oracle_row(const sq_matrix *m, uint64_t row, float *dst) {
    const sq_format_info *info = sq_format_get(m->format);
    const uint8_t *data;
    float row_scale;
    sq_matrix_row(m, row, &data, &row_scale);
    for (uint64_t k = 0; k < m->columns; k += info->block_elems) {
        switch (m->format) {
        case SQ_FMT_GGUF_Q4_K: oracle_q4_K(data, dst + k); break;
        case SQ_FMT_GGUF_Q6_K: oracle_q6_K(data, dst + k); break;
        case SQ_FMT_GGUF_Q8_0: oracle_q8_0(data, dst + k); break;
        default: sq_dequant_block(m->format, data, row_scale, dst + k); break;
        }
        data += info->block_bytes;
    }
}

static void test_matrix_api(void) {
    sq_format_info info;
    CHECK(sq_format_get(SQ_FMT_COUNT) == NULL);
    uint8_t data[64] = {0};
    float scales[2] = {1.0f, 2.0f};
    sq_matrix bad = {SQ_FMT_GGUF_Q4_K, data, NULL, 1, 32}; /* 32 % 256 != 0 */
    CHECK(!sq_matrix_valid(&bad));
    sq_matrix no_scale = {SQ_FMT_INT8, data, NULL, 2, 32};
    CHECK(!sq_matrix_valid(&no_scale));
    sq_matrix good = {SQ_FMT_INT8, data, scales, 2, 32};
    CHECK(sq_matrix_valid(&good));
    CHECK(sq_matrix_data_bytes(&good) == 64 + 2 * sizeof(float));
    info = *sq_format_get(SQ_FMT_GGUF_Q4_K);
    CHECK(info.block_elems <= SQ_MAX_BLOCK_ELEMS);
}

static void test_fused_matches_oracle(void) {
    for (int f = 0; f < SQ_FMT_COUNT; f++) {
        sq_format format = (sq_format)f;
        const sq_format_info *info = sq_format_get(format);
        uint64_t rows = 5, columns = 2 * info->block_elems;
        uint8_t *data;
        float *scales;
        sq_matrix m = make_matrix(format, rows, columns, &data, &scales);
        float *x = (float *)malloc((size_t)columns * sizeof(float));
        float *y = (float *)malloc((size_t)rows * sizeof(float));
        float *row = (float *)malloc((size_t)columns * sizeof(float));
        for (uint64_t k = 0; k < columns; k++)
            x[k] = (float)((int)(rng() % 200) - 100) / 37.0f;

        CHECK(sq_matrix_valid(&m));
        sq_matvec(&m, x, y);
        for (uint64_t r = 0; r < rows; r++) {
            double want = 0.0;
            oracle_row(&m, r, row);
            for (uint64_t k = 0; k < columns; k++) want += (double)row[k] * x[k];
            CHECK_NEAR(y[r], want, 2e-5);
        }

        /* The materializing baseline must agree with the fused matvec. */
        float *y_slow = (float *)malloc((size_t)rows * sizeof(float));
        sq_matvec_materialized(&m, x, y_slow);
        for (uint64_t r = 0; r < rows; r++) CHECK_NEAR(y[r], y_slow[r], 2e-5);

        /* N=4 fused matmul must agree with four independent matvecs. */
        {
            uint64_t n = 4;
            float *xx = (float *)malloc((size_t)columns * n * sizeof(float));
            float *yy = (float *)malloc((size_t)rows * n * sizeof(float));
            for (uint64_t k = 0; k < columns; k++)
                for (uint64_t j = 0; j < n; j++)
                    xx[k * n + j] = (float)((int)(rng() % 200) - 100) / 53.0f;
            sq_matmul(&m, xx, n, n, yy, n);
            for (uint64_t j = 0; j < n; j++) {
                float *xj = (float *)malloc((size_t)columns * sizeof(float));
                float *yj = (float *)malloc((size_t)rows * sizeof(float));
                for (uint64_t k = 0; k < columns; k++) xj[k] = xx[k * n + j];
                sq_matvec(&m, xj, yj);
                for (uint64_t r = 0; r < rows; r++)
                    CHECK_NEAR(yy[r * n + j], yj[r], 2e-5);
                free(xj);
                free(yj);
            }
            /* n < N uses the generic path. */
            float *xx2 = (float *)malloc((size_t)columns * 3 * sizeof(float));
            float *yy2 = (float *)malloc((size_t)rows * 3 * sizeof(float));
            for (uint64_t k = 0; k < columns * 3; k++) xx2[k] = (float)(k % 7) - 3.0f;
            sq_matmul(&m, xx2, 3, 3, yy2, 3);
            for (uint64_t j = 0; j < 3; j++) {
                float *xj = (float *)malloc((size_t)columns * sizeof(float));
                float *yj = (float *)malloc((size_t)rows * sizeof(float));
                for (uint64_t k = 0; k < columns; k++) xj[k] = xx2[k * 3 + j];
                sq_matvec(&m, xj, yj);
                for (uint64_t r = 0; r < rows; r++)
                    CHECK_NEAR(yy2[r * 3 + j], yj[r], 2e-5);
                free(xj);
                free(yj);
            }
            free(xx2);
            free(yy2);
            free(xx);
            free(yy);
        }

        free(row);
        free(y);
        free(x);
        free(data);
        free(scales);
    }
}

static void test_inventory(void) {
    CHECK(sq_h3_block_elements() == 385351680ull);
    CHECK(sq_h3_dit_elements() == 19267584000ull);
    CHECK(sq_h3_dit_row_scales() == 3046400ull);
    uint64_t bf16 = sq_h3_dit_elements() * 2;
    CHECK(sq_h3_packed_bytes(SQ_FMT_INT8) < bf16 * 52 / 100);
    CHECK(sq_h3_packed_bytes(SQ_FMT_MXFP8) < bf16 * 55 / 100);
    CHECK(sq_h3_packed_bytes(SQ_FMT_INT4) < bf16 * 30 / 100);
    CHECK(sq_h3_packed_bytes(SQ_FMT_GGUF_Q4_K) < bf16 * 30 / 100);
    CHECK(sq_h3_packed_bytes(SQ_FMT_GGUF_Q6_K) < bf16);
    CHECK(sq_h3_packed_bytes(SQ_FMT_GGUF_Q4_K) <
          sq_h3_packed_bytes(SQ_FMT_GGUF_Q6_K));
}

int main(void) {
    test_half();
    test_e4m3();
    test_e8m0();
    test_mxfp8_block();
    test_int8_block();
    test_int4_block();
    test_q8_0_block();
    test_gguf_blocks_match_upstream();
    test_matrix_api();
    test_fused_matches_oracle();
    test_inventory();
    printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
