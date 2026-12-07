/* h3_shaders_iq1s.metal — GGUF quant fused dequant×matmul kernels for the
 * h3.c Metal backend (R4).  New file: h3_shaders.metal (bf16/ConvRot path)
 * is untouched; this file is compiled as a second Metal library and its
 * kernels are selected by the GGUF tensor-type dispatch table in
 * h3_gguf_metal.m (mirrors ggml-metal's per-type mul_mv pipeline selection).
 *
 * kernel_h3_mm_gguf_iq1_s_f32 is a port of
 *   ~/tools/stable-diffusion.cpp @ e239e4b
 *   ggml/src/ggml-metal/kernels/mul_mv.metal :: kernel_mul_mv_iq1_s_f32_impl
 * non-split variant (N_R0_IQ1_S = 4, N_SG_IQ1_S = 2, ntx = 32, from
 * ggml-metal-impl.h), with the 3D batch/i12/i13 terms dropped (h3 linear
 * layers are 2D weight × token-major f32 activations) and dst laid out
 * token-major (row = token, same byte order as ggml's column-major
 * {ne0=n, ne1=tokens} result).
 *
 * The codebook buffer (buffer 4) is the 2048-entry uint32 table
 * scripts/iq1s_grid_gpu.h, byte-for-byte equal to ggml-common.h
 * iq1s_grid_gpu @ e239e4b.  Dequant semantics (index construction,
 * sub-scale signs, low-3-bit additions) are verbatim from the sd.cpp
 * kernel — do not "simplify" them.
 */

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

#define QK_K 256
#define IQ1S_DELTA 0.125f

/* block_iq1_s packed layout (ggml-common.h @ e239e4b, verified against
 * scripts/iq1s_cpu_ref.c bit-exact twin): half d (2B) + uint8 qs[32] (32B)
 * + uint16 qh[8] (16B) = 50 bytes per 256 elements (1.5625 bpw).  Field
 * order MUST match the on-disk GGUF payload: qs follows d immediately, qh
 * trails at bytes 34..49. */
typedef struct {
    half     d;
    uint8_t  qs[32];
    uint16_t qh[8];
} h3_block_iq1_s;  /* sizeof == 50 */

typedef struct {
    int      n;       /* output dim == ggml ne0 == dst row stride */
    int      k;       /* input dim  == ggml ne1 == activation row length */
    int      tokens;  /* number of src1 rows */
    uint64_t nb01;    /* bytes per weight row == k/256*50 */
} h3_mm_gguf_iq1_s_args;

/* grid.x = ceil(n/8) row-groups (2 simdgroups × 4 rows),
 * grid.y = tokens.  64 threads per threadgroup (2 simdgroups). */
kernel void h3_mm_gguf_iq1_s_f32(
        constant h3_mm_gguf_iq1_s_args & args [[buffer(0)]],
        device const  char    * src0 [[buffer(1)]],   /* quant weight rows */
        device const  float   * src1 [[buffer(2)]],   /* activations, token-major */
        device        float   * dst  [[buffer(3)]],   /* [tokens, n] token-major */
        constant const uint32_t * iq1s_grid_gpu [[buffer(4)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort  tiisg [[thread_index_in_simdgroup]],
        ushort  sgitg [[simdgroup_index_in_threadgroup]]) {

    const short NSG = 2;
    const short nr0 = 4;
    const short ntx = 32;

    const int nb   = args.k / QK_K;
    const int nb32 = nb * (QK_K / 32);

    const int r0 = tgpig.x;
    const int r1 = tgpig.y;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    const short ix = tiisg;

    device const h3_block_iq1_s * x = (device const h3_block_iq1_s *)
        (src0 + (uint64_t)first_row * args.nb01);
    device const float * y = src1 + (uint64_t)r1 * args.k;

    float yl[32];
    float sumf[nr0] = {0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const h3_block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = 0; row < nr0; row++) {
            constant const uint8_t * grid1 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant const uint8_t * grid2 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant const uint8_t * grid3 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant const uint8_t * grid4 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = dst + (uint64_t)r1 * args.n;

    for (int row = 0; row < nr0 && first_row + row < args.n; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
        }
    }
}

/* Two tokens share each row's quant metadata and codebook accesses.
 * Each token retains its own accumulator and the original reduction order.
 * Odd token tails are masked. No weights are expanded into global memory. */
kernel void h3_mm_gguf_iq1_s_f32_tok2(
        constant h3_mm_gguf_iq1_s_args & args [[buffer(0)]],
        device const  char    * src0 [[buffer(1)]],   /* quant weight rows */
        device const  float   * src1 [[buffer(2)]],   /* activations, token-major */
        device        float   * dst  [[buffer(3)]],   /* [tokens, n] token-major */
        constant const uint32_t * iq1s_grid_gpu [[buffer(4)]],
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort  tiisg [[thread_index_in_simdgroup]],
        ushort  sgitg [[simdgroup_index_in_threadgroup]]) {

    const short NSG = 2;
    const short nr0 = 4;
    const short ntx = 32;

    const int nb   = args.k / QK_K;
    const int nb32 = nb * (QK_K / 32);

    const int r0 = tgpig.x;
    const int r1 = 2 * tgpig.y;
    const bool has_second = r1 + 1 < args.tokens;

    const int first_row = (r0 * NSG + sgitg) * nr0;
    const short ix = tiisg;

    device const h3_block_iq1_s * x = (device const h3_block_iq1_s *)
        (src0 + (uint64_t)first_row * args.nb01);
    device const float * y = src1 + (uint64_t)r1 * args.k;

    float yl[32], wl[32];
    float sumf[nr0] = {0.f}, sumg[nr0] = {0.f};

    device const float * y4 = y + 32 * ix;

    for (int ib32 = ix; ib32 < nb32; ib32 += ntx) {
        float sumy = 0, sumw = 0;
        device const float * w4 = has_second ? y4 + args.k : y4;
        for (short i = 0; i < 32; ++i) {
            yl[i] = y4[i];
            sumy += yl[i];
            wl[i] = has_second ? w4[i] : 0.f;
            sumw += wl[i];
        }

        const int ibl = ib32 / (QK_K / 32);
        const int ib  = ib32 % (QK_K / 32);

        device const h3_block_iq1_s * xr = x + ibl;
        device const uint8_t  * qs = xr->qs + 4 * ib;
        device const uint16_t * qh = xr->qh + ib;
        device const half     * dh = &xr->d;

        for (short row = 0; row < nr0 && first_row + row < args.n; row++) {
            constant const uint8_t * grid1 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[0] | ((qh[0] << 8) & 0x700)));
            constant const uint8_t * grid2 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[1] | ((qh[0] << 5) & 0x700)));
            constant const uint8_t * grid3 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[2] | ((qh[0] << 2) & 0x700)));
            constant const uint8_t * grid4 = (constant const uint8_t *)(iq1s_grid_gpu + (qs[3] | ((qh[0] >> 1) & 0x700)));

            float sum = 0, alt = 0;
            for (short j = 0; j < 4; ++j) {
                sum += yl[j+ 0] * (grid1[j] & 0xf) + yl[j+ 4] * (grid1[j] >> 4)
                     + yl[j+ 8] * (grid2[j] & 0xf) + yl[j+12] * (grid2[j] >> 4)
                     + yl[j+16] * (grid3[j] & 0xf) + yl[j+20] * (grid3[j] >> 4)
                     + yl[j+24] * (grid4[j] & 0xf) + yl[j+28] * (grid4[j] >> 4);
                alt += wl[j+ 0] * (grid1[j] & 0xf) + wl[j+ 4] * (grid1[j] >> 4)
                     + wl[j+ 8] * (grid2[j] & 0xf) + wl[j+12] * (grid2[j] >> 4)
                     + wl[j+16] * (grid3[j] & 0xf) + wl[j+20] * (grid3[j] >> 4)
                     + wl[j+24] * (grid4[j] & 0xf) + wl[j+28] * (grid4[j] >> 4);
            }
            sumf[row] += (float)dh[0] * (sum + sumy * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);
            sumg[row] += (float)dh[0] * (alt + sumw * (qh[0] & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA)) * (2*((qh[0] >> 12) & 7) + 1);

            dh += args.nb01/2;
            qs += args.nb01;
            qh += args.nb01/2;
        }

        y4 += 32 * ntx;
    }

    device float * dst_f32 = dst + (uint64_t)r1 * args.n;

    for (int row = 0; row < nr0 && first_row + row < args.n; ++row) {
        float sum_all = simd_sum(sumf[row]);
        float sum_next = simd_sum(sumg[row]);
        if (tiisg == 0) {
            dst_f32[first_row + row] = sum_all;
            if (has_second)
                dst_f32[(uint64_t)args.n + first_row + row] = sum_next;
        }
    }
}

/* ------------------------------------------------------------------------
 * h3_mm_f32_f32_oracle — generic fp32 x fp32 matmul used by the dispatcher's
 * F32(0)/F16(1)/Q8_0(8) oracle-expansion slot (weights are host-expanded to
 * fp32 per call; see h3_gguf_metal.m).  One output element per thread over
 * an 8-output-row x 8-token threadgroup tile, K walked in chunks of 16
 * through threadgroup memory.  Correctness oracle: not tuned, not fused,
 * not a quant-resident path.
 * ------------------------------------------------------------------------ */
typedef struct {
    int      n;       /* output dim */
    int      k;       /* input dim */
    int      tokens;  /* number of activation rows */
    uint64_t nb01;    /* bytes per fp32 weight row == k*4 */
} h3_mm_f32_f32_args;

#define H3_ORACLE_TILE 8

kernel void h3_mm_f32_f32_oracle(
        constant h3_mm_f32_f32_args & args [[buffer(0)]],
        device const  char  * src0 [[buffer(1)]],   /* fp32 weights [n][k] */
        device const  float * src1 [[buffer(2)]],   /* activations [tokens][k] */
        device        float * dst  [[buffer(3)]],   /* [tokens][n] token-major */
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort  tiitg [[thread_index_in_threadgroup]]) {

    const short r0 = tgpig.x;   /* ceil(n/8) tiles of output rows */
    const short r1 = tgpig.y;   /* ceil(tokens/8) tiles of tokens */

    const short row = tiitg / H3_ORACLE_TILE;      /* 0..7 output row */
    const short tok = tiitg % H3_ORACLE_TILE;      /* 0..7 token col */

    const int first_row = r0 * H3_ORACLE_TILE + row;
    const int first_tok = r1 * H3_ORACLE_TILE + tok;
    /* no early return: all 64 threads must reach the barriers */
    const bool valid = (first_row < args.n) && (first_tok < args.tokens);

    threadgroup float tile_w[H3_ORACLE_TILE][17];
    threadgroup float tile_a[H3_ORACLE_TILE][17];

    float sum = 0.f;

    for (int kc = 0; kc < args.k; kc += 16) {
        /* cooperative load: 64 threads cover 8 rows x 16 cols each tile */
        const short lr = tiitg / 16;         /* 0..3 */
        const short lc = tiitg % 16;         /* 0..15 */
        for (short extra = 0; extra < 2; ++extra) {
            const short rr = lr + extra * 4; /* 0..7 */
            const int grow = r0 * H3_ORACLE_TILE + rr;
            const int gtok = r1 * H3_ORACLE_TILE + rr;
            tile_w[rr][lc] = (grow < args.n && kc + lc < args.k)
                ? ((device const float *)(src0 + (uint64_t)grow * args.nb01))[kc + lc]
                : 0.f;
            tile_a[rr][lc] = (gtok < args.tokens && kc + lc < args.k)
                ? src1[(uint64_t)gtok * args.k + kc + lc]
                : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short kk = 0; kk < 16 && kc + kk < args.k; ++kk) {
            sum += tile_w[row][kk] * tile_a[tok][kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid)
        dst[(uint64_t)first_tok * args.n + first_row] = sum;
}
