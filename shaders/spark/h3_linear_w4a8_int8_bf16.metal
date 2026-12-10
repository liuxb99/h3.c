// Spark R04-C: refined W4A8 prototype - INT4 weights x INT8 activations,
// fused dequantisation into threadgroup memory, BF16 output.
//
// STATUS: NOT COMPILED. This session runs on an Android host with no Metal
// toolchain. The static lint (tests/metal/lint_shaders.py) checks structure,
// buffer indices and the threadgroup budget; it does not prove compilation.
//
// Relationship to R03-B's h3_linear_w4a8_bf16:
//   - activations arrive as INT8 plus one FP32 scale per row (A8) instead of
//     BF16, matching h3.c's existing dynamic activation quantisation
//     (h3_shaders.metal h3_quantize_bf16_int8_rows) and the W4A8 name;
//   - the per-group weight scale is FP32, matching the H3W4A8 container
//     written by tools/w4a8_repack (FP16 would lose up to 11 mantissa bits
//     for groups whose scale spans a wide range);
//   - the activation scale is applied in the epilogue, so the integer MMA
//     operand is exact and the accumulation order stays INT->FP32.
//
// Weight layout (identical to h3_linear_w4a8_bf16.metal and the C reference):
//   W: [N, K/2] packed INT4, low nibble = even k
//   S: [N, groups] FP32 group scales, groups = ceil(K / G)
//   Z: [N, groups] UINT8 zero points (0..15)
//   dequant: w[n,k] = (nibble - Z[n,k/G]) * S[n,k/G]
//
// Activation layout:
//   A8: [M, K] INT8
//   AS: [M] FP32 row scales
//   C[m,n] = AS[m] * sum_k A8[m,k] * w[n,k] + bias[n]
//
// Host contract: K is even (nibbles are packed in pairs); the final group may
// be short (K % G != 0) and the kernel clamps to the last group.
//
// Threadgroup budget:
//   a_tile 64 * 40 * 2 B =  5120 B
//   b_tile 32 * 72 * 2 B =  4608 B
//   c_tile 64 * 72 * 4 B = 18432 B
//   total                = 28160 B  (< 32768 B default limit)

#include <metal_stdlib>
using namespace metal;

#define H3_BM 64
#define H3_BN 64
#define H3_BK 32
#define H3_GEMM_THREADS 128
#define H3_GEMM_SIMDGROUPS (H3_GEMM_THREADS / 32)
// Each simdgroup owns a 32x32 output sub-tile: 4x4 fragments of 8x8.
#define H3_SUB_M 32
#define H3_SUB_N 32
#define H3_FRAG_M (H3_SUB_M / 8)
#define H3_FRAG_N (H3_SUB_N / 8)
#define H3_A_STRIDE (H3_BK + 8)
#define H3_B_STRIDE (H3_BN + 8)
#define H3_C_STRIDE (H3_BN + 8)

inline float h3_bf16_to_f32(ushort value) {
    return as_type<float>(uint(value) << 16);
}

inline ushort h3_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return ushort(0x7fc0u);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

// Signed 4-bit weight unpacking: low nibble is the even k, high nibble the odd k.
inline float h3_unpack_w4(uchar byte, uint k) {
    uint nibble = (k & 1u) ? uint(byte >> 4) : uint(byte & 0x0fu);
    return float(nibble);
}

struct w4a8_args {
    uint rows;        // M (activation rows)
    uint input_dim;   // K
    uint output_dim;  // N
    uint group_size;  // G, quantisation group along K
    uint groups;      // ceil(K / G)
    uint has_bias;
};

// A8: [M, K] INT8, AS: [M] FP32
// W:  [N, K/2] packed INT4 (little nibble first)
// S:  [N, groups] FP32 group scales
// Z:  [N, groups] UINT8 group zero points (0..15)
// Bias: [N] BF16, optional
// C:  [M, N] BF16
kernel void h3_linear_w4a8_int8_bf16(
    device const char *a8 [[buffer(0)]],
    device const uchar *w [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device const uchar *zeros [[buffer(3)]],
    device const ushort *bias [[buffer(4)]],
    device ushort *c [[buffer(5)]],
    constant w4a8_args &args [[buffer(6)]],
    device const float *a_scales [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * H3_BM;
    const uint n0 = tgid.y * H3_BN;

    threadgroup half a_tile[H3_BM][H3_A_STRIDE];
    threadgroup half b_tile[H3_BK][H3_B_STRIDE];
    threadgroup float c_tile[H3_BM][H3_C_STRIDE];

    // 2x2 grid of 32x32 sub-tiles across the 64x64 block.
    const uint sub_m = (sg / 2) * H3_SUB_M;
    const uint sub_n = (sg % 2) * H3_SUB_N;

    simdgroup_matrix<float, 8, 8> c_frag[H3_FRAG_M][H3_FRAG_N];
    for (uint i = 0; i < H3_FRAG_M; i++)
        for (uint j = 0; j < H3_FRAG_N; j++)
            c_frag[i][j] = simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < args.input_dim; k0 += H3_BK) {
        // Stage the INT8 activation tile as the MMA operand type. The row
        // scale is applied once in the epilogue, so this conversion is exact.
        for (uint index = tid; index < H3_BM * H3_BK; index += H3_GEMM_THREADS) {
            uint m = index / H3_BK;
            uint kk = index % H3_BK;
            uint row = m0 + m;
            uint column = k0 + kk;
            a_tile[m][kk] = (row < args.rows && column < args.input_dim) ?
                half(float(a8[row * args.input_dim + column])) : half(0.0);
        }
        // Dequantise the INT4 weight tile straight into threadgroup memory.
        for (uint index = tid; index < H3_BK * H3_BN; index += H3_GEMM_THREADS) {
            uint kk = index / H3_BN;
            uint n = index % H3_BN;
            uint column = k0 + kk;
            uint out_row = n0 + n;
            float value = 0.0f;
            if (out_row < args.output_dim && column < args.input_dim) {
                uchar byte = w[out_row * (args.input_dim / 2) + (column >> 1)];
                float quantised = h3_unpack_w4(byte, column);
                uint group = min(column / args.group_size, args.groups - 1);
                float zero = float(zeros[out_row * args.groups + group]);
                float scale = scales[out_row * args.groups + group];
                value = (quantised - zero) * scale;
            }
            b_tile[kk][n] = half(value);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < H3_BK; kk += 8) {
            simdgroup_matrix<half, 8, 8> a_frag[H3_FRAG_M];
            simdgroup_matrix<half, 8, 8> b_frag[H3_FRAG_N];
            for (uint i = 0; i < H3_FRAG_M; i++)
                a_frag[i].load(&a_tile[sub_m + i * 8][kk], H3_A_STRIDE);
            for (uint j = 0; j < H3_FRAG_N; j++)
                b_frag[j].load(&b_tile[kk][sub_n + j * 8], H3_B_STRIDE);
            for (uint i = 0; i < H3_FRAG_M; i++)
                for (uint j = 0; j < H3_FRAG_N; j++)
                    simdgroup_multiply_accumulate(c_frag[i][j], a_frag[i],
                                                  b_frag[j], c_frag[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stage the accumulators, then write BF16 with the activation scale and
    // the optional bias.
    for (uint i = 0; i < H3_FRAG_M; i++) {
        for (uint j = 0; j < H3_FRAG_N; j++) {
            simdgroup_matrix<float, 8, 8> fragment = c_frag[i][j];
            fragment.store(&c_tile[sub_m + i * 8][sub_n + j * 8], H3_C_STRIDE);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint index = tid; index < H3_BM * H3_BN; index += H3_GEMM_THREADS) {
        uint m = index / H3_BN;
        uint n = index % H3_BN;
        uint row = m0 + m;
        uint column = n0 + n;
        if (row >= args.rows || column >= args.output_dim) continue;
        float value = c_tile[m][n] * a_scales[row];
        if (args.has_bias) value += h3_bf16_to_f32(bias[column]);
        c[row * args.output_dim + column] = h3_f32_to_bf16(value);
    }
}
