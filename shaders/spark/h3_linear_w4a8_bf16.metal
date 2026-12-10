// Spark R03-B prototype B: fused 4-bit weight dequantisation + BF16 GEMM.
//
// STATUS: NOT COMPILED. This session runs on an Android host with no Metal
// toolchain and no Mac worker authentication. Compile and validate on a Mac;
// the exact command is recorded in docs/spark/R03_METAL_BACKENDS.md.
//
// Why this kernel
// ---------------
// The production DiT linear path is either MPSGraph BF16 (h3_gpu_linear_mps,
// h3_gpu.m:2388) or, on M5 only, a native TensorOps/int8 projection
// (h3_linear_int8_* in h3_shaders.metal, gated by tensorOpsEnabled in
// h3_gpu.m:2959). Neither can keep weights in 4 bits: the engine converts or
// quantises to INT8 at best (h3_gpu_quantize_weight_int8, h3_gpu.m:2932), and
// INT8 weights are 2x the size of INT4. On a 128 GB unified-memory Mac the
// resident DiT is ~36.5 GiB in BF16 (README "Scheduling and activation
// memory"), so halving weight bytes is the single largest memory lever and
// also reduces the bytes each step must read.
//
// This prototype fuses the dequantisation into the GEMM so packed INT4 weights
// stay resident and are expanded only into threadgroup memory, matching the
// W4A8 direction recorded in docs/design/w4a8_program_charter.md.
//
// Prototype simplifications (each one is a deliberate, documented choice):
//   - The MMA operand is `half`, not `bfloat`, because simdgroup_matrix<half>
//     is available on every Apple GPU family. Production should use
//     simdgroup_matrix<bfloat, 8, 8> where the GPU family supports it; the
//     activation path already converts BF16 -> float exactly
//     (h3_bf16_to_f32), so only the MMA input rounding differs.
//   - No double buffering and no swizzled threadgroup layout.
//   - One tile size (64x64x32); a production kernel needs at least two.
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
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

// Signed 4-bit weight unpacking: low nibble is the even k, high nibble the odd k.
inline float h3_unpack_w4(uchar byte, uint k) {
    uint nibble = (k & 1u) ? uint(byte >> 4) : uint(byte & 0x0fu);
    return float(nibble);
}

struct w4a8_args {
    uint rows;        // M
    uint input_dim;   // K
    uint output_dim;  // N
    uint group_size;  // G, quantisation group along K
    uint groups;      // ceil(K / G)
    uint has_bias;
};

// A:  [M, K] BF16
// W:  [N, K/2] packed INT4 (little nibble first)
// S:  [N, groups] FP16 group scales
// Z:  [N, groups] UINT8 group zero points (0..15)
// Bias: [N] BF16, optional
// C:  [M, N] BF16
kernel void h3_linear_w4a8_bf16(
    device const ushort *a [[buffer(0)]],
    device const uchar *w [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const uchar *zeros [[buffer(3)]],
    device const ushort *bias [[buffer(4)]],
    device ushort *c [[buffer(5)]],
    constant w4a8_args &args [[buffer(6)]],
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
        // Stage the activation tile, converting BF16 to the MMA operand type.
        for (uint index = tid; index < H3_BM * H3_BK; index += H3_GEMM_THREADS) {
            uint m = index / H3_BK;
            uint kk = index % H3_BK;
            uint row = m0 + m;
            uint column = k0 + kk;
            a_tile[m][kk] = (row < args.rows && column < args.input_dim) ?
                half(h3_bf16_to_f32(a[row * args.input_dim + column])) : half(0.0);
        }
        // Dequantise the weight tile straight into threadgroup memory.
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
                float scale = float(scales[out_row * args.groups + group]);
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

    // Stage the accumulators, then write BF16 with the optional bias.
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
        float value = c_tile[m][n];
        if (args.has_bias) value += h3_bf16_to_f32(bias[column]);
        c[row * args.output_dim + column] = h3_f32_to_bf16(value);
    }
}
