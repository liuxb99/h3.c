// Spark R04-B: v2 MSL SDPA kernel for the H3 DiT.
//
// STATUS: NOT COMPILED. This session runs on an Android host with no Metal
// toolchain and no Mac worker authentication. The Mac commands that compile,
// create the pipelines and validate against the CPU reference are recorded in
// docs/spark/R04_METAL_KERNEL.md.
//
// What changed from v1 (shaders/spark/h3_sdpa_paged_rola_bf16.metal, R03-B)
// -------------------------------------------------------------------------
//  1. Separate K and V row tensors, matching the engine's own
//     [sequence, heads, head_dim] query/key/value buffers (h3_gpu_sdpa_bf16 in
//     h3_gpu.m). v1 required an interleaved KV page pool, which the engine
//     cannot produce without repacking. Paging is now an indirection on the row
//     base: logical block -> physical block -> H3_PAGE_TOKENS rows.
//  2. Page and compute tile are decoupled. A KV page is 64 tokens (the RoLA
//     routing granularity, SparkARRoLaConfig.block_size = 64), the compute tile
//     is 32 tokens, so threadgroup tiles can be padded (H3_HEAD_DIM + 8)
//     without exceeding the 32 KiB default limit. v1 had tile == page == 64
//     and no padding, i.e. guaranteed bank conflicts.
//  3. Vectorised access: one ushort4 load per lane for staged K/V rows, query
//     registers and the output store, with float4 accumulation. v1 issued
//     scalar loads and one simd_sum reduction per key.
//  4. Dense-tile fallback is a runtime mode of the same kernel
//     (use_page_table = 0 -> row base is the tile index, use_block_map = 0 ->
//     every block selected), so the dense and routed paths cannot drift.
//  5. Bounds handling is explicit: q rows past q_len and keys past kv_len are
//     skipped, and a masked key never enters the online-softmax recurrence
//     (v1 could evaluate exp(-inf - -inf) = NaN).
//
// Threadgroup budget:
//   k_tile 32 * 136 * 2 B =  8704 B
//   v_tile 32 * 136 * 2 B =  8704 B
//   total                = 17408 B  (< 32768 B default limit; room for a
//                                    double-buffered variant later)
//
// Layouts
//   q, k, v, out: [rows, heads, head_dim] BF16 in ushort storage
//   page_table:   [kv_blocks] uint, logical block -> physical block, or
//                 H3_PAGE_EVICTED. A physical block owns H3_PAGE_TOKENS
//                 consecutive rows, so an evicted or offloaded block can be
//                 dropped without repacking K/V.
//   block_map:    [heads, q_blocks, kv_blocks] uchar (RoLA routing), optional

#include <metal_stdlib>
using namespace metal;

#define H3_HEAD_DIM 128
#define H3_BLOCK_Q 32
#define H3_PAGE_TOKENS 64
#define H3_TILE_K 32
#define H3_THREADS 128
#define H3_SIMDGROUPS (H3_THREADS / 32)
#define H3_ROWS_PER_SIMDGROUP (H3_BLOCK_Q / H3_SIMDGROUPS)
#define H3_LANES 32
#define H3_DIMS_PER_LANE (H3_HEAD_DIM / H3_LANES)
#define H3_TILES_PER_PAGE (H3_PAGE_TOKENS / H3_TILE_K)
#define H3_K_STRIDE (H3_HEAD_DIM + 8)
#define H3_PAGE_EVICTED 0xffffffffu

inline float4 h3_bf16x4_to_f32(ushort4 value) {
    return as_type<float4>(uint4(value) << 16);
}

// Round-to-nearest-even BF16, matching h3_f32x4_to_bf16 in h3_shaders.metal.
inline ushort4 h3_f32x4_to_bf16(float4 value) {
    uint4 bits = as_uint(value);
    bits += uint4(0x7fffu) + ((bits >> 16) & uint4(1u));
    return as_type<ushort4>(bits >> 16);
}

struct spark_sdpa_args {
    uint q_len;
    uint kv_len;
    uint kv_blocks;      // ceil(kv_len / H3_PAGE_TOKENS)
    uint q_blocks;       // ceil(q_len / H3_BLOCK_Q)
    uint heads;
    uint use_page_table; // 0 = dense fallback (row base == tile * H3_TILE_K)
    uint use_block_map;  // 0 = all blocks selected
    float scale;
};

kernel void h3_spark_sdpa_v2(
    device const ushort *q [[buffer(0)]],
    device const ushort *k [[buffer(1)]],
    device const ushort *v [[buffer(2)]],
    device const uint *page_table [[buffer(3)]],
    device const uchar *block_map [[buffer(4)]],
    device ushort *out [[buffer(5)]],
    constant spark_sdpa_args &args [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],   // (q_block, head)
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint q_block = tgid.x;
    const uint head = tgid.y;
    const uint q_start = q_block * H3_BLOCK_Q;
    const uint d4 = lane * H3_DIMS_PER_LANE;

    threadgroup ushort k_tile[H3_TILE_K][H3_K_STRIDE];
    threadgroup ushort v_tile[H3_TILE_K][H3_K_STRIDE];

    // Per-row online-softmax state; lane owns dims d4 .. d4 + 3.
    float4 acc[H3_ROWS_PER_SIMDGROUP];
    float row_max[H3_ROWS_PER_SIMDGROUP];
    float row_sum[H3_ROWS_PER_SIMDGROUP];
    float4 q_reg[H3_ROWS_PER_SIMDGROUP];
    bool row_valid[H3_ROWS_PER_SIMDGROUP];

    for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
        uint current = q_start + sg * H3_ROWS_PER_SIMDGROUP + r;
        row_valid[r] = current < args.q_len;
        acc[r] = float4(0.0f);
        row_max[r] = -INFINITY;
        row_sum[r] = 0.0f;
        q_reg[r] = row_valid[r] ?
            h3_bf16x4_to_f32(
                *((device const ushort4 *)(q +
                  (current * args.heads + head) * H3_HEAD_DIM + d4)))
            : float4(0.0f);
    }

    const uint kv_tiles = (args.kv_len + H3_TILE_K - 1) / H3_TILE_K;
    for (uint tile = 0; tile < kv_tiles; tile++) {
        const uint block = tile / H3_TILES_PER_PAGE;
        if (args.use_block_map &&
            !block_map[(head * args.q_blocks + q_block) * args.kv_blocks +
                       block])
            continue;
        uint row_base;
        if (args.use_page_table) {
            uint page = page_table[block];
            if (page == H3_PAGE_EVICTED) continue;
            row_base = page * H3_PAGE_TOKENS +
                       (tile % H3_TILES_PER_PAGE) * H3_TILE_K;
        } else {
            row_base = tile * H3_TILE_K;
        }

        // Stage one 32-token K/V tile, 4 elements per iteration per thread.
        for (uint index = tid; index < H3_TILE_K * (H3_HEAD_DIM / 4);
             index += H3_THREADS) {
            uint token = index / (H3_HEAD_DIM / 4);
            uint column = (index % (H3_HEAD_DIM / 4)) * 4;
            // 32-bit arithmetic is enough while rows * heads * head_dim stays
            // below 2^32 elements (~600k rows at H3 shapes); widen to ulong
            // when the KV pool grows beyond that.
            // K/V buffers hold exactly kv_len rows: never stage a token past
            // the end, even though the compute loop would skip it.
            if (row_base + token >= args.kv_len) continue;
            uint offset = ((row_base + token) * args.heads + head) *
                          H3_HEAD_DIM + column;
            *((threadgroup ushort4 *)&k_tile[token][column]) =
                *((device const ushort4 *)(k + offset));
            *((threadgroup ushort4 *)&v_tile[token][column]) =
                *((device const ushort4 *)(v + offset));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint token = 0; token < H3_TILE_K; token++) {
            const uint key_row = tile * H3_TILE_K + token;
            if (key_row >= args.kv_len) continue;
            float4 k_reg = h3_bf16x4_to_f32(
                *((threadgroup const ushort4 *)&k_tile[token][d4]));
            float4 v_reg = h3_bf16x4_to_f32(
                *((threadgroup const ushort4 *)&v_tile[token][d4]));
            for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
                if (!row_valid[r]) continue;
                float score = simd_sum(dot(q_reg[r], k_reg)) * args.scale;
                // Online softmax; every lane derives the same scalars from the
                // broadcast reduction.
                float m_new = max(row_max[r], score);
                float correction = exp(row_max[r] - m_new);
                float weight = exp(score - m_new);
                row_sum[r] = row_sum[r] * correction + weight;
                row_max[r] = m_new;
                acc[r] = acc[r] * correction + weight * v_reg;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
        if (!row_valid[r]) continue;
        uint current = q_start + sg * H3_ROWS_PER_SIMDGROUP + r;
        float inverse = row_sum[r] > 0.0f ? 1.0f / row_sum[r] : 0.0f;
        *((device ushort4 *)(out +
           (current * args.heads + head) * H3_HEAD_DIM + d4)) =
            h3_f32x4_to_bf16(acc[r] * inverse);
    }
}
