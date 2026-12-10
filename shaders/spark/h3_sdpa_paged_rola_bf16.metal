// Spark R03-B prototype A: paged/evicted KV attention with RoLA block routing.
//
// STATUS: NOT COMPILED. This session runs on an Android host with no Metal
// toolchain and no Mac worker authentication. The file is a design prototype
// that must be compiled and validated on a Mac (see
// docs/spark/R03_METAL_BACKENDS.md for the exact command).
//
// House style follows h3_shaders.metal: BF16 lives in `ushort` storage with the
// h3_bf16_to_f32 / h3_f32_to_bf16 helpers, and the kernel is plain Metal
// Shading Language (no Metal 4 tensor APIs) so it can run on M3 as well as M5.
//
// Design
// ------
// The DiT in this engine attends over one packed [text | audio | video]
// sequence with full (non-causal) attention (h3_dit.c run_block ->
// h3_gpu_sdpa_bf16, h3_gpu.m:1448-1576). At the 1344x768x124 benchmark geometry
// the sequence is ~37.7k rows, so attention is quadratic and dominates.
//
// This prototype keeps the exact H3 semantics but changes the KV access
// pattern in three independent ways:
//   1. Paged KV: KV history is a pool of fixed 64-token pages. `page_table`
//      maps a logical block index to a physical page (UINT32_MAX = evicted).
//      A chunked / streaming scheduler can drop or offload old chunks without
//      repacking the whole KV tensor.
//   2. Eviction: a logical block whose page was evicted is skipped entirely.
//      Because the branch depends only on (head, q_block, kv_block), it is
//      uniform across the threadgroup and safe around barriers.
//   3. RoLA block map: an optional [heads, q_blocks, kv_blocks] uchar mask
//      produced by h3_rola_block_scores plus a host top-k selection, mirroring
//      SparkARRoLaConfig (topk_ratio 0.1, block_size 64, prefix dense) in
//      sparkstreamer/backends/minimax_h3/rola.py.
//
// The online-softmax recurrence (m, l, acc) is the standard FlashAttention
// formulation; the CPU reference in tests/metal/paged_attention_ref.c mirrors
// this file so the two can be compared on Android.
//
// Threadgroup budget (the hard limit is 32 KiB by default on Apple GPUs):
//   K tile 64 * 128 * 2 B = 16384 B
//   V tile 64 * 128 * 2 B = 16384 B
//   total                 = 32768 B  (exactly the default limit, no padding)
// A production version should double-buffer with BLOCK_K=32 and padded rows to
// avoid bank conflicts and stay under the limit on every GPU family.

#include <metal_stdlib>
using namespace metal;

#define H3_HEAD_DIM 128
#define H3_BLOCK_Q 32
#define H3_BLOCK_K 64
#define H3_THREADS 128
#define H3_SIMDGROUPS (H3_THREADS / 32)
#define H3_ROWS_PER_SIMDGROUP (H3_BLOCK_Q / H3_SIMDGROUPS)
#define H3_LANES 32
#define H3_DIMS_PER_LANE (H3_HEAD_DIM / H3_LANES)

inline float h3_bf16_to_f32(ushort value) {
    return as_type<float>(uint(value) << 16);
}

inline ushort h3_f32_to_bf16(float value) {
    uint bits = as_type<uint>(value);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return ushort(bits >> 16);
}

struct paged_attention_args {
    uint q_len;        // valid query rows
    uint kv_len;       // valid key/value rows
    uint kv_blocks;    // logical KV blocks (= pages)
    uint q_blocks;     // ceil(q_len / H3_BLOCK_Q)
    uint heads;
    uint use_block_map;
    float scale;
};

// Pooled block scores for RoLA routing.
//
// For every (head, q_block, kv_block) this computes the dot product of the
// mean-pooled query block and the mean-pooled key block. The host then keeps
// the prefix blocks plus the top-k blocks (k = ceil(topk_ratio * video_blocks)),
// exactly like build_rola_block_map() in rola.py. Selection stays on the host
// on purpose: at 590 q_blocks x 590 kv_blocks x 56 heads the sort costs a few
// milliseconds of CPU and it keeps device-side top-k out of the GPU kernel.
//
// q:      [q_len, heads, head_dim] BF16
// k:      [kv_len, heads, head_dim] BF16
// scores: [heads, q_blocks, kv_blocks] F32 (fully written, zero padded)
kernel void h3_rola_block_scores(
    device const ushort *q [[buffer(0)]],
    device const ushort *k [[buffer(1)]],
    device float *scores [[buffer(2)]],
    constant paged_attention_args &args [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],   // (q_block, head)
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint q_block = tgid.x;
    const uint head = tgid.y;
    threadgroup float q_pool[H3_HEAD_DIM];

    const uint q_start = min(q_block * H3_BLOCK_Q, args.q_len);
    const uint q_rows = min(H3_BLOCK_Q, args.q_len - q_start);

    // Pool the query block once per threadgroup; thread `lane` owns dims
    // lane, lane + 32, lane + 64, lane + 96.
    for (uint d = lane; d < H3_HEAD_DIM; d += H3_LANES) {
        float sum = 0.0f;
        for (uint r = 0; r < q_rows; r++) {
            uint row = q_start + r;
            sum += h3_bf16_to_f32(q[(row * args.heads + head) * H3_HEAD_DIM + d]);
        }
        q_pool[d] = q_rows ? sum / float(q_rows) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint kb = tid; kb < args.kv_blocks; kb += H3_THREADS) {
        uint k_start = min(kb * H3_BLOCK_K, args.kv_len);
        uint k_rows = min(H3_BLOCK_K, args.kv_len - k_start);
        float dot = 0.0f;
        for (uint d = lane; d < H3_HEAD_DIM; d += H3_LANES) {
            float k_sum = 0.0f;
            for (uint r = 0; r < k_rows; r++) {
                k_sum += h3_bf16_to_f32(
                    k[((k_start + r) * args.heads + head) * H3_HEAD_DIM + d]);
            }
            float k_pool = k_rows ? k_sum / float(k_rows) : 0.0f;
            dot += q_pool[d] * k_pool;
        }
        dot = simd_sum(dot);
        if (lane == 0)
            scores[(head * args.q_blocks + q_block) * args.kv_blocks + kb] = dot;
    }
}

// Paged, evicting, block-sparse SDPA.
//
// q:          [q_len, heads, head_dim] BF16
// kv_pages:   [pages, H3_BLOCK_K, 2, heads, head_dim] BF16 (K then V per token)
// page_table: [kv_blocks] uint, logical block -> physical page or UINT32_MAX
// block_map:  [heads, q_blocks, kv_blocks] uchar, optional RoLA mask
// out:        [q_len, heads, head_dim] BF16
//
// One threadgroup per (q_block, head). Each simdgroup owns
// H3_ROWS_PER_SIMDGROUP query rows and keeps one online-softmax state per row
// (acc[H3_ROWS_PER_SIMDGROUP][H3_DIMS_PER_LANE], m[], l[]), so the KV page is
// staged once per block and reused by all rows. The row mapping is
//   row = q_start + sg * H3_ROWS_PER_SIMDGROUP + r.
kernel void h3_sdpa_paged_rola_bf16(
    device const ushort *q [[buffer(0)]],
    device const ushort *kv_pages [[buffer(1)]],
    device const uint *page_table [[buffer(2)]],
    device const uchar *block_map [[buffer(3)]],
    device ushort *out [[buffer(4)]],
    constant paged_attention_args &args [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],   // (q_block, head)
    uint tid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    const uint q_block = tgid.x;
    const uint head = tgid.y;
    const uint q_start = q_block * H3_BLOCK_Q;

    threadgroup ushort k_tile[H3_BLOCK_K][H3_HEAD_DIM];
    threadgroup ushort v_tile[H3_BLOCK_K][H3_HEAD_DIM];

    // Per-row online-softmax state. acc[r][i] is dim lane + 32*i of row r.
    float acc[H3_ROWS_PER_SIMDGROUP][H3_DIMS_PER_LANE];
    float row_max[H3_ROWS_PER_SIMDGROUP];
    float row_sum[H3_ROWS_PER_SIMDGROUP];
    for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
        row_max[r] = -INFINITY;
        row_sum[r] = 0.0f;
        for (uint i = 0; i < H3_DIMS_PER_LANE; i++) acc[r][i] = 0.0f;
    }

    // Query registers are invariant across KV blocks.
    float q_reg[H3_ROWS_PER_SIMDGROUP][H3_DIMS_PER_LANE];
    bool row_valid[H3_ROWS_PER_SIMDGROUP];
    for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
        uint current = q_start + sg * H3_ROWS_PER_SIMDGROUP + r;
        row_valid[r] = current < args.q_len;
        for (uint i = 0; i < H3_DIMS_PER_LANE; i++) {
            uint d = lane + i * H3_LANES;
            q_reg[r][i] = row_valid[r] ?
                h3_bf16_to_f32(
                    q[(current * args.heads + head) * H3_HEAD_DIM + d]) : 0.0f;
        }
    }

    for (uint kb = 0; kb < args.kv_blocks; kb++) {
        if (args.use_block_map &&
            !block_map[(head * args.q_blocks + q_block) * args.kv_blocks + kb])
            continue;
        uint page = page_table[kb];
        if (page == 0xffffffffu) continue;   // evicted / outside the KV window

        // Stage K and V for this page. 128 threads copy 64 * 128 elements,
        // 64 elements per thread per tile.
        for (uint index = tid; index < H3_BLOCK_K * H3_HEAD_DIM;
             index += H3_THREADS) {
            uint token = index / H3_HEAD_DIM;
            uint d = index % H3_HEAD_DIM;
            // NOTE: 32-bit arithmetic is sufficient while pages * 64 * 2 *
            // heads * 128 < 2^32 elements (about 250k pages for H3 shapes);
            // widen to ulong when the KV pool grows beyond that.
            uint base = ((page * H3_BLOCK_K + token) * 2 * args.heads + head)
                        * H3_HEAD_DIM + d;
            k_tile[token][d] = kv_pages[base];
            v_tile[token][d] = kv_pages[base + args.heads * H3_HEAD_DIM];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint token = 0; token < H3_BLOCK_K; token++) {
            uint key_row = kb * H3_BLOCK_K + token;
            // V row is shared by all rows, load it once per lane.
            float v_reg[H3_DIMS_PER_LANE];
            for (uint i = 0; i < H3_DIMS_PER_LANE; i++)
                v_reg[i] = h3_bf16_to_f32(v_tile[token][lane + i * H3_LANES]);

            for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
                if (!row_valid[r]) continue;
                float score;
                if (key_row >= args.kv_len) {
                    score = -INFINITY;
                } else {
                    float partial = 0.0f;
                    for (uint i = 0; i < H3_DIMS_PER_LANE; i++)
                        partial += q_reg[r][i] *
                            h3_bf16_to_f32(k_tile[token][lane + i * H3_LANES]);
                    score = simd_sum(partial) * args.scale;
                }
                // A fully masked key (tail or evicted) must not reach the
                // recurrence: with row_max == -infinity it would evaluate
                // exp(-inf - -inf) = NaN. h3_rola_block_scores can select a
                // block whose keys are all beyond kv_len, so this is real.
                if (score == -INFINITY) continue;
                // Online softmax. Every lane computes the same scalars from the
                // broadcast reduction, so m and l stay identical across lanes.
                float m_new = max(row_max[r], score);
                float correction = exp(row_max[r] - m_new);
                float weight = exp(score - m_new);
                row_sum[r] = row_sum[r] * correction + weight;
                row_max[r] = m_new;
                for (uint i = 0; i < H3_DIMS_PER_LANE; i++)
                    acc[r][i] = acc[r][i] * correction + weight * v_reg[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint r = 0; r < H3_ROWS_PER_SIMDGROUP; r++) {
        if (!row_valid[r]) continue;
        uint current = q_start + sg * H3_ROWS_PER_SIMDGROUP + r;
        float inverse = row_sum[r] > 0.0f ? 1.0f / row_sum[r] : 0.0f;
        for (uint i = 0; i < H3_DIMS_PER_LANE; i++) {
            uint d = lane + i * H3_LANES;
            out[(current * args.heads + head) * H3_HEAD_DIM + d] =
                h3_f32_to_bf16(acc[r][i] * inverse);
        }
    }
}
