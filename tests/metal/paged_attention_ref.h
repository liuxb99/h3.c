/* CPU reference for shaders/spark/h3_sdpa_paged_rola_bf16.metal. */
#ifndef H3_PAGED_ATTENTION_REF_H
#define H3_PAGED_ATTENTION_REF_H

#include <stdint.h>

/* Blocking constants must match the shaders' #defines.
 * v1: H3_BLOCK_Q / H3_BLOCK_K (page == compute tile == 64).
 * v2: H3_BLOCK_Q / H3_TILE_K (compute tile 32) with H3_PAGE_TOKENS (64) as the
 *     KV page and RoLA routing granularity. */
#define H3_REF_BLOCK_Q 32
#define H3_REF_BLOCK_K 64
#define H3_REF_PAGE_TOKENS 64
#define H3_REF_TILE_K 32
#define H3_REF_TILES_PER_PAGE (H3_REF_PAGE_TOKENS / H3_REF_TILE_K)
#define H3_REF_SIMDGROUPS 4
#define H3_REF_ROWS_PER_SIMDGROUP (H3_REF_BLOCK_Q / H3_REF_SIMDGROUPS)

typedef struct {
    int q_len;
    int kv_len;
    int heads;
    int head_dim;
    int kv_blocks;   /* logical KV blocks = pages */
    int q_blocks;
    int use_block_map;
    float scale;
    /* v2 only: 0 = dense fallback (logical block == physical page), so
     * page_table may be NULL. Ignored by the v1 reference. */
    int use_page_table;
} paged_ref_config;

/* Blocked implementation that mirrors the shader's loop order and per-row
 * online-softmax state. q and out are [q_len, heads, head_dim]; kv_pages is
 * [pages, BLOCK_K, 2, heads, head_dim]; block_map is [heads, q_blocks,
 * kv_blocks]. All tensors are float but are expected to hold BF16-rounded
 * values, exactly like the shader's ushort storage. */
void paged_attention_ref(const float *q, const float *kv_pages,
                         const uint32_t *page_table, const uint8_t *block_map,
                         float *out, const paged_ref_config *config);

/* v2: mirrors h3_spark_sdpa_v2. Separate K/V row tensors [rows, heads,
 * head_dim], 32-token compute tiles over 64-token pages, optional page table
 * (logical block -> physical block) and block map (dense fallback when off). */
void paged_attention_ref_v2(const float *q, const float *k, const float *v,
                            const uint32_t *page_table, const uint8_t *block_map,
                            float *out, const paged_ref_config *config);

/* Exact double-precision softmax over the same kept keys: the oracle. */
void paged_attention_oracle(const float *q, const float *kv_pages,
                            const uint32_t *page_table, const uint8_t *block_map,
                            float *out, const paged_ref_config *config);

/* Mean-pooled block scores, mirroring h3_rola_block_scores.
 * scores: [heads, q_blocks, kv_blocks]. */
void rola_block_scores_ref(const float *q, const float *k,
                           int q_len, int kv_len, int heads, int head_dim,
                           int q_blocks, int kv_blocks, float *scores);

/* Host-side block selection, mirroring build_rola_block_map() in
 * sparkstreamer/backends/minimax_h3/rola.py: keep every prefix block, then the
 * top-k of the remaining blocks (k = max(1, ceil(topk_ratio * video_blocks))),
 * then force the current block when requested. */
void rola_block_map_ref(const float *scores, int heads, int q_blocks,
                        int kv_blocks, int prefix_blocks, float topk_ratio,
                        int force_current_block, int current_key_start,
                        int q_len, uint8_t *block_map);

#endif
