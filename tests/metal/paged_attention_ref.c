#include "paged_attention_ref.h"
#include "proto_common.h"

#include <float.h>
#include <math.h>
#include <string.h>

#define EVICTED 0xffffffffu

static int kept_block(const uint8_t *block_map, const uint32_t *page_table,
                      int use_block_map, int head, int q_block, int kv_block,
                      int q_blocks, int kv_blocks) {
    if (use_block_map &&
        !block_map[(head * q_blocks + q_block) * kv_blocks + kv_block])
        return 0;
    return page_table[kv_block] != EVICTED;
}

/* Address of token `token`'s K (slot 0) or V (slot 1) inside a page. */
static size_t kv_offset(int page, int token, int slot, int head, int heads,
                        int head_dim) {
    return (((size_t)page * H3_REF_BLOCK_K + (size_t)token) * 2 * (size_t)heads +
            (size_t)head) * (size_t)head_dim + (size_t)slot * (size_t)heads *
            (size_t)head_dim;
}

void paged_attention_ref(const float *q, const float *kv_pages,
                         const uint32_t *page_table, const uint8_t *block_map,
                         float *out, const paged_ref_config *config) {
    const int q_len = config->q_len;
    const int kv_len = config->kv_len;
    const int heads = config->heads;
    const int head_dim = config->head_dim;
    const int q_blocks = config->q_blocks;
    const int kv_blocks = config->kv_blocks;
    const int use_block_map = config->use_block_map;
    const float scale = config->scale;

    float *k_tile = malloc(sizeof(float) * H3_REF_BLOCK_K * head_dim);
    float *v_tile = malloc(sizeof(float) * H3_REF_BLOCK_K * head_dim);
    float *acc = malloc(sizeof(float) * head_dim);
    if (!k_tile || !v_tile || !acc) abort();

    for (int q_block = 0; q_block < q_blocks; q_block++) {
        for (int head = 0; head < heads; head++) {
            /* Same row mapping as the shader:
             * row = q_start + simdgroup * ROWS_PER_SIMDGROUP + r. */
            for (int sg = 0; sg < H3_REF_SIMDGROUPS; sg++) {
                for (int r = 0; r < H3_REF_ROWS_PER_SIMDGROUP; r++) {
                    int row = q_block * H3_REF_BLOCK_Q +
                              sg * H3_REF_ROWS_PER_SIMDGROUP + r;
                    if (row >= q_len) continue;
                    const float *q_row =
                        q + ((size_t)row * heads + head) * head_dim;
                    float row_max = -INFINITY;
                    float row_sum = 0.0f;
                    for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;

                    for (int kb = 0; kb < kv_blocks; kb++) {
                        if (!kept_block(block_map, page_table, use_block_map,
                                        head, q_block, kb, q_blocks, kv_blocks))
                            continue;
                        int page = (int)page_table[kb];
                        /* Stage the K/V page exactly like the threadgroup tile. */
                        for (int token = 0; token < H3_REF_BLOCK_K; token++) {
                            for (int d = 0; d < head_dim; d++) {
                                k_tile[token * head_dim + d] =
                                    kv_pages[kv_offset(page, token, 0, head,
                                                       heads, head_dim) + d];
                                v_tile[token * head_dim + d] =
                                    kv_pages[kv_offset(page, token, 1, head,
                                                       heads, head_dim) + d];
                            }
                        }
                        for (int token = 0; token < H3_REF_BLOCK_K; token++) {
                            int key_row = kb * H3_REF_BLOCK_K + token;
                            float score;
                            if (key_row >= kv_len) {
                                score = -INFINITY;
                            } else {
                                float dot = 0.0f;
                                for (int d = 0; d < head_dim; d++)
                                    dot += q_row[d] * k_tile[token * head_dim + d];
                                score = dot * scale;
                            }
                            /* Mirror the shader: a fully masked key must
                             * not enter the recurrence (it would produce
                             * exp(-inf - -inf) = NaN). */
                            if (score == -INFINITY) continue;
                            float m_new = fmaxf(row_max, score);
                            float correction = expf(row_max - m_new);
                            float weight = expf(score - m_new);
                            row_sum = row_sum * correction + weight;
                            row_max = m_new;
                            for (int d = 0; d < head_dim; d++)
                                acc[d] = acc[d] * correction +
                                         weight * v_tile[token * head_dim + d];
                        }
                    }
                    float inverse = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
                    float *out_row =
                        out + ((size_t)row * heads + head) * head_dim;
                    for (int d = 0; d < head_dim; d++)
                        out_row[d] = proto_bf16_round(acc[d] * inverse);
                }
            }
        }
    }
    free(k_tile);
    free(v_tile);
    free(acc);
}

void paged_attention_ref_v2(const float *q, const float *k, const float *v,
                            const uint32_t *page_table, const uint8_t *block_map,
                            float *out, const paged_ref_config *config) {
    const int q_len = config->q_len;
    const int kv_len = config->kv_len;
    const int heads = config->heads;
    const int head_dim = config->head_dim;
    const int q_blocks = config->q_blocks;
    const int kv_blocks = config->kv_blocks;
    const int use_block_map = config->use_block_map;
    const int use_page_table = config->use_page_table;
    const float scale = config->scale;
    const int kv_tiles = (kv_len + H3_REF_TILE_K - 1) / H3_REF_TILE_K;

    float *k_tile = malloc(sizeof(float) * H3_REF_TILE_K * head_dim);
    float *v_tile = malloc(sizeof(float) * H3_REF_TILE_K * head_dim);
    float *acc = malloc(sizeof(float) * head_dim);
    if (!k_tile || !v_tile || !acc) abort();

    for (int q_block = 0; q_block < q_blocks; q_block++) {
        for (int head = 0; head < heads; head++) {
            for (int sg = 0; sg < H3_REF_SIMDGROUPS; sg++) {
                for (int r = 0; r < H3_REF_ROWS_PER_SIMDGROUP; r++) {
                    int row = q_block * H3_REF_BLOCK_Q +
                              sg * H3_REF_ROWS_PER_SIMDGROUP + r;
                    if (row >= q_len) continue;
                    const float *q_row =
                        q + ((size_t)row * heads + head) * head_dim;
                    float row_max = -INFINITY;
                    float row_sum = 0.0f;
                    for (int d = 0; d < head_dim; d++) acc[d] = 0.0f;

                    for (int tile = 0; tile < kv_tiles; tile++) {
                        int block = tile / H3_REF_TILES_PER_PAGE;
                        if (use_block_map &&
                            !block_map[(head * q_blocks + q_block) * kv_blocks +
                                       block])
                            continue;
                        int row_base;
                        if (use_page_table) {
                            int page = (int)page_table[block];
                            if (page == (int)EVICTED) continue;
                            row_base = page * H3_REF_PAGE_TOKENS +
                                       (tile % H3_REF_TILES_PER_PAGE) * H3_REF_TILE_K;
                        } else {
                            row_base = tile * H3_REF_TILE_K;
                        }
                        for (int token = 0; token < H3_REF_TILE_K; token++) {
                            /* Mirror the shader: K/V hold exactly kv_len rows,
                             * so a token past the end is never read. */
                            if (row_base + token >= kv_len) continue;
                            size_t offset = (size_t)(row_base + token) * heads *
                                            head_dim + (size_t)head * head_dim;
                            for (int d = 0; d < head_dim; d++) {
                                k_tile[token * head_dim + d] = k[offset + d];
                                v_tile[token * head_dim + d] = v[offset + d];
                            }
                        }
                        for (int token = 0; token < H3_REF_TILE_K; token++) {
                            int key_row = tile * H3_REF_TILE_K + token;
                            if (key_row >= kv_len) continue;
                            float dot = 0.0f;
                            for (int d = 0; d < head_dim; d++)
                                dot += q_row[d] * k_tile[token * head_dim + d];
                            float score = dot * scale;
                            float m_new = fmaxf(row_max, score);
                            float correction = expf(row_max - m_new);
                            float weight = expf(score - m_new);
                            row_sum = row_sum * correction + weight;
                            row_max = m_new;
                            for (int d = 0; d < head_dim; d++)
                                acc[d] = acc[d] * correction +
                                         weight * v_tile[token * head_dim + d];
                        }
                    }
                    float inverse = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
                    float *out_row =
                        out + ((size_t)row * heads + head) * head_dim;
                    for (int d = 0; d < head_dim; d++)
                        out_row[d] = proto_bf16_round(acc[d] * inverse);
                }
            }
        }
    }
    free(k_tile);
    free(v_tile);
    free(acc);
}

void paged_attention_oracle(const float *q, const float *kv_pages,
                            const uint32_t *page_table, const uint8_t *block_map,
                            float *out, const paged_ref_config *config) {
    const int q_len = config->q_len;
    const int kv_len = config->kv_len;
    const int heads = config->heads;
    const int head_dim = config->head_dim;
    const int q_blocks = config->q_blocks;
    const int kv_blocks = config->kv_blocks;
    const int use_block_map = config->use_block_map;
    const float scale = config->scale;

    double *scores = malloc(sizeof(double) * (size_t)kv_len);
    if (!scores) abort();
    for (int row = 0; row < q_len; row++) {
        for (int head = 0; head < heads; head++) {
            const float *q_row =
                q + ((size_t)row * heads + head) * head_dim;
            int q_block = row / H3_REF_BLOCK_Q;
            double maximum = -DBL_MAX;
            for (int key_row = 0; key_row < kv_len; key_row++) {
                int kb = key_row / H3_REF_BLOCK_K;
                scores[key_row] = -DBL_MAX;
                if (!kept_block(block_map, page_table, use_block_map, head,
                                q_block, kb, q_blocks, kv_blocks))
                    continue;
                int page = (int)page_table[kb];
                int token = key_row % H3_REF_BLOCK_K;
                double dot = 0.0;
                for (int d = 0; d < head_dim; d++)
                    dot += (double)q_row[d] *
                           (double)kv_pages[kv_offset(page, token, 0, head,
                                                      heads, head_dim) + d];
                scores[key_row] = dot * (double)scale;
                if (scores[key_row] > maximum) maximum = scores[key_row];
            }
            double sum = 0.0;
            double *weights = malloc(sizeof(double) * (size_t)kv_len);
            if (!weights) abort();
            for (int key_row = 0; key_row < kv_len; key_row++) {
                weights[key_row] = scores[key_row] == -DBL_MAX ?
                    0.0 : exp(scores[key_row] - maximum);
                sum += weights[key_row];
            }
            float *out_row =
                out + ((size_t)row * heads + head) * head_dim;
            for (int d = 0; d < head_dim; d++) {
                double value = 0.0;
                for (int key_row = 0; key_row < kv_len; key_row++) {
                    if (weights[key_row] == 0.0) continue;
                    int kb = key_row / H3_REF_BLOCK_K;
                    int page = (int)page_table[kb];
                    int token = key_row % H3_REF_BLOCK_K;
                    value += weights[key_row] *
                        (double)kv_pages[kv_offset(page, token, 1, head,
                                                   heads, head_dim) + d];
                }
                out_row[d] = proto_bf16_round(
                    (float)(sum > 0.0 ? value / sum : 0.0));
            }
            free(weights);
        }
    }
    free(scores);
}

void rola_block_scores_ref(const float *q, const float *k,
                           int q_len, int kv_len, int heads, int head_dim,
                           int q_blocks, int kv_blocks, float *scores) {
    float *q_pool = malloc(sizeof(float) * (size_t)head_dim);
    float *k_pool = malloc(sizeof(float) * (size_t)head_dim);
    if (!q_pool || !k_pool) abort();
    for (int head = 0; head < heads; head++) {
        for (int qb = 0; qb < q_blocks; qb++) {
            int q_start = qb * H3_REF_BLOCK_Q;
            int q_rows = q_len - q_start < H3_REF_BLOCK_Q ?
                         q_len - q_start : H3_REF_BLOCK_Q;
            if (q_rows < 0) q_rows = 0;
            for (int d = 0; d < head_dim; d++) {
                double sum = 0.0;
                for (int r = 0; r < q_rows; r++)
                    sum += (double)q[((size_t)(q_start + r) * heads + head) *
                                     head_dim + d];
                q_pool[d] = q_rows ? (float)(sum / q_rows) : 0.0f;
            }
            for (int kb = 0; kb < kv_blocks; kb++) {
                int k_start = kb * H3_REF_BLOCK_K;
                int k_rows = kv_len - k_start < H3_REF_BLOCK_K ?
                             kv_len - k_start : H3_REF_BLOCK_K;
                if (k_rows < 0) k_rows = 0;
                double dot = 0.0;
                for (int d = 0; d < head_dim; d++) {
                    double sum = 0.0;
                    for (int r = 0; r < k_rows; r++)
                        sum += (double)k[((size_t)(k_start + r) * heads + head) *
                                         head_dim + d];
                    k_pool[d] = k_rows ? (float)(sum / k_rows) : 0.0f;
                    dot += (double)q_pool[d] * (double)k_pool[d];
                }
                scores[((size_t)head * q_blocks + qb) * kv_blocks + kb] =
                    (float)dot;
            }
        }
    }
    free(q_pool);
    free(k_pool);
}

void rola_block_map_ref(const float *scores, int heads, int q_blocks,
                        int kv_blocks, int prefix_blocks, float topk_ratio,
                        int force_current_block, int current_key_start,
                        int q_len, uint8_t *block_map) {
    (void)q_len;
    memset(block_map, 0, (size_t)heads * q_blocks * kv_blocks);
    int video_blocks = kv_blocks - prefix_blocks;
    if (video_blocks < 0) video_blocks = 0;
    int keep = video_blocks ?
        (int)(topk_ratio * video_blocks) : 0;
    if (keep < 1 && video_blocks) keep = 1;
    if (keep > video_blocks) keep = video_blocks;

    uint8_t *taken = malloc((size_t)(video_blocks ? video_blocks : 1));
    if (!taken) abort();
    for (int head = 0; head < heads; head++) {
        for (int qb = 0; qb < q_blocks; qb++) {
            uint8_t *row = block_map +
                ((size_t)head * q_blocks + qb) * kv_blocks;
            for (int kb = 0; kb < prefix_blocks && kb < kv_blocks; kb++)
                row[kb] = 1;
            memset(taken, 0, (size_t)(video_blocks ? video_blocks : 1));
            for (int pick = 0; pick < keep; pick++) {
                int best = -1;
                float best_score = -INFINITY;
                for (int index = 0; index < video_blocks; index++) {
                    if (taken[index]) continue;
                    float value = scores[((size_t)head * q_blocks + qb) *
                                         kv_blocks + prefix_blocks + index];
                    if (best < 0 || value > best_score) {
                        best = index;
                        best_score = value;
                    }
                }
                if (best < 0) break;
                taken[best] = 1;
                row[prefix_blocks + best] = 1;
            }
            if (force_current_block && current_key_start < kv_blocks *
                                               H3_REF_BLOCK_K) {
                for (int tile = 0; tile < q_blocks; tile++) {
                    int start = current_key_start + tile * H3_REF_BLOCK_K;
                    int end = current_key_start +
                              (tile + 1) * H3_REF_BLOCK_K - 1;
                    int first = start / H3_REF_BLOCK_K;
                    int last = end / H3_REF_BLOCK_K;
                    if (first >= kv_blocks) first = kv_blocks - 1;
                    if (last >= kv_blocks) last = kv_blocks - 1;
                    row[first] = 1;
                    row[last] = 1;
                }
            }
        }
    }
    free(taken);
}
