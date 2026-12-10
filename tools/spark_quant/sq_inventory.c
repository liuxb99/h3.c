/* Spark R03-C: H3 DiT weight inventory and packed-memory estimates. */
#include "sq_inventory.h"

#include <inttypes.h>

/* H3 DiT block projections, from h3_dit.c (HIDDEN 5376, INNER 7168,
 * FFN 14336):
 *   qkv : [INNER*3, HIDDEN]   (grouped Q/K/V projection)
 *   out : [HIDDEN, INNER]    (attention output projection)
 *   fc1 : [FFN*2, HIDDEN]    (gate/up SwiGLU)
 *   fc2 : [HIDDEN, FFN]
 */
static const sq_h3_weight g_weights[SQ_H3_WEIGHT_COUNT] = {
    {"qkv", 3u * 7168u, 5376u},
    {"attn_out", 5376u, 7168u},
    {"fc1", 2u * 14336u, 5376u},
    {"fc2", 5376u, 14336u},
};

const sq_h3_weight *sq_h3_block_weights(void) { return g_weights; }

uint64_t sq_h3_block_elements(void) {
    uint64_t total = 0;
    for (unsigned i = 0; i < SQ_H3_WEIGHT_COUNT; i++)
        total += g_weights[i].rows * g_weights[i].columns;
    return total;
}

uint64_t sq_h3_dit_elements(void) {
    return sq_h3_block_elements() * SQ_H3_BLOCKS;
}

uint64_t sq_h3_dit_row_scales(void) {
    uint64_t rows = 0;
    for (unsigned i = 0; i < SQ_H3_WEIGHT_COUNT; i++) rows += g_weights[i].rows;
    return rows * SQ_H3_BLOCKS;
}

uint64_t sq_packed_bytes(sq_format format, uint64_t rows, uint64_t columns) {
    const sq_format_info *info = sq_format_get(format);
    uint64_t blocks_per_row, blocks;
    if (!info || columns % info->block_elems) return 0;
    blocks_per_row = columns / info->block_elems;
    blocks = blocks_per_row * rows;
    return blocks * info->block_bytes +
           (info->needs_row_scale ? rows * sizeof(float) : 0);
}

uint64_t sq_h3_packed_bytes(sq_format format) {
    uint64_t total = 0;
    for (unsigned i = 0; i < SQ_H3_WEIGHT_COUNT; i++)
        total += sq_packed_bytes(format, g_weights[i].rows, g_weights[i].columns);
    return total * SQ_H3_BLOCKS;
}

static void print_size(FILE *out, uint64_t bytes) {
    fprintf(out, "%8.2f GiB", (double)bytes / (1024.0 * 1024.0 * 1024.0));
}

void sq_h3_inventory_report(FILE *out) {
    uint64_t elements = sq_h3_dit_elements();
    uint64_t bf16 = elements * 2u;
    fprintf(out, "H3 DiT block weights: %" PRIu64
                 " parameters (%u blocks x %" PRIu64 ")\n",
            elements, SQ_H3_BLOCKS, sq_h3_block_elements());
    fprintf(out, "  row scales (INT8): %" PRIu64 " rows\n",
            sq_h3_dit_row_scales());
    fprintf(out, "  %-12s", "bf16");
    print_size(out, bf16);
    fprintf(out, "  100.0%%  (baseline)\n");
    for (int f = 0; f < SQ_FMT_COUNT; f++) {
        sq_format format = (sq_format)f;
        const sq_format_info *info = sq_format_get(format);
        uint64_t bytes = sq_h3_packed_bytes(format);
        fprintf(out, "  %-12s", info->name);
        print_size(out, bytes);
        fprintf(out, "  %5.1f%%  (%.2fx smaller)\n",
                100.0 * (double)bytes / (double)bf16,
                (double)bf16 / (double)bytes);
    }
}
