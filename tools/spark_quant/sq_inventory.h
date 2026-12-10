/* Spark R03-C: H3 DiT weight inventory and packed-memory estimates.
 *
 * Dimensions are the ones h3.c uses for the H3 DiT (h3_dit.c enum at the
 * commit named in docs/spark/R03_QUANT.md): HIDDEN 5376, HEADS 56,
 * HEAD_DIM 128, INNER 7168, FFN 14336, 50 blocks.
 */
#ifndef SQ_INVENTORY_H
#define SQ_INVENTORY_H

#include "sq_quant.h"

#include <stdio.h>

typedef struct {
    const char *name;
    uint64_t rows;
    uint64_t columns;
} sq_h3_weight;

#define SQ_H3_BLOCKS 50u
#define SQ_H3_WEIGHT_COUNT 4u

const sq_h3_weight *sq_h3_block_weights(void);
uint64_t sq_h3_block_elements(void);
uint64_t sq_h3_dit_elements(void);
uint64_t sq_h3_dit_row_scales(void); /* rows across all blocks */

/* Packed bytes for the whole DiT block stack in `format` (includes the
 * per-row fp32 scales for INT8 and any in-block scales). */
uint64_t sq_h3_packed_bytes(sq_format format);

/* Packed bytes for one weight matrix (rows x columns) in `format`. */
uint64_t sq_packed_bytes(sq_format format, uint64_t rows, uint64_t columns);

void sq_h3_inventory_report(FILE *out);

#endif /* SQ_INVENTORY_H */
