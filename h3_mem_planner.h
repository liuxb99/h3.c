#ifndef H3_MEM_PLANNER_H
#define H3_MEM_PLANNER_H

#include <stddef.h>

/* Clean-room budget-residency planner for the SSD-streaming DiT path.
 * Given a GiB budget flag and (optionally) the unified-memory governor's
 * live headroom, it decides how many DiT blocks stay GPU-resident while
 * the rest stream through the ring.  It never launches, kills, or modifies
 * anything; the governor call is a read-only status snapshot. */

typedef struct {
    int budget_gib;
    unsigned active_blocks;
    unsigned total_blocks;
    size_t block_weight_bytes;
    double block_gib;
    double ring_gib;
    double overhead_gib;
    /* Read-only governor view.  reachable = the status poll succeeded. */
    int governor_reachable;
    double governor_phys_gib;
    double governor_free_gib;
    double governor_inactive_gib;
    double governor_wired_gib;
    double governor_compressed_gib;
    double governor_swap_gib;
    double governor_headroom_gib;
    /* Plan output: blocks [0 .. resident_blocks) of the active set stay
     * resident; the remaining streamed actives use the prefetch ring. */
    unsigned resident_blocks;
    unsigned stream_blocks;
    double resident_gib;
    double headroom_left_gib;
    char note[192];
} h3_mem_plan;

void h3_mem_plan_init(h3_mem_plan *plan);

/* Poll the governor status endpoint (default http://127.0.0.1:8095/status,
 * bearer token from H3_RGOV_TOKEN or ~/AI/workbench/governor/rgov.json).
 * Returns 1 when a parsable snapshot arrived, 0 when the governor is
 * unreachable (the plan then falls back to the flag budget alone).
 * Disabled entirely when H3_RGOV_OFF is set. */
int h3_mem_plan_governor(h3_mem_plan *plan, char *error, size_t error_size);

/* Pure arithmetic plan.  block_weight_bytes is the on-disk BF16 weight
 * footprint of one DiT residual block (all four matrices). */
void h3_mem_plan_compute(h3_mem_plan *plan, int budget_gib,
                         unsigned active_blocks, unsigned total_blocks,
                         size_t block_weight_bytes, unsigned ring_slots);

/* Human-readable resident/stream plan table on stdout. */
void h3_mem_plan_print(const h3_mem_plan *plan);

#endif
