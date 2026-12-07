# R86 — projection-lifetime Metal activation staging

Opt-in H3_PACKED_F32_STAGE_REUSE=1 retains one shared F32 Metal input
buffer per packed projection, bounded by the existing tile, instead of
allocating a shared input buffer for every tile. The underlying synchronous
matmul and consumer finish before reuse, and the exact active count is reset
for the shorter tail. The existing exact size check remains in the kernel
bridge. The shared-input owner releases on success and on tile failure.
No model tensor, precision, or schedule changes; no additional cache across
projections.

    bash docs/evidence/dot_r86/replay.sh
    bash docs/evidence/dot_r86/collect.sh

Same 448×256×22 as R84 with the R84 reuse flag, existing IQ1_S,
TE Q4 and matching FL2VA LoRA. R84 timing is a historical comparison
only. Large run files reside outside Git. No Q4_K DiT substitution.

## Real replay

Recorded one 4,128,768-byte shared FC1 input allocation instead of six
for the 1,137-token projection; the live audit sampled all six tiles, and
2,304/2,304 post-adapter BF16 values matched the CPU oracle. Complete
H.264/AAC clip: 137.57 s, 28.26 GB RSS, 10.74 GB physical footprint.
Different run conditions and no repeated A/B: neither speedup nor whole-
process memory savings has been established. Frames 0/5/11/16/21 inspected:
colorful periodic noise, no pilot or coherent movement, visual FAIL.
Read-only Strata health and swap unchanged.
