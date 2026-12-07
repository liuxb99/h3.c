# R83 — bounded token-row tiles for packed Metal linears

H3_PACKED_TOKEN_TILE=192 (requires the opt-in R81 shared BF16 host view) runs independent row spans through the same IQ1_S kernel, F32 bridge and adapter. The engine drains the BF16 producer once and reopens the consumer chain only after all spans. The low-memory boundary is the temporary packed dot-product input/output, not the full persistent BF16 hidden or attention tensors. The last partial tile uses its exact length. Only per-stage shared scratch and CPU bridge code changed; no weights, quantization, steps or product defaults changed. The previously instrumented row audit uses global row indices and records samples across tile boundaries.

    bash docs/evidence/dot_r83/replay.sh
    H3_R80_OUT="$PWD/.local-r83-token-tile" bash docs/evidence/dot_r80/audit.sh

This initial run uses 705 packed tokens: 192 + 192 + 192 + 129. A 22-frame pilot is not the full 124-frame acceptance. Elided stage bytes are a measured shape-based cap, not a whole-process peak or speed claim.

Widescreen check (same source, 448×256 only changes width relative to the small pilot): 1,137 packed tokens across six chunks. Eight evenly spaced token rows cover all six chunks including the tail.

    H3_R83_WIDTH=448 H3_R83_OUT="$PWD/.local-r83-wide-token-tile" bash docs/evidence/dot_r83/replay.sh
    H3_R80_OUT="$PWD/.local-r83-wide-token-tile" bash docs/evidence/dot_r80/audit.sh
    bash docs/evidence/dot_r83/collect.sh

Both real 22-frame H.264/AAC outputs completed at 24 fps and six model evaluations. Audited 12 projections and 2,304 output values per pilot. The 448-wide test directly samples all six tiles. The first block's FC1 work-output buffer cap was 22,020,096 B at both sizes instead of 80,855,040 B (256 wide) or 130,400,256 B (448 wide). This only caps one transient F32 sector. No clear process-peak or speed benefit at these small shapes. Opened frames 0, 5, 11, 16 and 21 in both videos. Colors remain repeated noise without a recognizable reference; **visual FAIL**. Weight files unchanged, Strata health byte-identical before/after, no service control. Do not label target scale or image quality accepted.
