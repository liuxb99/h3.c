# R80 — live layer projection audit, matched compact FL2VA

Same 256×256×22 six-step pilot as R78. With H3_PACKED_ROW_AUDIT_DIR enabled, save eight **actual** input rows and a bounded subset of base-F32 / post-adapter-BF16 output values for four packed linears in blocks 0/25/49 at step 0. The CPU-side bridge already has these buffers; the tap does not add a GPU drain or allocate full weights. No external model was used for generation. All other runs leave the tap off.

The independent paired audit recomputes the packed projection from selected GGUF rows using the existing IQ1_S C scalar decoder and independent dot accumulation, then recreates the LoRA update from original adapter A and selected B rows. To identify representational differences, it separately dot-products the exact same native input with the corresponding bounded rows of the local original FL2VA source. Packed QKV grouped rows are mapped to the original per-head triplets; no row permutation is applied to the runtime or the adapter. This is a one-stage, same-input comparison, not a full dense forward reference. It cannot prove that model quantization is the sole visible failure or predict the result of an alternative checkpoint. Detailed tables include all measured stages and the byte counts.

No new weight download or full matrix expansion. MP4, large taps, and reference stay outside Git. 8080 health is read only. Local reruns use a fresh output directory.

    H3_R80_OUT="$PWD/.local-r80-packed-layer-check" bash docs/evidence/dot_r80/replay.sh
    H3_R80_OUT="$PWD/.local-r80-packed-layer-check" bash docs/evidence/dot_r80/audit.sh

Both native H.264/AAC pilots at 24 fps produced the 22 requested frames. Opened frames 0, 5, 11, 16 and 21 of both. There is no recognizable pilot or plausible motion, only chromatic patterns. **Visual FAIL.** This result does not support increasing render size; use it to localize the difference. Measured first-block QKV/FC2 are about 24%/51% relative L2 versus the original parent with the same input and adapter. The original rows were for the oracle, not a substitute checkpoint. The two render/tap hashes are not assumed stable across processes; see runtime.txt for actual comparison and identical read-only health.
