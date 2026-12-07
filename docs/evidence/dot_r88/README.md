# R88 — reuse packed IQ1_S decode across 2 activation tokens

Opt-in H3_PACKED_METAL_TOKEN_PAIR=1 selects a separate Metal kernel that
gathers two neighboring activation rows per quant metadata/codebook
walk. Accumulations and reductions remain separate per token. The last
token is guarded for odd tile sizes; out-of-range rows are not loaded.
The original per-token path remains the default. No checkpoint precision,
LoRA, scheduler, VAE, or tensor dimension changes.

    bash docs/evidence/dot_r88/replay.sh
    bash docs/evidence/dot_r88/collect.sh

Same guarded 448×256×22 setup and reuse flags as R86. Assessment uses the
independent R80 sampled CPU oracle. MP4 and raw runtime taps remain local.

## Result

The complete native MP4 decoded as H.264/AAC, 448×256×22 at 24 fps.
The independent CPU oracle matched all 2,304 sampled final BF16 results
across 12 live operators and all six tiles; the maximum raw relative L2
was 1.34e-7. Wall 142.82 s, peak RSS 28.26 GB, physical footprint 10.43 GB.
The prior same-shape R86 replay was 137.57 s; no speedup is demonstrated
and the new kernel remains opt-in. Examined frames 0/5/11/16/21; pattern
noise still obscures any pilot, scene or natural motion, so visual FAIL.
The read-only Strata health and swap captures were unchanged.
