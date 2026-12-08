# R133 — controlled native clip after applying projection scalars

R132 fitted 12 operator scalars at the earlier teacher knot and
tested them on real later-knot activations. Here one guarded opt-in
applies those same scalars to the finished BF16 outputs of the
corresponding packed projections after their original Pika LoRA,
at every step. It does not change the on-disk packed checkpoint,
load original-weight tensors into native inference, use Q4_K DiT,
or alter the default. The table is strictly bounded and requires
packed IQ1_S, Pika adapter and sampler diagnostic taps. The exact
same binary runs a feature-off control with fixed original anchors,
text, schedule, seed and source files.

```sh
bash docs/evidence/dot_r133/build.sh
bash docs/evidence/dot_r133/replay.sh renoise
bash docs/evidence/dot_r133/replay.sh control
```

The scalar values are frozen from R132, without fitting on either
native free trajectory. This is not testing per-column corrections
or the residual that remains (especially first-block FC2). Do not
attribute visual improvements or failures to a different quantized
checkpoint: both clips use the identical installed IQ1_S GGUF.

Actual H.264/AAC 256×256, 22-frame six-step both arms. Same-binary
option-off MP4 is byte-identical to the unadjusted R126 result.
Initial modality/conditioning arrays included in the comparator
match bit for bit. The adjustment changes the first head by 38.44%
relative RMS and the terminal latent by 11.68%. RGB PSNR rises
0.10–0.17 dB at the five sampled positions, but all actual output
frames are still an unrecognizable moving color mosaic. **Visual
FAIL**, despite a measurable intervention. Do not promote or try
another arbitrary scalar sweep.

Native run 58.75 s adjusted vs 58.63 s off, 30,182,883,328 vs
30,165,696,512 B max RSS, 10,750,941,600 vs 10,703,919,280 B
peak physical footprint. Read-only 8080 health and swap match.
