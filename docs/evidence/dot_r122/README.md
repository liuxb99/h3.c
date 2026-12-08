# R122 — isolated adapter-strength control, not an alternate release recipe

Use the R119 binary and existing native IQ1_S DiT with the installed
Q4 TE and the same Pika FL2VA adapter, same reference images, matched
text fixture, initial noise, seed, six re-noise updates and canvas.
Reduce the already-loaded adapter multiplier from 1.0 to 0.5 for
one guarded A/B. The installed adapter header records alpha folded into
B, a baked scale of 1.0, and the official base revision. No checkpoint
change, Q4_K DiT use, or change to the default.

```sh
bash docs/evidence/dot_r119/build.sh
bash docs/evidence/dot_r122/replay.sh renoise
python3 docs/evidence/dot_r122/compare.py .local-r119-smoke-locked-renoise \
  .local-r122-smoke-locked-renoise "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
```

All five controlled pre-model arrays were byte-identical, including
both anchor rows. The half-strength run logged 208 of 208 adapter
pairs. Separately verified actual 256² × 22 H.264/AAC; 61.41 s,
max RSS 30,165,696,512 B, peak footprint 10,702,264,472 B.
Read-only 8080 health and swap matched exactly.

Changing strength altered the first 43,008-value video head by
1.956% relative RMS and terminal latent by 0.721%. All five actual
images still contain chroma noise; no recognizable subject or scene.
Reference RGB PSNR changed by under 0.005 dB per sample, a diagnostic
not a quality score. **Visual FAIL for both.** Do not promote half
strength or infer causation for all adapter stages from this test.
