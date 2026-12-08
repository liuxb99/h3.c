# R125 — test whether the actual last knot can recover a known scene

The full-resolution free run does not generate a recognizable scene.
This narrower causal diagnostic supplies the VAE-encoded existing
pilot still repeated to 7 latent frames. It applies actual seeded noise
at the final video sigma 1/3 before running only that last denoiser
evaluation, with the actual compatible audio latent captured at the
same evaluation of R124. Exact frozen Q4 TE text and both FL2VA anchors
are preserved. The new diagnostic refuses activation without both
input streams, native Pika head sign and sampler traces. Final-state
and resource checks are independent. Defaults are unchanged.

```sh
bash docs/evidence/dot_r125/build.sh
make -j2 h3_dot_r121_vae
bash docs/evidence/dot_r125/prepare.sh
bash docs/evidence/dot_r125/replay.sh renoise
python3 docs/evidence/dot_r125/audit.py .local-r125-input .local-r125-smoke-locked-renoise
bash docs/evidence/dot_r125/decode.sh
python3 docs/evidence/dot_r121/review.py .local-r125-teacher-decode \
  "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png" \
  .local-r125-smoke-locked-renoise/matched.mp4
```

**Actual result:** both raw inputs matched byte for byte. The one-step
cut exported a real 256×256, 22-frame, 24fps H.264/AAC clip in 19.50 s;
max RSS 30,181,081,088 B and physical footprint 10,745,125,232 B.
Independent terminal arithmetic matches within 1.18e-7. With respect
to the known scene latent, the last-step model output worsened RMS
error 0.50179 → 0.53232 (+6.08%). Its head direction had cosine
−0.052 to the ideal correction. Offline sign reversal still worsens
RMS to 0.51706; it is not an end-to-end output or a fix.

The actual rendered pre/post frames 0/11/21 preserve the already-supplied
helmet but have conspicuous chroma noise; post RGB PSNR falls
14.684/13.133/13.749 → 14.232/12.618/13.219 dB. This is not restored
visual quality or generated motion. In review JSON, clean0 is the
noised known image, clean2 is the R124 free-run terminal, and terminal
is this teacher prediction. The private source, pre/post sheet and
MP4 stay local. The R121 direct decoder reproduced the actual teacher
MP4 within 35.85–36.55 dB. Health and swap captures exact for encode,
inference and read-back. No large download or alternate checkpoint.

This is a repeated still with a single noise realization, not population
quality evidence. It refutes a universally effective final-step recovery
claim, but does not yet isolate checkpoint quantization from the native
conditioning graph or determine whether the same holds for moving latents.
