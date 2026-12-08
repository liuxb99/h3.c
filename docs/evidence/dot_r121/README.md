# R121 — diagnose the missing scene before mux, using real latent taps

The 1344×768×124 run passes only the format gates. This experiment uses
the captured 256²×22 reference test from R117, not another synthesis run.
Decode with the identical native video VAE: repeated observed still
latent (decoder-positive control); initial noise (negative control);
clean prediction at evaluation indices 0 and 2 reconstructed from the
actual latent and raw head; and the exact terminal latent. Each volume
contains 43,008 normalized float32 samples; no full model expansion.
For intermediate rows the replay applies the independently validated
`x_clean = x_current + sigma * velocity` without adding fresh noise.

```sh
make -j2 h3_dot_r121_vae
bash docs/evidence/dot_r121/replay.sh
python3 docs/evidence/dot_r121/review.py .local-r121-clean-decode \
  "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png" \
  .local-r117-smoke-sampler-v4/matched.mp4
```

Five full 22-frame diagnostic decodes, saving raw RGB frames 0/11/21,
completed in 5.48 s; max RSS 10,570,956,800 B and peak physical footprint
10,987,003,992 B. The read-only 8080 health and swap snapshots match.
The real anchor remains recognizably a pilot (31.96 dB first frame),
with some drift in brightness on later repeated-sample frames. Pure
noise, the two real predicted clean states, and the real terminal state
all show colored noise, no discernible scene. The terminal latent
standalone native decode reproduces the noise in the real H.264 within
34.48–34.96 dB, with expected codec/color rounding differences. Thus the
failure is already present in the denoiser's tested clean predictions:
the final mux is not needed to reproduce it, and this VAE can decode a
recognizable image at these dimensions. Not a claim that every decoder
property is correct, or proof of which upstream cause dominates.
Actual source and decoder-positive rows remain local; committed review
shows only noise and predicted rows in the order noise/clean0/clean2/terminal.
