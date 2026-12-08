# R129 — measure actual denoiser response across noise levels on known motion

Extends the opt-in teacher mode to call one specified native evaluation
knot and report its clean prediction only rather than adding fresh noise.
Requires both exact local latent inputs, Pika native clean velocity and
sampler taps. Normal generation and production settings are unchanged.
Takes the same already-known R127 movement, R128 different anchors and
prompt, and freezes actual identical BF16 text bytes from R128. An actual
native seed draw corrupts the known video at each test sigma, and actual
R126 captured audio from the corresponding knot is used (not the
original camera's audio). This is a diagnostic on supplied motion,
never independent synthesis.

```sh
bash docs/evidence/dot_r129/build.sh
for i in 2 4; do
  python3 docs/evidence/dot_r129/prepare.py "$i"
  bash docs/evidence/dot_r129/replay.sh "$i"
  python3 docs/evidence/dot_r125/audit.py ".local-r129-input-$i" ".local-r129-smoke-locked-$i"
done
bash docs/evidence/dot_r129/decode.sh
python3 docs/evidence/dot_r129/review.py .local-r129-motion-decode
```

Both MP4s actually contain 22 frames at 256×256 with AAC, and exact
supplied modalities are verified. Identical pre-refiner text across
both runs and R128. Test index 2 (third knot), σ=.92308: known latent
RMS error 1.38135→1.27221, **−7.90%**; correction cosine .3962.
Index 4 (fifth knot), σ=.57143: .85512→.85990, **+0.56%**;
cosine .1261. Actual known motion at last knot in R128: +3.76%,
cosine .0147. Offline unit-gain sign reversal worsens all three.
Independent output update matches to 1.20e-7. The best fitted gains
1.223/.434/.050 are for this one fixture only, not a validated
generation recipe. Both actual higher-noise clips remain visually
noise-dominated; no clear pilot emerges even when RGB PSNR improves
against the known scene by ~1.2–2.3 dB. Actual decoded five-row evidence
contains source followed by each knot's before/after.

Native runs 19.04 and 18.63 s; max RSS 30,182,244,352 and
30,155,620,352 B; byte-identical read-only 8080 health and swap in
both runs and independent VAE check. No full model expansion or
Q4_K DiT. Do not infer ground-truth statistical gains from this
single structured test. Validate a held-out clip or seed before
replaying any gain schedule in real synthesis.
