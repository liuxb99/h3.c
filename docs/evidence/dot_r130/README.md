# R130 — reject latent-only calibration on held-out motion

Change to previously untested frames 48–69 of the archived R52
clip (training-style probe used frames 80–101) and distinct native
normal-noise seed 20261228. Render original-clip roundtrip tail
control, then three exact native diagnostic clips at indices 2/4/5,
not new synthesis. Encode the held-out endpoints live once and
hold the pre-refiner text exact across all tests. The three gains
1.2230/.4336/.0502 are fixed before the held-out run. The best
held-out scalar is reported but not applied.

```sh
bash docs/evidence/dot_r130/motion.sh
for i in 2 4 5; do
  python3 docs/evidence/dot_r130/prepare.py "$i"
  bash docs/evidence/dot_r130/replay.sh "$i"
done
python3 docs/evidence/dot_r130/calibrate.py
bash docs/evidence/dot_r130/decode.sh
python3 docs/evidence/dot_r130/review.py .local-r130-gain-decode
```

The independent held-out roundtrip remains recognizable and its
tail same-frame mean is 30.286 dB. The three actual 22-frame H.264/AAC
unit-gain diagnostic runs take 18.81/19.52/19.10 s, sampled and
OS RSS remain in bounds (max 30,159,388,672 B) and exact Strata
health and swap are unchanged. Real unit-gain frames 0/5/11/16/21
are shown separately, noisy early and middle, recognizable but still
noisy in late supplied motion. Actual endpoints/input are replayed
exactly; matched audio is a prior native audio state, not camera audio.

The prior offline gains reduce held-out latent RMS on all three
knots: 1.29481→1.28832, .87522→.86608, and .52642→.50982.
However the direct native VAE decoded proposals lose 0.74–0.88 dB
at all evaluated knot-4 samples and 0.49–0.71 dB at all knot-5
samples. Actual side-by-side frames remain heavily chromatic, and
attenuated gains leave more visible noise. The scaled variants
are offline proposals followed by actual native decode, not native
synthesis outputs. **Reject the calibration for rendering.** A lower
latent regression score did not improve the held-out image. Do
not promote, resume blind hyperparameter scans, or report animation
quality PASS.
