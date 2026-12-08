# R118 — same initial noise, alternate six-step Euler update

The guarded, opt-in host control keeps the latest packed IQ1_S model,
existing Q4 text encoder, same dual FL2VA pilot input, six sigma knots
and native FP32 velocity. It replaces only the transition formula:
deterministic Euler moves along the clean-minus-noise head by the
positive decrease in sigma. The default Pika re-noise stays intact.

```sh
bash docs/evidence/dot_r118/build.sh
bash docs/evidence/dot_r118/replay.sh
PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r118/compare.py \
  .local-r117-smoke-sampler-v4 .local-r118-smoke-matched-euler
```

Real 256×256 H.264, 22 frames at 24fps plus AAC. Runtime 58.88 s,
max RSS 30,182,326,272 B, peak footprint 10,773,371,296 B. 8080
health and swap snapshots were byte-identical before/after. No
additional Q4_K DiT, service action or large weight download.

Euler arithmetic: 272,256 actual update values re-evaluated against
a separate recurrence, max absolute error 2.38419e-7. Initial video,
audio and packed video/audio inputs were byte-identical to R117.
But the two live Q4 TE passes differ before DiT, and first-head RMS
differs by 0.004546 (0.877% relative) video and 0.015903 (3.446%) audio,
before the solver can affect the state. Therefore this **fails the
strict causal comparison gate** and does not isolate solver choice.

Actual frames 0/5/11/16/21 of Euler show chromatic noise, no discernible
pilot or continuous scene, so both real outputs fail visually. Do not
promote Euler. Next lock the exact pre-refiner text source bytes across
both runs while preserving the original image rows and report the
step-zero control separately from the downstream result.
