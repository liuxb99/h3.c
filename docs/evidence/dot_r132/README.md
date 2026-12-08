# R132 — quantify structured versus residual packed output bias

Using the two real R131 runs, fit positive scalar gains (clamped 0.5–1.5)
at the earlier knot. Separately fit the same gains per sampled output
column over eight live rows. Test both against the original FL2VA
projection with identical LoRA and actual held late-knot inputs.
This is measurement only: no modified model, no new checkpoint,
and no simulated clip. R131's existing unit-gain MP4s remain the
only native outputs relevant to this analysis.

```sh
bash docs/evidence/dot_r132/replay.sh
```

Median held-out relative L2 over 12 operators improves from 36.76%
to 33.00% with the operator scalar and 27.99% with sampled column
gains. First-block FC2 remains 54.83% with a scalar or 43.97%
with per-column gains, down from 59.40%; neither explains all the
difference. The original-minus-IQ1_S projection residual RMS is
7.3×–209.9× the same local adapter delta across these sampled
operator groups; this compares projection outputs, not perceptual
importance. The samples do not establish production per-column
gains or that a scalar extrapolates to a different character or
a free-running rollout. It gives a narrow hypothesis to test
without substituting weight tensors.

Local originals read: 4,128,768 payload bytes, plus 33,177,600 bytes
of bounded adapter rows. CPU wall 7.09 s; max RSS 292,945,920 B,
peak footprint 282,919,560 B. Exact read-only 8080 and swap snapshots
matched. No Q4_K DiT, new model, or service changes.
