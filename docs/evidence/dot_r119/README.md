# R119 — isolate the transition rule after locking the real text tensor

R118 preserved both initial noise arrays but re-encoded text separately;
its first raw heads diverged before either solver ran. Both new arms now
load the same observed R117 BF16 pre-refiner text values from the local
capture. Live Q4 TE still runs to establish the presentation and tags;
only its final values are replaced in this diagnostic. The bounded
fixture path accepts exactly the expected dimensionality/length, finite
values and dual-anchor FL2VA in sampler trace mode. No product setting
changes, no full model expansion, and no checkpoint replacement.

```sh
bash docs/evidence/dot_r119/build.sh
bash docs/evidence/dot_r119/replay.sh renoise
bash docs/evidence/dot_r119/replay.sh euler
PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r118/compare.py \
  .local-r119-smoke-locked-renoise .local-r119-smoke-locked-euler
```

Run serially. Each arm keeps the same packed IQ1_S, Q4 TE, original
anchors, prompt, seed, schedule, 256×256×22, 8080 health checks and
memory guard. Check exact text, fixed initial state and first raw head
before interpreting the output; a first-step mismatch still rejects
the causal comparison. The R117 input tensor stays local, not in Git.

## Observed result

The local fixture is 1,955,840 bytes, SHA256
`30d627a33435338e0e0c3c885d5b447557131ea3d6269f907ce3e95d1d197ea9`.
Both pre-refiner text tensors, packed first activations, initial
noise and first raw heads (43,008 video + 2,368 audio values)
matched byte for byte. The re-noise arm also reproduced the original
R117 MP4 and terminal latent bit-for-bit. Euler arithmetic passed
independently, max 2.38419e-7 absolute error, while the final Euler
latent differed in RMS by 0.9603 video and 1.0870 audio as expected.
This resolves R118's first-step control gate.

Both real clips were 256×256 at 24 fps, 22 frames, H.264 + AAC.
Re-noise: 59.41 s, max RSS 30,186,045,440 B, footprint
10,776,942,960 B. Euler: 58.91 s, max RSS 30,165,172,224 B,
footprint 10,702,166,312 B. Exact read-only 8080 health and swap
snapshots before and after both.

**Visual FAIL for both.** Five actual decoded frames from each show
chromatic noise with no identifiable pilot. A different sampler alone
is not sufficient for this controlled low-resolution fixture. This
does not prove the same at the untested full target geometry.
