# R105 — exact attention with full representative 38,837-row K/V

Use the same row-major native rectangular attention function in the
R104 packed path and a separate projection-free component benchmark.
At 1344×768×124, with 16px VAE, 2×2 DiT spatial patches and the verified
37 temporal latent planes, video has 42×24×37 = 37,296 rows. One
keyframe adds 1008, and the already tested nominal audio/text counts
414 + 119 yield a representative **38,837** K/V rows. Actual full
canvas preprocess could change the text count; no such full-request
layout or generation was run. K/V generated deterministically as
synthetic BF16; not an image or a model output. Tests are independent
and serial, 16 and 192 Q rows, each with **all** 38,837 K/V rows,
56 heads, head dimension 128. The final K/V row carries a deterministic
sentinel. Independent FP64 streaming softmax over all K/V validates
selected first/middle/final query positions and heads. A truncation
oracle shows why a numerically trivial prefix-only run cannot pass.
All returned output components also must be finite.

| Q | Explicit Q/K/V/O bytes | Mac max RSS | Peak physical footprint | 3 warm calls mean | Max absolute selected FP64 error |
|---:|---:|---:|---:|---:|---:|
| 16 | 1,113,993,216 | 1,145,896,960 B | 1,258,489,368 B | 3.61 ms | .001454 |
| 192 | 1,119,039,488 | 1,150,255,104 B | 1,271,678,488 B | 6.72 ms | .001396 |

Omitting just the final K/V row changes a checked response by up to
.7486, which was seen by the GPU and FP64 test to within the listed
error. This is a real target-key-length operator, not all target
queries, all blocks, Pika synthesis, or an end-to-end admission
guarantee. The time measures the GPU helper call incl. submit/sync
on successive already-resident fixture invocations, not weight load,
whole attention blocks or production inference. No new weights.
The full six-step low-canvas smoke remains a separate regression and
does not use this synthetic fixture. The two component cases terminate
before the inference smoke starts, with the 8080 service read-only.

```sh
bash docs/evidence/dot_r105/replay.sh "$PWD/.local-r105-repro"
python3 docs/evidence/dot_r104/verify.py .local-r105-repro-iq1s .local-r101/rgb-1
```

The component guard requires >=70% free at entry, >=60% during the job,
sampled RSS <=15 GiB, matching health and max 100 seconds. For these
short runs the internal `time -l` peak is more informative than the
guard's 2-second samples. Then R104's separate 55%/30 GiB guard
protects the IQ1_S/Pika smoke. Never run both simultaneously.

Actual six-step IQ1_S/Q4 TE/Pika regression: 256²×22 H.264/AAC at 24 fps,
89.48 s, peak RSS 28,116,762,624 B, physical footprint 10,707,063,784 B.
All five frames at 0/5/11/16/21 inspected: the same chromatic mosaic
without recognizable pilot or continuous scene. **Visual FAIL**; the
rectangular API and target-length K/V test improve validation, not
character, motion, or general output quality. Whole-graph R101
comparison mean decoded pixel shift 2.52/255 includes variations
from the independently run clip. No peak-memory gain claimed for
that small end-to-end case. 8080 health and swap exactly unchanged.
