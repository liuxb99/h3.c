# R108: bound both packed FFN intermediates end to end

The already tiled packed projection limited its temporary FP32 matmul,
not the full-sequence BF16 buffers between FC1, SwiGLU, and FC2. The
optional `H3_PACKED_MLP_TILE=192` now uses the same two BF16 buffers
serially for each disjoint row span. Prepared LoRA factors are reused
across tiles, along with one FP32 input allocation. Each SwiGLU consumes
its matching FC1 rows; each FC2 writes just its matching final rows.
There is no fusion-induced change in rounding points or dependency on
adjacent tokens. The default remains the legacy route. The opt-in
requires packed projections and host views, and rejects full-layer taps.

```sh
bash docs/evidence/dot_r108/replay.sh block baseline
bash docs/evidence/dot_r108/replay.sh block tiled
bash docs/evidence/dot_r108/replay.sh smoke tiled
bash docs/evidence/dot_r108/replay.sh smoke compare
```

The 1344×768×124 pair loads the same assets and stops after block 0.
The packed sequence has 39,781 rows. Compare stage footprint rather
than attributing the process's global peak to the first block.

| Target, real block 0 | Legacy | Tiled 192 |
| --- | ---: | ---: |
| Explicit BF16 FC1 and SwiGLU buffers (B) | 3,421,802,496 | 16,515,072 |
| Post-residual footprint (B) | 8,858,864,192 | 5,453,332,536 |
| DiT profiled region peak (GiB) | 8.875 | 5.703 |
| First-block region wall (s) | 15.907 | 15.762 |
| Whole process wall (s) | 33.11 | 32.16 |
| Whole process maximum RSS (B) | 24,480,153,600 | 23,614,308,352 |
| Whole process physical footprint peak (B) | 9,109,791,600 | 9,128,764,368 |

R108 saves 3.17 GiB in the real DiT region (single measurement per
arm), **not** 3.17 GiB for the whole process, and is not a speed benchmark.
The absolute process footprint runs through external conditioning and
does not drop. There is no target-resolution six-step render.
The target runs are independent; the small-canvas compare mode evaluates
both MLP paths inside one invocation from the same live post-AdaLN
tensor to isolate numerical equivalence from run-to-run input variation.

On 705 actual rows, matching hidden input, model, adapter, projection
tile and Metal SwiGLU, all **3,790,080 BF16 outputs were bit-identical**
before residual gating. This includes the final partial tile. Do not
compare independent-process row hashes bit-for-bit: they already vary
between independently run legacy diagnostics.

The tiled six-step 256×256×22 run produced a real H.264+AAC MP4 at
24 fps, 90.19 s total, 28,055,437,312 B maximum RSS and
10,656,502,520 B peak physical footprint. Actual frames 0/5/11/16/21
showed multicolored noise rather than the intended helmet or animation,
so **visual FAIL**. MP4 SHA256
9cbfae74ee768847e5fa392071b930226090506357dc12a24d40fb0e6c5dd9aa.
All four guarded runs preserved identical 8080 health response bytes
and system swap. No larger model or Q4_K DiT comparison was used.
