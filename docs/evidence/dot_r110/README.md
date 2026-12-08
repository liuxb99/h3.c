# R110: cache only the current LoRA B factor, not the base weights

R108 removed the two full-sequence FFN intermediates. The next hypothesis
was that widening the same BF16 adapter B bands at every token tile was a
significant throughput bottleneck. `H3_PACKED_LORA_B_CACHE=1` widens B
once for the active projection, uses the exact same CBLAS dimensions,
rounding and accumulation, then frees it with that projection. It adds
at most 40 MiB of widened B per projection (two prepared simultaneously
in the tiled MLP). Larger B factors remain on the bounded band path.
No dense base weight or persistent across-layer cache is introduced.

```sh
bash docs/evidence/dot_r110/replay.sh bench
bash docs/evidence/dot_r110/replay.sh block
bash docs/evidence/dot_r110/replay.sh smoke
```

The controlled CPU subtest uses existing Pika adapter A and B tensors,
fixed synthetic activations/base, alternating run order and 12 paired
observations per operator, including 129-row tails. All visible BF16
values matched bit for bit. The first pass is not included in warm
medians.

| Operator | Legacy median | Cached B median |
| --- | ---: | ---: |
| QKV | 10.106 ms | 9.860 ms |
| FC1 | 9.494 ms | 9.534 ms |
| FC2 | 2.652 ms | 2.616 ms |

With an actual 39,781-row 1344×768×124 first-block run, the cached B
implementation took 15.862 s in the probed region (R108 single tiled
run 15.762 s), region peak remained 5.703 GiB. The full probe took
35.31 s and peaked at 23,364,681,728 B RSS / 8,965,612,352 B footprint.
The comparisons do not demonstrate an end-to-end speed improvement;
leave caching disabled by default. This isolates a low-value
optimization, rather than reclassifying it as a production gain.

On the real target block, the four projection adapter traces sum to
3.643 s without this cache and 3.690 s with it (832 traces per run,
logged values rounded to 0.1 ms). The adapter is not the bulk of the
approximately 16-second block. Further profiling should isolate native
IQ1_S Metal dispatch and inter-stage synchronization before widening
more buffers.

The true dual-endpoint 256×256×22 six-step H.264/AAC MP4 at 24 fps took
113.22 s, with 30,000,463,872 B max RSS and 10,663,123,240 B peak physical
footprint. R109 dual-endpoint measured 105.45 s without caching; one run
per arm is not enough to quantify a slowdown accurately. Opened frames
0/5/11/16/21: persistent color noise, no pilot or consistent movement,
**visual FAIL**. See hashes and native visual proof. Read-only 8080
health and system swap were unchanged throughout. No Q4_K DiT trial.
