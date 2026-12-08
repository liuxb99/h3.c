# R104 — bounded exact rectangular-query attention in native Metal

`H3_DIT_EXACT_SDPA_TILE=192` opts packed row-major DiT attention into
rectangular MPSGraph requests. Every query still sees **all** keys and
values in order, including the image and text rows. No sparsity, modality
masking, weight conversion, adapter change, causal-mode change or SR.
Native bf16 query/output staging is bounded to two buffers. GPU blits
copy the contiguous tile in/out and a submit/restart per tile waits for
completion, so query tiles don't leave a queue of in-flight scratch.
The final short query tile has its own valid graph; K/V remain full
length. The original non-tiled path is unchanged when the flag is
unset; head-major/approximate Sol configurations reject the combination.
The existing projection tile is independent of this option.

For the actual 705-row, 56-head, 128-dimensional smoke case the two
192-row temporary BF16 buffers account for 5,505,024 bytes explicitly.
The rectangular topology bounds a hypothetical score matrix to
56×192×705 rather than 56×705², but does **not** imply MPSGraph actually
materializes either. This is not a proof of complete process memory
savings or support for 38k rows at 1344×768×124. No production service
action and no Q4_K run.

```sh
make -j2 h3_dot_r104_sdpa
/usr/bin/time -l ./h3_dot_r104_sdpa
bash docs/evidence/dot_r104/replay.sh "$PWD/.local-r104-repro"
python3 docs/evidence/dot_r104/verify.py .local-r104-repro .local-r101/rgb-1
```

Numerical evidence uses seeded random BF16 Q/K/V. Independent FP64 CPU
stable softmax at 13 and 73 rows: relative L2 .00166/.00168; outputs are
bit-exact against the original MPSGraph. At 705×56 also exact in this
fixture; at 2965×56 relative L2 .000937, max diff .000977 BF16 output.
The exact key set and softmax are preserved, not bitwise equivalence
across all graph shapes. Single cold MPS fixture timings at 2965 rows
were .0229 s whole and .2261 s tiled. This demonstrates a possible
latency tradeoff, not a mature performance benchmark; the two paths
were not isolated in separate process memory benchmarks.

The real test is the existing 256²×22 IQ1_S+TE Q4/Pika six-step replay,
with the new option only; the comparator is the archived R101 same
input run. Results contain decoded differences and independent A/V container verification; no active-user Mac process touched.

Actual 22-frame H.264/AAC at 24 fps; six packed DiT evaluations
completed. 89.77 s, maximum RSS 28,113,846,272 B, physical footprint
10,709,685,152 B versus R101 89.05 s / 28,118,466,560 B /
10,702,738,384 B. In this smoke neither an overall peak-memory nor
speed gain was demonstrated. The independent runs are not pixel exact
(mean absolute decoded RGB change 2.53/255); TE and full generation
also vary between repetitions, so this is not isolated SDPA error.
At five visible sampled frames each, both strips show the same
class of color mosaic noise without identity or plausible movement.
**Visual FAIL**, so do not promote this mode as a visual-quality fix.
Strata health hash and swap bytes matched for the new run.
