# R112: independent packed IQ1_S Metal matrix-product comparison

R111 measured about 10 seconds of actual packed GGUF device work per
39,781-row block. In R112 we compare the current native single-token
kernel against the existing independently compiled sd.cpp GGML Metal
backend (local sources e239e4b0 and linked binary hash in measurements).
Only one real packed block-0 weight tensor is loaded at a time. Both
execute the exact same stored IQ1_S bytes and seeded synthetic F32 input
at 192 rows; no dequantized base tensor is stored by this harness, nor
does it load the TE, VAE, or alternate model. GPU-resident graph and
inputs are set once per shape. Five alternating measured observations
after one warm-up per path; timings are synchronous call wall, exclude
input uploads and final output readbacks.

    bash docs/evidence/dot_r112/build.sh
    bash docs/evidence/dot_r112/run.sh

| Real weight | Native median | GGML Metal median | Factor | Relative L2 |
|---|---:|---:|---:|---:|
| QKV | 15.052 ms | 1.566 ms | 9.61× | 0.04057% |
| Attention out | 4.698 ms | 0.740 ms | 6.35× | 0.04068% |
| FC1 | 19.929 ms | 1.953 ms | 10.20× | 0.04064% |
| FC2 | 9.287 ms | 1.175 ms | 7.90× | 0.04059% |

All elements were checked; about 14.5% differ after BF16 rounding.
This is explicitly **not** bitwise parity and the alternative should
remain experimental pending live residual, multi-step and visual
acceptance. The benchmark is a concrete direction for porting the
tiled Metal matmul path, not end-to-end acceleration or a GPU model
change. The entire probe ran in 0.97 s and peaked at 301,809,664 B RSS /
385,745,880 B process footprint. Read-only Strata 8080 and system swap
were byte-identical. No Q4_K comparison. The reference kernel has
not been wired into h3's video path; no independent video is produced
by this operator benchmark. See R111 for the separate full six-step
480² diagnostic, which remains visual FAIL.
