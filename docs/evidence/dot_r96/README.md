# R96: Keep the official head output in FP32 for the host sampler

The pinned reference casts the normalized hidden rows to the output
heads' FP32 dtype and adds `sigma * raw_velocity` to the FP32 sample
([Diffusers heads](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py#L651-L674),
[Pika wrapper](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L252-L262)).
The native default stores the weights and output in BF16 for speed;
even the existing `H3_DIT_F32_FINAL` option casts the result back to
BF16 before host sampling.

This diagnostic retains existing `H3_DIT_F32_FINAL=1` for the two small
Metal heads and uses `H3_PIKA_RAW_HEAD_F32=1` for actual FP32 host
readback and unpack of both modalities. This option rejects BF16-head
or non-packed DiT calls and GPU Euler/no re-noising. The host reuses
its input rows after dispatch, so no additional host staging floats
are introduced. No full model widening, and no changes to the DiT
trunk, TE, VAEs or default head routing. The underlying two heads
total 2,753,024 FP32 weight and bias bytes before Metal allocations.
The audit flag `H3_PIKA_RAW_HEAD_AUDIT=1` also reads the parallel
rounded output, compares every original float32 bit pattern to
independent round-to-nearest-even, and records the relative error.
This is independent of which precision was used to compute the head
weights and doesn't assert parity for remaining fused AdaLN math.

`make -j4 h3 && bash docs/evidence/dot_r96/replay.sh`
is the guarded 256x256 × 22, six-step Mac run. All R95 flags and model
assets are retained. This run differs from R95 in output projection
and readback precision. The audit observes same-input readback rounding
within the F32 run; its number is not the entire cross-run difference.

Actual Mac result: 256x256 22 video frames at 24 fps, H.264 + AAC;
six evaluations, process 89.22 s, peak RSS 28,088,991,744 B, peak
physical memory footprint 8,698,368,184 B. Exact matching BF16
rounding for all 272,256 observed head outputs; the rounding removes
FP32 distinctions but the same-input relative L2 is only about 0.16%.
See the per-step/branch numbers in runtime.txt. Strata health and
global swap unchanged before/after. The MP4 stays in the local test
directory; its SHA256 is
93a5878d6542015e801c9f6eff8dde931f0f6b78a776a6b95889f90d46ac4044.

**Visual FAIL.** Frames 0, 5, 11, 16 and 21 from the actual MP4 are
still shifting colorful mosaic with no recognizable pilot or motion.
Final anchor cosine 0.03287 (shifted 0.02823; last frame 0.06276);
R95 final aligned 0.03287. Packed projections still agree with the
independent compact CPU sample, all 2,304 BF16 lanes. Do not promote
the model or infer 1344x768 quality from this diagnostic.
