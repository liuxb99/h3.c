# R100: one short native-packed Q4_K comparison

The existing local pruned FL2VA Q4_K is not the historical wider resident
F16 LoRA fold, nor the lead INT8 Ref2VA path. Production still defaults to
the existing IQ1_S baseline. The isolated profile requires
`H3_DIT_NATIVE_Q4K_DIAG=1` and expects plain Q|K|V thirds as confirmed on
bounded original-weight samples in [R85](../dot_r85/README.md). The source
may have unprefixed keys. A duplicate key, unsupported key, wrong format
or row geometry in any projection, alternate QKV ordering, or missing
packed projection is a hard error. A profile must contain all 208 type-12
projections, and their expand-to-F32 API is refused. Inherited flat tensors
(narrow norms, biases, projection heads and eight-wide AdaLN records) keep
their original checkpoint formats, not a dense clone of the quant trunk.

The Metal kernel binds the original packed bytes in its no-copy weight
buffer and decodes the K-block per shader invocation. No projected trunk
is held as FP16/BF16/F32 weights. The later BF16 activations and separate
small existing LoRA are not an expansion of the weight checkpoint. The
kernel is chosen based on each weight's GGUF type, not filename.

## Before the clip

```sh
make -j4 h3 h3_dit_gguf_tests h3_q4k_packed_metal_test
Q=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-Q4_K.gguf
I=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
H3_DIT_NATIVE_Q4K_DIAG=1 ./h3_dit_gguf_tests "$Q"
./h3_dit_gguf_tests "$I"
H3_DISPATCH_TRACE=1 ./h3_q4k_packed_metal_test "$Q"
H3_DISPATCH_TRACE=1 ./h3_q4k_packed_metal_test "$Q" --tile
```

Both 532-entry census checks passed. The unarmed Q4_K and armed wrong
IQ1_S profile are deliberate negative tests. Native Metal matched the
independent CPU oracle across 20 small real projection fixtures and a
subnormal/maximal-scale synthetic tail fixture, worst vector aggregate
relative L2 `4.89884e-7` in 555 checked outputs. The unit copied only
sampled packed rows (816,480 file payload bytes). A 192-token full output
tile maps the original first 65,028,096-byte QKV tensor directly; 20
paired outputs relative L2 `1.60621e-7`. First execution 0.288 s, process
RSS 20,496,384 B, distinct from all-model inference. Every above quant
dispatch was type 12, never the float oracle. No large file downloads.

## One-time guarded clip

The user explicitly authorized one bounded comparison across two existing
assets, with the new Q4_K clip only when a native-only profile was
available. The IQ1_S control is the successful engineering run (visual
FAIL) in [R99](../dot_r99/README.md), not a second Q4_K repeat. Same prompt,
seed, exact local Q4 TE, Pika adapter, sampler and 256²×22 frame shape.
The Q4_K experiment is private and is not the production service.

```sh
# Only for the approved one-time experiment, not a reusable permission:
H3_R100_ONE_Q4K_APPROVED=1 bash docs/evidence/dot_r100/replay.sh
PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r100/compare_ab.py .local-r99-normal .local-r100-q4k-once
```

The replay refuses to overwrite existing output and keeps the 30 GiB
RSS guard, 50% system-free floor and 980 s stop; it polls every 2 s,
rather than 6 s, and stops only its own process at the first violation.
It checks Strata read-only health, never changes or restarts it.

## Result of the approved run

**Native Q4_K execution PASS; video quality FAIL.** The one approved
256×256, 22-frame, 24fps H.264 + AAC six-step MP4 completed in **348.04 s**
with peak RSS 28,069,445,632 B and peak physical footprint 8,750,966,816 B.
The IQ1_S matched normal took **89.66 s**; this Q4_K implementation was
3.88× slower. The before/after Strata health and swap captures matched.
All 4,808 projection launches across 208 operators used the native packed
type-12 Metal kernel, with all 208 adapter pairs covered; no expanded
projection fallback. Output SHA256 `e939f53e7d316534272a2309161f3029b8d62783e76e531ff41cd43b926d0fa9`.

Both runs used the same source image, Q4 TE, adapter, seed and sampling.
Initial audio and video noise, and all 3,150,336 first packed non-text
activation entries, were byte-identical. The pre-DiT language result
differs slightly (0.0764% relative L2, cosine 0.999999708), so this is
not a bitwise input match everywhere. Refined text differs substantially
(cosine 0.7733). Final latent anchor cosine increased from 0.03283 to
0.08680, but the shifted reference also increased (0.02814 to 0.08138).
Frame RGB difference averages 6.93/255; these do not establish scene
quality. In the [paired actual video frames](paired-native-frames.jpg)
(top IQ1_S, bottom Q4_K; frames 0/5/11/16/21) both remain chromatic noise:
no recognizable helmet, scene or continuous motion. Do not promote Q4_K
or repeat the experiment under this one-time approval.
