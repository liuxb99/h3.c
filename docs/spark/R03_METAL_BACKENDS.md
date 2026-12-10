# R03-B: where each Spark kernel should live on the Mac

**Task:** t2 (R03-B Metal) · **Author:** metal · **Date:** 2026-12-10
**Worktree:** `/root/workspace/mac-metal/wt/b` · **Branch:** `spark/r03/b`
**h3.c base commit:** `8974cc055ea9c02fcd14cc27dfda3e1027c05153`
(worktree `HEAD`, file contents quoted below are from that commit)
**Spark reference:** `/root/workspace/spark-official/SparkDiffusion`

> Line numbers below are relative to `8974cc0`. Later branches (R04) add code to
> `h3_gpu.m`, so references there shift; the function names remain the anchor.

---

## 0. Status of this round

| Item | State |
| --- | --- |
| h3.c backend inventory | **DONE** here, from source at the commit above |
| Workload / FLOP / memory model at 1344x768x124 | **DONE** here, arithmetic on shapes (`DERIVED`) |
| Route comparison and recommendation | **DONE** here (`ESTIMATE` where unmeasured) |
| Metal shader prototypes (2) | **AUTHORED**, *not compiled* |
| CPU references + tests | **DONE**, built and run on the Android host |
| Static shader checks | **DONE**, run on the Android host |
| Real Metal compilation, GPU runs, timings | **BLOCKED** — no Mac access this session (`mac-studio` SSH authentication failed) |

Tags used below: `MEASURED` (from h3.c's own README/source),
`DERIVED` (arithmetic from shapes or line counts), `ESTIMATE` (unmeasured
projection), `BLOCKED` (needs a Mac).

**On hardware documentation.** The brief asks for Apple documentation as the
basis of hardware claims. This session could not retrieve it: the web search
backend was degraded and `developer.apple.com` pages are JavaScript-rendered
(only a title came back through `web_fetch`). No hardware peak number is
therefore asserted here. Every ceiling in this document is anchored on h3.c's
own measurements or explicitly labelled `ESTIMATE`.

---

## 1. What h3.c actually runs today

Source of truth: `h3_gpu.m` (4711 lines), `h3_shaders.metal` (4332 lines),
`h3_gpu.h` (613 lines), `h3_metal.m` (47 lines) at commit `8974cc0`.

### 1.1 Three backends, not four

| Backend | Present? | Evidence |
| --- | --- | --- |
| Native Metal (MSL compute kernels) | **Yes**, 92 kernels | `h3_shaders.metal`; pipeline table `h3_gpu.m:404-484` |
| MPSGraph | **Yes**, for the big DiT matmuls, attention and all convolutions | `MPSGraph` classes `h3_gpu.m:28-96`, `h3_gpu_graph_data` `h3_gpu.m:137`, MPSGraph encode sites `h3_gpu.m:1546-1572`, `1791-1825`, `2378-2428`, `2546-2646`, `4151-4264` |
| MPS (MetalPerformanceShaders primitives) | **Header only.** No `MPSMatrix`, `MPSNN`, `MPSImage` or `MPSCNN` symbol exists in the file | `#import` at `h3_gpu.m:3`; the only MPS type used is `MPSCommandBuffer` (`h3_gpu.m:112`, `157-167`) |
| MLX | **No runtime dependency at all.** Zero MLX references in `h3.c`, `h3_dit.c`, `h3_gpu.m` | MLX appears only as a *test oracle*: `Makefile:112,122`, `tests/test_metal.c`, `h3_dit.h:100` ("matching the released MLX path") |

So the real choice on this codebase is **MSL vs MPSGraph vs MLX vs Metal 4
TensorOps**, with "MPS" subsumed by MPSGraph.

### 1.2 How the split works

* The engine compiles `h3_shaders.metal` **at runtime** with
  `newLibraryWithSource:` (`h3_gpu.m:370-372`), `MTLMathModeSafe`
  (`h3_gpu.m:362`), and builds every pipeline eagerly (`h3_gpu.m:486-501`).
  There is no offline `.metallib` in the build.
* **M5 detection is by device-name string**, not by GPU family:
  `[gpu.device.name rangeOfString:@"M5"]` (`h3_gpu.m:364-367`). The proper
  `supportsFamily:MTLGPUFamilyMetal4` probe exists but is only used by
  `h3_metal_probe` (`h3_metal.m:35-44`).
* **TensorOps is compile-time gated**: `H3_METAL_HAS_TENSOR` is defined only
  when the device name says M5 and `H3_NAX` is not `0` (`h3_gpu.m:363-369`);
  the shader includes `<metal_tensor>` and
  `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>` under that macro
  (`h3_shaders.metal:2-9`).
* **Two command-buffer regimes**: `h3_gpu_submit` commits and then blocks on
  `waitUntilCompleted` for every inflight buffer (`h3_gpu.m:913-946`), while
  `h3_gpu_continue` commits without waiting so CPU encoding of the next
  segment overlaps GPU execution of the previous one (`h3_gpu.m:889-911`).
  The DiT uses the latter to split each forward into two command buffers
  (README "Scheduling and activation memory", `README.md:616-624`).
* **Counters exist for exactly the split we care about**: `direct_dispatches`,
  `mps_linear_dispatches`, `mps_conv_dispatches`, `mps_sdpa_dispatches`,
  `submissions`, `command_encode_seconds`, `command_wait_seconds`,
  `gpu_seconds` (`h3_gpu.h:17-33`, incremented at `h3_gpu.m:260,282,300,323,
  1572,1822,1953,2425,4264`).

### 1.3 Per DiT block: what is MPSGraph and what is native

The block is `run_block` (`h3_dit.c:1889` onwards). The four matrix
operations and their default backend:

| Operation | M3 / default | M5 with TensorOps | Code |
| --- | --- | --- | --- |
| QKV projection + q/k norm + RoPE | **MPSGraph** `h3_gpu_linear_bf16` → `h3_gpu_linear_mps` | native int8 or BF16 TensorOps (`h3_gpu_grouped_qkv_linear_rope_int8/bf16`) | `h3_dit.c:1918-1945`, `h3_gpu.m:2430-2544`, `h3_gpu.m:3780-4025` |
| Attention (SDPA) | **MPSGraph** `scaledDotProductAttention` | **MPSGraph** (unchanged) | `h3_dit.c:1927-1934`, `h3_gpu.m:1448-1576` |
| Attention output projection | **MPSGraph** | native int8 TensorOps | `h3_dit.c:1946-1960`, `h3_gpu.m:3024-3037` |
| MLP (FC1/SwiGLU/FC2) | **MPSGraph** `h3_gpu_mlp_bf16` | native int8 TensorOps | `h3_dit.c:1961-2000`, `h3_gpu.m:2546-2646` |
| AdaLN, gate, RoPE, RMS norm, quantize, residual add | **native MSL** | native MSL | `h3_shaders.metal:2876-3403` |

Key consequence: **there is no native Metal attention kernel for the DiT.**
The only SDPA is MPSGraph (`h3_gpu.m:1485-1512`), and the only native attention
kernel, `h3_gqa_causal_bf16` (`h3_shaders.metal:3958-4029`), is used by the
text encoder (`h3_text_encoder.c:440`). Text-encoder GQA also has an MPSGraph
path (`h3_gpu.m:4151-4264`).

INT8 paths are gated on `tensorOpsEnabled`, i.e. **M5 only**
(`h3_gpu.m:2959-2961`, `h3_dit.c:1633-1641`). On M3 every projection goes
through MPSGraph.

### 1.4 Development-cost anchors (exact line spans at `8974cc0`)

| Artifact | Lines | Span |
| --- | --- | --- |
| MPSGraph BF16 linear (graph + encode) | 78 ObjC | `h3_gpu.m:2351-2428` |
| MPSGraph SDPA (graph + encode) | 129 ObjC | `h3_gpu.m:1448-1576` |
| MPSGraph MLP | 101 ObjC | `h3_gpu.m:2546-2646` |
| Native tiled BF16 linear kernel | 135 MSL | `h3_shaders.metal:788-922` |
| Native tiled BF16 linear host side | 115 ObjC | `h3_gpu.m:2430-2544` |
| Native fused int8 QKV + norm + RoPE | 188 MSL | `h3_shaders.metal:1755-1942` |
| Native fused int8 QKV host side | 141 ObjC | `h3_gpu.m:3885-4025` |
| Native causal GQA attention | 72 MSL + 49 ObjC | `h3_shaders.metal:3958-4029`, `h3_gpu.m:4269-4317` |
| Whole shader library | 4332 MSL / 92 kernels (mean 47 lines) | `h3_shaders.metal` |

`DERIVED`: an MPSGraph path is roughly 80-130 lines of ObjC and no shader; a
production native kernel is 70-190 lines of MSL **plus** 50-150 lines of ObjC
host code **plus** the numerical tests that h3.c maintains for each kernel.
That ratio, not raw speed, is what decides the small kernels.

---

## 2. The workload at 1344x768x124

All of this is `DERIVED` from the code's own geometry (`h3_host.c:28-44`,
`h3_dit.c:15-28`), not measured.

* Canvas 1344x768 → latent 84x48 (`H3_VAE_SPATIAL_RATIO` 16, `h3_host.h:11`).
* 124 frames → `video_t = 37` (`h3_host.c:23-25`), `audio_t = 207`
  (`h3_host.c:31-38`).
* Video rows per frame = (84/2)·(48/2) = **1008** (`h3_frame_grid`,
  `h3_host.c:234-260`). Video rows = 37·1008 = **37,296**.
* Audio rows = 2·207 = **414** (`h3_audio_grid`, `h3_host.c:262-277`).
* **Packed sequence S ≈ 37,710** plus text tokens.
* DiT constants: HIDDEN 5376, HEADS 56, HEAD_DIM 128, INNER 7168, FFN 14336
  (`h3_dit.c:15-28`).

For comparison, the geometries h3.c actually measured are small:

| Geometry | S (video+audio) |
| --- | --- |
| 512x512x22 | 1,866 |
| 864x480x22 | 2,909 |
| 768x448x124 | 12,846 |
| **1344x768x124** | **37,710** |

Per denoiser evaluation (50 blocks, one evaluation per step):

| S | Total FLOPs | Attention share |
| --- | --- | --- |
| 1,866 | 4.81e13 | 10.4% |
| 2,909 | 7.94e13 | 15.3% |
| 12,846 | 5.34e14 | 44.3% |
| **37,710** | **2.91e15** | **70.0%** |

Attention is `4·S²·HEADS·HEAD_DIM` per block (QK and PV, 2 FLOPs per MAC);
linears are `2·S·(HIDDEN·INNER·2 + HIDDEN·FFN·2)`.

**Why this matters:** at the benchmark geometry the quadratic term is
**70% of the arithmetic**, so even free attention would only buy 3.3x. After
RoLA keeps ~12.7% of the blocks, attention is 23% and the projections are 77%
of what remains: sparse attention is necessary but not sufficient, and both
paths matter for the 120 s target.

Live memory for one full-attention layer at S=37,710, BF16:
Q, K and V are 1.08 GB each (`DERIVED`), and a materialised score matrix would
be 5.69 GB per head (318 GB for 56 heads, `DERIVED`) — so any attention
implementation must tile. A persistent KV cache across chunks would be
54.1 GB for all 50 layers (BF16), or ~6.9 GB at RoLA's 10% block budget.

### 2.1 The only performance anchor we have

`MEASURED` (`README.md:145-148`): a warm 50-block forward at 512x512x22 took
**2.49 s** on M5 Max. At S=1866 that is 4.81e13 FLOPs → **19.3 TFLOP/s
effective** (counted as 2 FLOPs per MAC).

This is the anchor for every projection below. It is an *effective* rate for
the whole mixed MPSGraph/MSL forward, not a hardware peak.

### 2.2 What it implies for the benchmark (ESTIMATE)

Applying the anchor rate to S=37,710 (same 50 blocks, one evaluation per
step). This is an extrapolation across a 20x sequence-length change, so it is
`ESTIMATE`, and listed as a sensitivity table rather than a single number:

| Configuration | FLOPs/eval | s/eval @19.3 TF/s | 4 steps | 6 steps |
| --- | --- | --- | --- | --- |
| Dense attention | 2.91e15 | 151 | 603 s | 905 s |
| RoLA block-sparse (12.7% of blocks) | 1.13e15 | 59 | 234 s | 352 s |

At a more optimistic 30 TFLOP/s effective (plausible because arithmetic
intensity grows with S, but unmeasured): dense 388 s / RoLA 151 s for 4 steps.
At 45 TFLOP/s: dense 259 s, RoLA 101 s.

These numbers exclude text encoding, VAE decode and audio, so they are
optimistic against the 300/180/120/60 s stage targets. They say two things:
sparse attention is the difference between "hundreds of seconds" and
"over a thousand", and the projection path still matters at the 120 s target.

RoLA's extra work is negligible by comparison: the rank-128 correction is
~4·S·128·128·2 FLOPs per block, under 1% of the attention it replaces.

---

## 3. The four routes, defined

| Route | Meaning in this codebase |
| --- | --- |
| **R1 MSL** | A compute kernel in `h3_shaders.metal` (or a new `.metal`), driven by the existing ObjC host (`h3_gpu.m`), one `MTLComputeCommandEncoder` per dispatch |
| **R2 MPSGraph** | Express the operation as MPSGraph nodes (what the DiT does today) or an MPS primitive |
| **R3 MLX** | Link MLX (`mlx-c`, or a Swift/ObjC wrapper) as an embedded backend and move tensors through it |
| **R4 Metal 4 / TensorOps** | Metal 4 C++ API (`metal-cpp`) with `MTLTensor` / cooperative tensors / `matmul2d`, M5 + macOS 26 only |

Route portability facts, all from this codebase:

| | M3 Max | M5 Max | Evidence |
| --- | --- | --- | --- |
| R1 MSL | yes | yes | runs today |
| R2 MPSGraph | yes | yes | runs today; SDPA needs a runtime `respondsToSelector` check (`h3_gpu.m:1482`) |
| R3 MLX | yes (Metal) | yes (Metal) | not integrated; would be a new dependency |
| R4 TensorOps | **no** | yes, macOS 26 | `h3_gpu.m:363-369` gates on the M5 name; `h3_metal.m:42-44` probes Metal4 |

---

## 4. Candidate-by-candidate comparison

Ceilings are expressed as a multiple of the measured 19.3 TFLOP/s effective
rate, because that is the only real number. Every multiple is `ESTIMATE`.

### 4.1 Paged / evicted KV attention

Current implementation: MPSGraph SDPA over the whole packed sequence,
`h3_gpu.m:1448-1576`, called at `h3_dit.c:1927-1934`.

| Dimension | R1 MSL | R2 MPSGraph | R3 MLX | R4 TensorOps |
| --- | --- | --- | --- | --- |
| Dev cost | High: ~250-400 MSL + 150 ObjC + tests (the prototype in this branch is 257 MSL lines before optimisation) | **Zero for dense**; *not expressible* for paging/eviction/block map | High: custom op must be written in Metal anyway inside MLX, plus the bridge | High, and attention is not the TensorOps sweet spot |
| Runtime overhead | One encoder per KV page unless batched; can encode the whole attention as one dispatch | One encode for the whole SDPA, but opaque | Bridge + lazy graph; MLX dispatches its own kernels | One dispatch, low overhead |
| Memory | Full control: stream KV pages, keep only the window | O(S²) working set inside the opaque op; cannot evict | Controlled by MLX's own allocator | Same as R1 |
| M3/M5 portability | Both | Both | Both | M5 only |
| Debuggability | Xcode shader debugger, GPU capture, per-dispatch counters | Black box; only `mps_sdpa_dispatches` | Python-side, but numerics differ from h3.c | Frame capture, but new API surface |
| Realistic ceiling | **1.0-1.6x** the anchor for dense; **5-8x** when the block map/eviction removes work MPSGraph cannot skip | 1.0x (today's baseline) | 0.8-1.2x (layout conversions) | ~1x for attention |

**Verdict: R1.** This is the one candidate where MPSGraph is not a slower
option but a *categorically incapable* one: `scaledDotProductAttention` has no
page-table, eviction or arbitrary block-mask input. RoLA at 10% blocks can only
pay off if the kernel can skip blocks, and only a custom kernel can.

### 4.2 Sparse RoLA gather / GEMM

RoLA in `sparkstreamer/backends/minimax_h3/rola.py` is: pooled block scores
(`build_rola_block_map`, lines 71-125), host top-k, block-sparse attention
(126-229), a rank-128 low-rank correction (forward, 240-290), and a per-head
sigmoid gate. Config defaults: `topk_ratio 0.1`, `rank 128`, `block_size 64`,
`force_current_block`, prefix dense (`rola_config.py:16-24`).

| Dimension | R1 MSL | R2 MPSGraph | R3 MLX | R4 TensorOps |
| --- | --- | --- | --- | --- |
| Dev cost | Medium for pooling (~60 MSL); attention itself is 4.1; low-rank matmuls can stay R2 | Low for the rank-128 matmuls, impossible for gather | Medium-high: the FlexAttention equivalent would be rewritten | Medium |
| Runtime overhead | Pooling is 3 dispatches; selection on host (a few ms at 590² x 56) | 2-3 matmul encodes | Bridge cost per op | Low |
| Memory | Block map is 590·590·56 B = 19.5 MB at S=37,710 (`DERIVED`) | Same | Same | Same |
| M3/M5 | Both | Both | Both | M5 only |
| Debuggability | Good | Good for matmuls | Poor | Fair |
| Ceiling | Attention reduction is the win (Section 2.2); low-rank adds <1% | 1.0x | 1.0x | 1.1x on the small matmuls |

**Verdict: hybrid.** Routing scores in R1 (a 512 B-threadgroup kernel in the
prototype), top-k on the host, block-sparse attention in R1, and the rank-128
correction on whichever matmul path is already fastest at that shape
(MPSGraph today, TensorOps on M5). Do not force all of RoLA into one backend.

### 4.3 Fused dequant matmul (W4A8)

Current: INT8 weights via native TensorOps on M5 only
(`h3_gpu_quantize_weight_int8`, `h3_gpu.m:2932`; kernels
`h3_linear_int8_*`, `h3_shaders.metal:2346-2866`), otherwise MPSGraph BF16.

| Dimension | R1 MSL | R2 MPSGraph | R3 MLX | R4 TensorOps |
| --- | --- | --- | --- | --- |
| Dev cost | High: tile + fragment code + packing format + tests (prototype B is 177 MSL lines) | Medium: `dequantizeTensor` exists, but the dequantised weight materialises | Low in Python, high to integrate | Medium-high: `matmul2d` with a custom dequant prologue |
| Runtime overhead | One dispatch per tile group | Several graph nodes per matmul | Bridge | One dispatch |
| Memory | **Best**: packed INT4 stays resident (half of INT8, a quarter of BF16) | Worst: expanded weights | Depends on MLX | Packed weights + tensor descriptor |
| M3/M5 | Both | Both | Both | M5 only |
| Debuggability | Good | Fair | Fair | New API |
| Ceiling | Memory-bound: at 1344x768x124 the weights are the traffic, so ~1.5-2x over INT8 and ~3-4x over BF16 on bandwidth alone (`ESTIMATE`) | 1.0x | 1.0x | 1.2-1.8x over R1 on M5 |

**Verdict: R1 now, R4 later on M5.** MPSGraph cannot keep weights packed, and
R4 is unavailable on M3. R1 is the only route that works on both and keeps
packed weights resident. The prototype in this branch is R1.

### 4.4 Chunked DiT scheduling

Not a shader at all: it is command-buffer and lifetime management.
Current: two command buffers per forward with a 60%-depth split on M5 and a
single validated 30/50 split on M3 (`README.md:616-624`), activation aliasing
that saves 61-99 MiB (`README.md:625-630`), and a retained MPSGraph tensor-data
cache (`README.md:631-637`).

| Dimension | R1 host (ObjC) | R2 MPSGraph | R3 MLX | R4 host (C++) |
| --- | --- | --- | --- | --- |
| Dev cost | Low-medium: pure host code, testable by byte-identity | n/a | Rewrite of the whole scheduler | Medium: new API, same idea |
| Runtime overhead | **This is where the overhead lives**: one encoder per dispatch (`h3_gpu.m:251,272,293,315`) and one graph encode per matmul | Graph-level scheduling inside MPSGraph | MLX's own lazy scheduler | Encoder reuse possible |
| Memory | Activation arena control | Opaque | Different allocator | Same as R1 |
| M3/M5 | Both | Both | Both | M5 only |
| Debuggability | `command_encode_seconds` / `command_wait_seconds` counters | Weak | Good | Good |
| Ceiling | The measured overlap wins are 0.5-1.8% (`README.md:620-622`) | baseline | unknown | similar |

**Verdict: R1 host code.** Chunking is a scheduling change in `h3_gpu.m` /
`h3_dit.c`; there is nothing for a shader to do, and MLX or Metal 4 would be a
rewrite for a low-single-digit-percent return.

---

## 5. Decision matrix

| Kernel | Primary | Secondary / fallback | Why |
| --- | --- | --- | --- |
| Paged / evicted KV attention | **R1 MSL** | R2 MPSGraph for the dense, no-mask case | MPSGraph cannot express paging, eviction or an arbitrary block mask |
| RoLA routing (block scores) | **R1 MSL** | — | Trivial kernel; must run on both M3 and M5 |
| RoLA top-k selection | **Host CPU** | — | 19.5 MB map, a few ms; no reason to put a top-k on the GPU |
| RoLA block-sparse attention | **R1 MSL** | R2 for the dense prefix | Same reason as paged attention |
| RoLA rank-128 correction | **R2 MPSGraph now** | R4 TensorOps on M5 | Small matmuls; keep whatever path is already fastest |
| Fused W4A8 dequant matmul | **R1 MSL** | R4 TensorOps on M5 | Only R1 works on M3 and keeps weights packed |
| Chunked DiT scheduling | **R1 host** | — | Not a kernel |

Net: **MSL (R1) is the answer for everything that is genuinely new**, because
the new work is exactly the work MPSGraph cannot express and MLX will not give
us for free. MPSGraph stays for the dense matmuls it already does well.

---

## 6. Prototypes in this branch

Both are plain MSL (no Metal 4 tensor APIs) following the house style of
`h3_shaders.metal`: BF16 in `ushort` storage with `h3_bf16_to_f32` /
`h3_f32_to_bf16`.

### 6.1 `shaders/spark/h3_sdpa_paged_rola_bf16.metal`

* `h3_sdpa_paged_rola_bf16` — FlashAttention-style online softmax over paged KV
  (`page_table` maps logical block → physical page, `UINT32_MAX` = evicted),
  optional RoLA `[heads, q_blocks, kv_blocks]` block map, tail masking.
  32x64x128 tiling, 4 simdgroups, per-row state, exactly 32,768 B of
  threadgroup memory (the default Apple limit).
* `h3_rola_block_scores` — mean-pooled block QK scores for routing; top-k stays
  on the host.

### 6.2 `shaders/spark/h3_linear_w4a8_bf16.metal`

* `h3_linear_w4a8_bf16` — 64x64x32 tile, packed INT4 weights dequantised into
  threadgroup memory with per-group scales and zero points, `simdgroup_matrix`
  MMA with FP32 accumulators, BF16 output with optional bias. 28,160 B of
  threadgroup memory.

### 6.3 Tests (Android-runnable)

`tests/metal/` holds CPU references that mirror the shaders structurally and a
test binary plus a static shader lint:

| Test | What it pins |
| --- | --- |
| `paging_permutation` | a physical-page permutation is logically invisible (bit-exact) |
| `eviction_equivalence` | evicting a page == removing its keys (bit-exact) |
| `rola_routing` | prefix dense, exactly prefix+keep blocks, top-k really picks the top scores, masked attention == masked oracle |
| `tail_masking` | partial Q block and partial KV block |
| `numerical_stability` | huge logits stay finite and accurate |
| `empty_window` | a fully evicted window returns zeros |
| `leading_masked_block` | a block map whose first block is entirely out of range returns finite zeros (regression for `exp(-inf - -inf)`) |
| `dequant_formula` | nibble/group/zero-point unpack with a non-multiple-of-group tail |
| `gemm_matches_oracle` | tiled W4A8 GEMM vs exact double oracle at M=37 N=53 K=45 G=16 |
| `group_tail_and_alignment` | aligned 64x64x64, signed zero point, zero scales |
| `lint_shaders.py` | brace balance, unique kernel names and buffer indices, threadgroup budget, forbidden APIs, shader/C constant agreement, manifest completeness |

Results on this Android host (gcc 13.3, aarch64):

```
16 checks, 0 failures
all shader checks passed
  h3_linear_w4a8_bf16: threadgroup 28160 B, 7 buffers
  h3_rola_block_scores: threadgroup 512 B, 4 buffers
  h3_sdpa_paged_rola_bf16: threadgroup 32768 B, 6 buffers
```

The suite was mutation-checked, not just run: ignoring eviction in the
reference makes `eviction_equivalence` fail, swapping the weight-tile layout
makes the GEMM test fail, and drifting `H3_BLOCK_Q` or duplicating a buffer
index is caught by the lint.

**These tests do not prove the shaders compile.** They prove the algorithm and
the indexing design, which is what can be checked without a GPU.

### 6.4 Exact Mac commands (BLOCKED here)

Compile and link the prototypes:

```sh
cd /root/workspace/mac-metal/wt/b
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -Wall \
  -c shaders/spark/h3_sdpa_paged_rola_bf16.metal -o build/paged.air
xcrun -sdk macosx metal -std=metal3.1 -Wall \
  -c shaders/spark/h3_linear_w4a8_bf16.metal -o build/w4a8.air
xcrun -sdk macosx metallib build/paged.air build/w4a8.air -o build/spark.metallib
```

Validate that each pipeline builds on a real device (this is the same check the
engine does at `h3_gpu.m:486-501`):

```sh
xcrun -sdk macosx swift -e '
import Metal
let device = MTLCreateSystemDefaultDevice()!
let library = try device.makeLibrary(URL: URL(fileURLWithPath: "build/spark.metallib"))
for name in ["h3_sdpa_paged_rola_bf16", "h3_rola_block_scores", "h3_linear_w4a8_bf16"] {
    let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    print(name, pipeline.maxTotalThreadsPerThreadgroup, pipeline.threadExecutionWidth)
}
print("max threadgroup memory", device.maxThreadgroupMemoryLength)
'
```

Then run the host tests and the numerical comparison against the CPU
references:

```sh
make -C tests/metal test        # runs on macOS too; the references are portable C
```

and on the Mac GPU, dispatch both kernels against the reference outputs using
`tests/metal/` as the expected values (the harness has to be written Mac-side;
it is `BLOCKED` here).

---

## 7. Portability notes (M3 vs M5)

* Everything recommended in Section 5 as R1 uses no Metal 4 API, so it runs on
  M3 today. The prototypes deliberately avoid `<metal_tensor>`.
* On M5, the same kernels can later be upgraded in place to TensorOps behind
  the existing `H3_METAL_HAS_TENSOR` macro (`h3_gpu.m:363-369`), with the MSL
  version kept as the fallback for M3.
* The 32 KiB threadgroup budget in the attention prototype is exactly the
  default limit. A Mac-side run must check
  `device.maxThreadgroupMemoryLength` before adopting it, and should move to
  BLOCK_K=32 double buffering if it is tight.
* `simdgroup_matrix<half>` (prototype B) is available on every Apple GPU family;
  a `bfloat` variant needs a Mac-side check of the GPU family.

## 8. Risks and open questions

1. **MPSGraph SDPA efficiency at S=37,710 is unknown.** It is the current
   70%-of-FLOPs path and nobody has measured it at that length. This is the
   single most important Mac measurement: `H3_PROFILE` on a 1344x768x124
   forward, reading `mps_sdpa_dispatches`, `gpu_seconds` and the per-phase marks.
2. **The 19.3 TFLOP/s anchor comes from S=1866.** Attention was only 10% there.
   Extrapolating to S=37,710 assumes the SDPA scales as well as the matmuls,
   which is exactly what is unproven.
3. **RoLA's block map at 56 heads is 19.5 MB and rebuilt per step.** That is
   fine for memory but it is 19.5 MB of reads per layer if not cached; it should
   be built once per evaluation, not per layer.
4. **INT4 packing format is not decided.** Prototype B assumes little-nibble
   first with per-group asymmetric zero points; the quant task (t4, worktree c)
   owns the format and this kernel must follow it.
5. **Eviction policy is a scheduler question, not a kernel question.** The
   kernel supports it; which chunks to evict belongs to the memory task (t5)
   and the streaming design.
6. **MLX cannot be dismissed on performance alone** but it is dismissed here on
   integration cost: 0 lines of MLX runtime today, and every kernel would have
   to be re-expressed in MLX's own Metal kernels or written as custom Metal
   anyway.

## 9. References

* h3.c worktree at `8974cc055ea9c02fcd14cc27dfda3e1027c05153`:
  `h3_gpu.m`, `h3_gpu.h`, `h3_shaders.metal`, `h3_metal.m`, `h3_dit.c`,
  `h3_host.c`, `README.md` (line numbers above).
* Spark: `sparkstreamer/backends/minimax_h3/rola.py`,
  `rola_config.py`, `sparkstreamer/serving/cache.py`,
  `sparkdiffusion/networks/wan_rola_attention.py`.
* h3.c design charter `docs/design/w4a8_program_charter.md` on
  `origin/rd/dot-h3c-metal` (W4A8 direction, Strata coexistence budget).
