# R03-A — Integrating the Spark chunk scheduler, KV eviction and RoLA sparse attention into h3.c

Status: **design + portable CPU oracle**. Mac compilation, GPU timing and end-to-end video
quality are **BLOCKED** in this session (no Mac worker: SSH authentication failed), so no
Mac performance number below is PASS. Every number is labelled FACT, INFERENCE, ESTIMATE
or BLOCKED.

Owner: algo (team spark-mac-r03, task t1). Branch `spark/r03/a`, worktree
`/root/workspace/mac-metal/wt/a`.

Sources and pinned commits (all read directly, 2026-12-10):

| Repo | Commit | Use |
| --- | --- | --- |
| AlibabaResearch/SparkDiffusion (`/root/workspace/spark-official/SparkDiffusion`) | `307f03212a868721c8a1a7b90c84bcfdad81b793` | Spark algorithms |
| liuxb99/h3.c (`/root/workspace/research/h3.c`), main / this worktree | `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | engine baseline |
| h3.c, `origin/rd/dot-h3c-metal` (most advanced branch) | `cb2e7950d669457ac3b47886cdb87b660f066459` | prior Sol-Attn / R52 measurements |
| h3.c, `origin/feat/mac-pika-flex` | `8595ee98d596891e02ec2acc0c917df249da9b10` | Pika Flex research branch |
| tela-mobile (`/root/workspace/tela-mobile`) | `a9013ce8d6d1885c1dbc4f425155ec67a096222a` | AnyFlow2 preset/converter/oracle |

---

## 1. What the three Spark optimisations actually are

### 1.1 Chunk scheduler

SparkStreamer is a **chunk-causal autoregressive** audio-video rollout, not a
full-sequence diffusion pass. One "chunk" is 5 video latent frames; denoising runs 4 SGF
steps (or N Euler steps) per chunk; each finished chunk is committed to the KV history and
the next chunk starts. The chunk grid, step loop, commit and decode-overlap are in the
serving pipeline.

- `sparkstreamer/serving/pipeline.py:382-385` — `DENOISING_STEPS = 4`, `CHUNK_LATENTS = 5`,
  `HISTORY_CHUNKS = 5`.
- `pipeline.py:387-400` — `shift_sigma` (the same formula as h3.c) and
  `stage2_timesteps` / `stage2_audio_timesteps` (4-step grid, shift 12 / 3).
- `pipeline.py:423-461` `sample_chunk` (4-step SGF, `relay_steps` reuses the velocity /
  noise path), `pipeline.py:489-511` `sample_chunk_euler`, `:516-550`
  `sample_chunk_euler_av`.
- `pipeline.py:2960-3005` per-chunk AV commit; `pipeline.py:3079-3092` chunk dispatch;
  `pipeline.py:2401-2402` decode of chunk *i* overlaps generation of chunk *i+1* on a
  separate stream.
- `pipeline.py:2632-2657` `ar_diffusion_kv_cache_spec`: `frames_per_block=5`,
  `window_frames=25`, `head_size=128`, one KV branch.
- `docs/inference.md:216-270` documents the KV history modes (`gt`, `self`, `gt_video`,
  `gt_audio`) and that "each chunk is computed exactly as in the 158-frame rollout (KV
  window of the 5 most recent clean chunks, window-local positions)".

So the scheduler is really **three coupled policies**: (a) a sigma/step grid per chunk,
(b) a bounded history window, (c) commit/rollout ordering with overlapped decode.

### 1.2 KV eviction

The KV cache is a sliding window of the last `HISTORY_CHUNKS` clean chunks plus the
current chunk; there is no growth with video length. Two implementations exist:

- Request-owned cache `SparkARServingKVCache` (`sparkstreamer/serving/cache.py:275-400`):
  per-layer list of `(chunk, key, value)`, `commit_chunk` keeps `[-HISTORY_CHUNKS:]`
  (`cache.py:313-336`), and older entries can live in host memory. `offload` +
  `gpu_chunks` decide how many of the window's chunks stay on the GPU
  (`cache.py:171-196`, `:320-330`); `_HostWindowStager` (`cache.py:208-272`) double-buffers
  host→device windows on a copy stream with CUDA events.
- vLLM-Omni paged cache `RawKVWindow` (`cache.py:412-497`): history is addressed through
  a block table; an evicted block appears as `null_block_id` and the code **refuses** to
  return history containing it (`cache.py:444-445`). `history()` slices
  `min(chunk_index, history_chunks)` chunks ending at `num_computed_tokens`
  (`cache.py:430-460`).

Assumption about the kernel: attention consumes an explicit list of clean K/V chunks
(and can consume them from host staging); it does not need a growing cache, and the
window is positional ("window-local positions" in `docs/inference.md:269`).

### 1.3 RoLA sparse attention

RoLA = **routed block-sparse attention + a low-rank linear-attention compensation +
a learned gate**. In serving (`sparkstreamer/serving/rola.py`):

- Config: `block_size=64`, `topk_ratio=0.1`, `rank=128`, `force_current_block=True`,
  `dense_chunks=1` (`rola_config.py:12-56`, `serving/rola.py:37-61`).
- Routing (`rola.py:151-198`): pool Q and K per block by **mean**, score each
  (query block, key block) pair with the pooled dot product, keep the **prefix blocks**
  (text + conditioning video + audio) always, then top-k over the *video* blocks with
  `k = max(1, floor(topk_ratio * video_blocks))`, then force the block(s) covering the
  current chunk (`_forced_offsets`, `rola.py:130-148`).
- Sparse kernel (`rola.py:201-288`): reference torch loop, Triton exact LUT kernel,
  FlashInfer block-sparse, or dense fallback. The block map is compiled to a compact LUT
  (`sparkstreamer/serving/rola_sparse_exact.py:117-205`).
- Low-rank branch (`rola.py:463-521`): `q_lr = silu(proj_q(q))`, `k_lr = silu(proj_k(k))`,
  `kv_lr = k_lrᵀ·sparse_value`, `lowrank = rms_norm(q_lr·kv_lr)`,
  `gate = sigmoid(gate_proj(q) + gate_bias)`, and the output is
  `scale * (sparse/scale + gate*lowrank)` with `scale = sqrt(mean(sparse²)+eps)`.
  `rank == head_dim` (128) in the H3 checkpoint, so `proj_q/proj_k` are square.
- `dense_chunks=1`: the first chunk runs dense attention (`serving/attention.py`
  RoLA branch: `control.chunk_index < control.rola.config.dense_chunks`).

Kernel assumptions: head_dim 128, BF16, block 64 for FlashInfer, prefix rows always exact,
and the sparse kernel can consume an arbitrary boolean block map (or a LUT with a
per-query-block max-k). RoLA's selection is **per (batch, head, query block)**; it is not a
causal mask.

---

## 2. h3.c baseline and hook points

### 2.1 Attention / DiT path

- `h3_dit.c:1912-1935` is the whole attention step of a block: grouped QKV projection +
  QK-norm + RoPE (`h3_gpu_grouped_qkv_linear_rope_{bf16,int8}`), then
  `h3_gpu_sdpa_bf16(...)` (full, non-causal), then the output projection (int8 or bf16).
- `h3_gpu.m:1448-1520` caches an MPSGraph SDPA graph per shape; `h3_gpu.m:1522-1575`
  encodes it. The Metal shader file contains fused RoPE/PRoPE/gate kernels, not the SDPA
  itself. `h3_gpu.h:493-497` exposes it.
- Layout: `sequence = text rows + conditioning video rows + audio rows + target video
  rows`; `video_target_start` and `video_rows` delimit the target (`h3_dit.c:336-374`,
  `:454-471`). Head count 56, head_dim 128, hidden 5376, 50 blocks
  (`h3_dit_schedule.h:12-22`).

### 2.2 KV storage

**There is no attention KV cache in h3.c, on any branch.** `git grep -il 'kv[_ ]cache'`
over all 18 branch tips matches only `tests/bench_dit.c`, which is a benchmark of the
cooperative QKV *projection buffer* cache, not an attention KV cache. The DiT re-runs all
rows on every Euler step; the only cross-step state is the previous velocity
(`h3_dit.c:2512-2560`, `:2645-2720`). The video VAE does have a chunked decode window
(`h3_video_vae.c:15-16`, `:960-1030`: first chunk 22 frames, then 17 frames per 5 latent
frames).

### 2.3 Prior scheduler / sparse work on h3.c branches

Checked with `git branch -r`, `git log --all --grep`, and `git grep` per branch tip.

| Finding | Where | Label |
| --- | --- | --- |
| Block-sparse attention ("Sol-Attn") is already implemented on many branches; introduced by `7f9d549` | `origin/rd/dot-h3c-metal:h3_dit.c:2390-2416`, `:3698-3732`; `h3_gpu.m:5062-5140`; `h3_shaders.metal:4654-4860` | FACT |
| Sol-Attn selection rule: block 128, threshold `mean + tau*std` of pooled block scores over the video target window; prefix rows and prefix KV blocks always exact; dropped blocks are compensated with pooled value × block score in the online-softmax denominator; `tau` from `H3_SOL_ATTN` (default 1.3), scratch allocated only when `sequence >= 512` | `h3_shaders.metal:4620-4860` | FACT |
| Sol-Attn v1 A/B on M5 Max 128 GB, 640×352, 13 frames, 6 steps: exact baseline denoise **4.362 s** vs Sol-Attn τ=1.3 **14.774 s** (3.4× slower), and the output was pure noise; a degenerate all-exact run was also noise, so the v1 kernel/frame is broken, not just the selection | `docs/evidence/2026-11-25_solAB.md` (branch `origin/rd/dot-h3c-metal`) | FACT (measured Mac time) / FAIL (quality) |
| R52: at 1344×768×124f, attention is ~70 % of denoise time; after 40 blocks + token reduction 2:48, 26.1 s/step = GEMM ≈18 s + attention ≈8 s | `docs/evidence/h3_lead_r52_20261207/R52_RECORD.md:210-235` | FACT (measured Mac time) |
| Bounded exact SDPA tiling exists (`H3_DIT_EXACT_SDPA_TILE`) | `origin/rd/dot-h3c-metal:h3_dit.c:3690-3710` | FACT |
| Token reduction (pooling video rows) already exists and is a large lever | `h3_dit.c:454-500`, `:1150`; R52 record §11 | FACT |
| Velocity reuse / extrapolation across steps exists (`H3_REUSE_STEPS`) | `h3_dit.c:2512-2560`, `:2615-2720` | FACT |
| No knots schedule, no renoise, no LoRA loader, no Sol-Attn on the main baseline (`8974cc0`) | design doc `docs/design/2026-11-25_h3c_Pika_Flex_移植設計.md` §2 (branch `feat/mac-pika-flex`), re-verified by grep in this worktree | FACT |
| The Pika Flex six-step recipe is design-only on `feat/mac-pika-flex`: `git grep -iE 'knots\|renoise\|pika\|flex'` over `*.c/*.h/*.m/*.metal` returns no source hits | branch tip `8595ee9` | FACT |

Consequence: any proposal must **build on Sol-Attn**, not pretend sparse attention is new.
Also note that h3.c has *two* sigma grids: `h3_schedule_build` uses the integer rounded
1000-point grid (`h3_host.c:129-148`) while `h3_serving_schedule_build` uses the exact
rational grid (`h3_host.c:150-163`). They differ by up to ~4e-4 in sigma at 6 steps and
agree exactly at 4 steps (asserted by the oracle). Spark and tela-mobile use the exact
rational grid, so a 6-step comparison must pin which grid is used.

### 2.4 Exact hook points for the proposed work

| Hook | Location | What goes there |
| --- | --- | --- |
| H1 attention dispatch | `h3_dit.c:1924-1935` (`head_major_attention_output` / `h3_gpu_sdpa_bf16`) | route to a RoLA-style selector + sparse kernel; keep the dense call as fallback |
| H2 QKV already in [rows, heads, 128] row-major | `h3_dit.c:1900-1912`, buffers `query/key/value` | no layout change needed for block pooling |
| H3 block-selection scratch | `h3_dit.c:1400-1440` (tensor alloc) and Sol-Attn's `:2390-2416` pattern | pooled Q/K, score matrix, thresholds, LUT |
| H4 prefix/target boundary | `video_target_start`, `video_rows` (`h3_dit.c:336-374`) | prefix rows = `[0, video_target_start)`; always-dense sink |
| H5 step schedule | `h3_host.c:129-163` (`h3_schedule_build`, `h3_serving_schedule_build`) | explicit knot list (Pika) / final-step scale (AnyFlow2) |
| H6 step reuse | `h3_dit.c:2512-2560`, `:2615-2720` | relay/extrapolation policy; interacts with sparse routing |
| H7 VAE chunk window | `h3_video_vae.c:960-1030` | the only real chunk/window scheduler already in the engine |
| H8 (future) AR rollout | does not exist | KV window/eviction only becomes meaningful here |

---

## 3. Integration design

### 3.1 What maps directly (P0/P1) and what does not (P2)

**P0 — portable policy oracle (done here, `tests/test_spark_window.c`).** Reimplement in
plain C, with a brute-force reference, (a) the KV sliding window + host-offload +
paged-eviction policy and (b) the RoLA block-selection rule (prefix always,
top-k video blocks, forced current block). This is testable on the phone and is the
specification the Metal port must match.

**P1 — sparse attention in the DiT (the real lever).** Replace H1's dense SDPA with a
RoLA-style kernel:
1. pool Q/K per 64-row block per head (mean);
2. score, keep prefix blocks + `topk_ratio` of video blocks + current block;
3. run exact attention on selected blocks, and add the low-rank path
   (`q_lr = silu(Wq q)`, `kv_lr = k_lrᵀ v`, `lowrank = rms_norm(q_lr kv_lr)`,
   gated combination).

The low-rank branch needs the trained `proj_q/proj_k/gate_proj/gate_bias` tensors. The
official H3 checkpoint does **not** contain RoLA weights (they are Spark-trained), so on
the h3.c native checkpoint the low-rank branch is unavailable; only the routed block
sparse attention (with Sol-Attn-style pooled compensation) is portable. This is a hard
asset dependency: **BLOCKED** unless a RoLA-finetuned H3 checkpoint is provided. The
block-selection policy itself is checkpoint-free and can be validated with the oracle.

**P2 — chunk scheduler / KV eviction.** These only make sense for a chunk-causal AR
rollout. The H3 DiT in h3.c is a **bidirectional full-attention diffusion transformer**
over the whole latent; making it chunk-causal changes the model semantics (the official
H3 was not trained with a causal video mask). The audio sub-path does have causal pieces
(`h3_gpu_sdpa_causal_f32`, `h3_gpu_gqa_causal_bf16` for the text encoder), but the DiT
attention is non-causal (`h3_gpu.m:1607-1612`). Therefore:
- Porting the KV window/eviction as-is would give **zero speedup** in the current engine
  (there is no KV reuse across Euler steps) and cannot be validated without the AR mode.
- The honest option is to treat P2 as an *optional product mode*: add a chunk-causal
  rollout driver (5-frame chunks, window of 5 clean chunks, host offload) that mirrors
  Spark, and gate it behind a flag. Quality must then be validated against the
  full-attention baseline on a Mac; it is a different sampling procedure, not an
  optimisation of the existing one.
- The decode-overlap idea (decode chunk *i* while denoising chunk *i+1*) is directly
  usable and cheap: h3.c already decodes the VAE chunk-by-chunk; overlapping DiT and VAE
  on two command queues is a scheduler change with no model change.

### 3.2 Data structures and memory traffic (Metal)

For a sequence `S`, `H=56` heads, `d=128`, BF16:

- Dense SDPA: Q/K/V each `S·H·d·2` bytes; score matrix is never materialised
  (MPSGraph fused), traffic ~`4·S·H·d·2` plus the quadratic compute.
- RoLA selection scratch: pooled Q/K/V `3·H·ceil(S/64)·128` BF16, scores
  `H·nqb²` F32, thresholds `H·nqb` F32, LUT `H·nqb·maxk` U32. At `S≈125k`, `nqb≈1953`,
  `H=56`: scores = 56·1953²·4 ≈ 854 MiB (too big), pooled ≈ 3·56·1953·128·2 ≈ 84 MiB,
  LUT with maxk≈10 % ≈ 85 MiB. Sol-Attn uses block 128 → `nqb≈977`, scores ≈ 213 MiB.
  **Recommendation: keep block 128 for selection (Sol-Attn's choice) or fuse the
  score/selection pass per head to avoid the O(nqb²) buffer.** This is a real design
  constraint the oracle documents.
- Sparse attention reads only selected K/V blocks: expected key traffic
  `≈ (prefix_blocks + 0.1·video_blocks + 1)/total_blocks` of dense, i.e. ~10-15 % for a
  video-dominated sequence.

### 3.3 Correctness constraints

- Prefix rows/KV blocks must stay exact (text + conditioning video + audio), as in both
  Sol-Attn and RoLA. Dropping them changes the conditioning.
- The forced current block is needed because pooled scores under-rank the block that
  contains the current chunk's own rows.
- Pooled mean is computed over the **video window only** in Sol-Attn
  (`h3_shaders.metal:4654-4678`); RoLA pools over all rows of a block. The oracle
  implements the RoLA rule and a Sol-style variant to make the difference testable.

### 3.4 Portable oracle delivered with this document

`tests/test_spark_window.c` (plain C11, libc + libm only) implements and cross-checks
against independently written brute-force references:

- **KV window/eviction/offload**: the retained window after N commits is `[max(0,N-W), N)`,
  the newest `gpu_chunks` entries are device-resident, evicted chunks have a null paged
  block, staged payload checksums are preserved, and history never exposes an evicted
  block.
- **RoLA routing**: prefix blocks always kept, exactly `max(1, floor(ratio*video_blocks))`
  video blocks kept, every kept (non-forced) block scores at least as high as every
  dropped block, forced current blocks present, ratio 1.0 and all-prefix edge cases.
- **Sol-Attn threshold rule** (prior art): higher τ never selects more blocks.
- **Work model** (arithmetic only, ESTIMATE): sparse/dense KV work at the 124-frame
  production shape (≈0.112 at topk 0.1, block 128, prefix 1600 rows).
- **Sigma grids**: h3.c 1000-point and serving grids, Pika Flex 6-step knots, Spark
  4-step, AnyFlow2 4-step (0.6/0.5), with hard-coded independently computed vectors,
  strict monotonicity, Pika ≠ uniform-6, and the 1000-point vs rational-grid difference.

Run: `make spark-oracle` (or `make CC=gcc spark-oracle` on Linux/Android). Result on this
phone (Android proot, gcc 13.3.0): **1350 checks, 0 failures** (FACT, CPU only; it says
nothing about Mac GPU performance).

---

## 4. Compatibility with AnyFlow2 4-step and Pika Flex 6-step

### 4.1 Sigma grids (exact math, FACT)

h3.c builds `sigma_i = shift·b_i / (1 + (shift-1)·b_i)` with `b_i = (1000 - (i*1000)/steps)/1000`
(`h3_host.c:129-148`); Spark uses the same closed form (`pipeline.py:387-390`);
tela-mobile uses the same `shift_sigma` (`native/src/models/common/sampler.h:100-104`).
The distribution grids differ only in the **raw knot list**:

- h3.c uniform 6 steps: base `[1, 5/6, 4/6, 3/6, 2/6, 1/6, 0]` →
  `[1, .98361, .96, .92308, .85714, .70588, 0]`.
- Pika Flex 6 steps: knots `[1000,750,500,250,100,40,0]` (raw `[1,.75,.5,.25,.1,.04,0]`) →
  `[1, .97297, .92308, .8, .57143, .33333, 0]`. This exact vector is used as a test
  fixture in tela-mobile (`native/tests/cpu/model_anyflow2.cpp:209`). So Pika Flex is
  **not** the uniform 6-step grid; it is a hand-chosen knot list.
- Spark 4-step SGF: raw `[1,.75,.5,.25,0]` → `[1, .97297, .92308, .8, 0]`. It shares the
  first four sigmas with Pika's 6-step but replaces the last three intervals with one
  jump to zero.
- AnyFlow2 4-step: `shifted_schedule(4, 12, 1, final_step_scale)` compresses the last raw
  interval (`sampler.cu:374-401`): with scale 0.6 (Ref2VA) →
  `[1, .9689441, .90566038, .70588235, 0]`; with 0.5 (T2VA) →
  `[1, .96774194, .9, .66666667, 0]` (oracle values in `model_anyflow2.cpp:102-107`).
  So AnyFlow2's grid is **not** the uniform 4-step grid; the final step is smaller and
  every intermediate sigma is shifted.

Consequence for sparse routing: the block map is recomputed per step from the current
Q/K, so a different grid means different Q/K statistics at each selection. There is no
mathematical guarantee that a top-k ratio tuned on a 6-step grid is optimal on a 4-step
grid. This must be measured, not assumed.

### 4.2 CFG

Both AnyFlow2 and Pika presets run `cfg=1.0` (`tela-mobile/native/presets/anyflow2-*.txt`),
i.e. one DiT evaluation per step. h3.c supports CFG by batch/rows; with CFG=1 there is no
extra NFE. Sparse attention with CFG>1 would run twice per step and the negative branch
would need its own block map (or a shared, conservative map). The 4-step/6-step recipes
here are CFG-free, so this is a non-issue for them but a risk for other recipes.

### 4.3 Velocity reuse / relay

Spark's `relay_steps` reuses the previous velocity/noise path inside `sample_chunk`
(`pipeline.py:429-455`); h3.c has `H3_REUSE_STEPS` + extrapolation
(`h3_dit.c:2512-2560`). Both reduce NFE. Interaction with sparse attention is
**non-additive**: if a step is skipped, the sparse routing of the neighbouring step is
computed on a stale trajectory, and an extrapolated velocity is not the velocity the
sparse selector would have produced. The reuse policy must be A/B'd with sparse on/off.

### 4.4 Token reduction

h3.c pools video rows at selected blocks (`h3_dit.c:454-500`). Token reduction changes
`rows` and therefore the block count and the pooled scores. In the Sol-Attn dispatch the
sparse branch is explicitly disabled when `token_reduction_active` or
`rows != dit->sequence` (`origin/rd/dot-h3c-metal:h3_dit.c:3716-3719`). Any new sparse
path must make the same guard explicit, and the A/B must be a 2×2 (token reduction
on/off × sparse on/off).

### 4.5 Streaming

h3.c streams DiT weights from SSD (`--ssd-streaming`) and decodes the VAE in 17-frame
chunks. Sparse attention reduces compute but not weight traffic; with SSD streaming the
kernel is bandwidth-bound, so the relative gain of sparse attention is smaller than in
resident mode. Conversely, KV host offload (Spark) competes with weight streaming for the
same SSD/PCIe bandwidth. Measure separately: resident vs streamed.

### 4.6 Explicit interaction statement

The three factors are **not multiplicative**:

`T_end = T_load + N_steps · (T_gemm + T_attn(sparse, reuse, tokens)) + T_decode`.

- Sparse attention only reduces `T_attn`, whose share shrinks when steps are distilled
  (4-step AnyFlow2 has 4 evaluations, but each evaluation is the same cost as one
  evaluation of a 6-step run) and when token reduction is on (R52: attention drops from
  ~70 % to ~30 % of denoise). So sparse × fewer steps: the step factor is exact
  (fewer evaluations), the sparse factor applies inside each evaluation but its *share*
  is unchanged per evaluation. Actually the sparse factor per evaluation is independent
  of the number of steps; the product is multiplicative **only** if the routing quality
  and kernel efficiency do not depend on the step grid. That is the assumption to test.
- KV eviction only reduces *memory*, not time, in the current engine; in an AR mode it
  trades recompute for memory and may *increase* time.
- Velocity reuse reduces NFE; combined with sparse it can reduce quality further than
  either alone.

---

## 5. A/B experiment matrix (Mac)

Each row is a single variable; all runs use the same seed, prompt, resolution and the
canonical unified benchmark (1344×768, 124 frames, full audio MP4) when feasible, or a
reduced canvas for screening with the canvas recorded.

| ID | Grid | Sparse | Reuse | Token reduction | Measures |
| --- | --- | --- | --- | --- | --- |
| A0 | uniform 6 | off | off | off | baseline |
| A1 | uniform 6 | RoLA topk 0.1 | off | off | sparse only |
| A2 | uniform 6 | RoLA topk 0.2 | off | off | topk sensitivity |
| A3 | Pika knots 6 | off | off | off | grid only |
| A4 | Pika knots 6 | RoLA 0.1 | off | off | grid × sparse |
| A5 | AnyFlow2 4 (scale .6) | off | off | off | grid only |
| A6 | AnyFlow2 4 | RoLA 0.1 | off | off | grid × sparse |
| A7 | AnyFlow2 4 | RoLA 0.1 | relay 1 | off | sparse × reuse |
| A8 | uniform 6 | RoLA 0.1 | off | on (2:48) | sparse × token reduction |
| A9 | uniform 6 | RoLA 0.1 | off | off | streamed vs resident (memory A/B) |

Record per run: DiT denoise seconds, attention seconds (profile), peak unified memory,
swap, VAE seconds, mux seconds, and a 5-frame contact sheet for visual QC. The
interaction term is `T(A4) - T(A3) - T(A1) + T(A0)` (difference-in-differences), not a
product of ratios. Acceptance of a sparse gain requires the DiD term to be negative and
the visual QC to pass.

---

## 6. Expected gains (ESTIMATE)

All ESTIMATE. Derivation uses the measured Mac attention share from R52
(`R52_RECORD.md:210-235`), not a multiplication of vendor speedups.

- Attention FLOP reduction from RoLA at topk 0.1 over a ~98 % video sequence:
  `keep ≈ prefix_blocks + 0.1·video_blocks + 1`. For 1344×768×124,
  `S_video ≈ 124,992`, `nqb(block 128) ≈ 977`; with ~10 prefix blocks:
  `keep ≈ 10 + 0.1·967 + 1 ≈ 108` of 977 → ~11 % of dense KV work.
  Assuming the sparse kernel is as efficient per element as dense, the attention
  time would fall ~9×; realistically the Sol-Attn v1 kernel was 3.4× *slower* per
  element at small sizes, and block gather hurts coalescing. ESTIMATE net attention
  speedup: **1.3×–4×**. That maps to denoise 156.6 s → **125–145 s** (6-step, tr 2:48)
  or 217.7 s → **175–205 s** (40 blocks, no tr), i.e. an end-to-end single-shot
  **ESTIMATE ~190–225 s** including 80 s VAE decode. This does not reach 120 s.
- KV eviction in the current engine: **0 %** (no KV reuse). In an AR mode: memory cap
  only, time **-10 % to +10 %** ESTIMATE (recompute vs staging).
- Chunk scheduler: decode/generate overlap is the only time-positive part,
  **ESTIMATE 3–8 %** of end-to-end when VAE decode is 30-80 s; the AR restructure itself
  is quality-risky and not a speed claim.
- Velocity reuse: already measured as a step reduction; with sparse it is a quality
  trade, not a free multiplier.

No Mac performance number is PASS in this document.

---

## 7. Risks

1. **No RoLA weights in the native checkpoint** -> the low-rank branch cannot run;
   only routed sparse attention is portable. (Asset blocker.)
2. **Sol-Attn v1 precedent**: a sparse path that was 3.4x slower and produced noise.
   Any new kernel must be numerically validated per block against dense SDPA on a Mac
   before timing, and the selection rule must be oracle-tested (done here on CPU).
3. **Prefix sink**: dropping text/conditioning/audio blocks silently changes the
   conditioning; the oracle asserts prefix blocks are always kept.
4. **MPSGraph vs native dispatch**: the dense path is MPSGraph; a native sparse kernel
   must beat a well-tuned fused SDPA, not a naive one.
5. **Unified memory**: selection scratch (`nqb^2` scores) can be hundreds of MiB at
   124 frames if block 64 is used; block 128 or fused selection is required to stay in
   budget alongside 34 GB of weights.
6. **Quality**: top-k routing is heuristic; there is no error bound. Dense fallback and
   a per-step routed-block audit are mandatory.
7. **Grid dependence**: topk tuned on 6 steps may not transfer to 4 steps
   (AnyFlow2/Pika), because each step evaluates a different sigma and Q/K statistic.
8. **Do not assume multiplication**: a sparse gain measured at 6 steps does not imply
   the same absolute saving at 4 steps.
9. **Grid bookkeeping**: h3.c has two 6-step sigma grids (1000-point rounded vs exact
   rational); comparisons must pin one.

---

## 8. Mac verification handoff (BLOCKED here)

Mac compilation and timing are BLOCKED in this session (SSH auth failure). The first Mac
command an operator should run, after checking out `spark/r03/a`:

```sh
cd <h3.c checkout> && make h3 && \
  ./h3 -d <MiniMax-H3 model dir> -p '<canonical prompt>' \
      --width 1344 --height 768 --frames 124 --steps 6 --seed 20261125 --profile
```

Then enable the sparse path once the Metal kernel lands (`H3_SPARK_ATTN=<topk>` proposed,
mirroring `H3_SOL_ATTN`). Until then only the CPU oracle can be run.

---

## 9. References

See the pinned-commit table at the top. Additional evidence:
`docs/evidence/2026-11-25_solAB.md`, `docs/evidence/h3_lead_r52_20261207/R52_RECORD.md`,
`docs/design/2026-11-25_h3c_SolH3目標架構.md`,
`docs/design/2026-11-25_h3c_Pika_Flex_移植設計.md` (all on `origin/rd/dot-h3c-metal` /
`origin/feat/mac-pika-flex`), and SparkDiffusion `docs/inference.md`.
