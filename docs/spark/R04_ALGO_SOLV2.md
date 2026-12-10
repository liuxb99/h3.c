# R04-A: Sol-Attn v1 autopsy, v2 routing design and step-grid routing oracle

**Task:** t7 (R04-A) · **Author:** algo · **Date:** 2026-12-10
**Worktree:** `/root/workspace/mac-metal/wt/a` · **Branch:** `spark/r04/a`
**Base:** `spark/r03/integration` @ `58c406b2e8fc5a5bf6ca6858944e1d668b5e3c0e`
**h3.c main:** `8974cc055ea9c02fcd14cc27dfda3e1027c05153`
**Sol-Attn branch (most advanced):** `origin/rd/dot-h3c-metal` @ `cb2e7950d669457ac3b47886cdb87b660f066459`
**Sol-Attn introduced by:** `7f9d549`

Status vocabulary: **FACT** (read in source or measured), **DERIVED**
(arithmetic from shapes/code), **ESTIMATE** (unmeasured projection),
**INFERENCE** (conclusion from evidence, not directly proven), **BLOCKED**
(needs a Mac), **PROXY** (routing-quality proxy, not video quality).

No Mac performance number is claimed here. The one Mac measurement quoted is
the existing v1 A/B, which is a measured FAIL.

---

## 0. Method

1. Read the v1 implementation end to end on `origin/rd/dot-h3c-metal`
   (`h3_dit.c`, `h3_gpu.m`, `h3_shaders.metal`), and the A/B evidence
   `docs/evidence/2026-11-25_solAB.md`.
2. Re-derive its cost per kernel from the dispatch geometry, buffer sizes and
   the inner loops. Nothing below depends on a Mac being available.
3. Design v2 as a host/GPU split with a fixed block budget and an MMA-friendly
   tile, and specify the kernel contract for R04-B.
4. Extend the portable oracle (`tests/test_spark_routing.c`) to measure
   attention-mass recall vs block budget for the AnyFlow2 4-step, Pika Flex
   6-step and Spark 4-step grids.
5. Probe GitHub (not the local workspace) for the AI-Movies-go and "Fast H3"
   archaeology.

---

## 1. What v1 is (code map)

| Piece | Location | Notes |
| --- | --- | --- |
| Enable + scratch allocation | `h3_dit.c:2390-2416` | `H3_SOL_ATTN` env, default `tau=1.3`, only if `sequence >= 512`, not SSD-streaming |
| Dispatch decision | `h3_dit.c:3698-3732` | only when `!token_reduction_active`, `rows == sequence`, `index >= 2` (first 2 blocks dense) |
| Host encode | `h3_gpu.m:5062-5151` | one compute encoder, 4 dispatches, `direct_dispatches += 4` |
| `h3_sol_block_pool_bf16` | `h3_shaders.metal:4654-4676` | mean-pool Q/K/V over the video window |
| `h3_sol_block_scores_bf16` | `h3_shaders.metal:4679-4716` | pooled QK scores, per-row mean/std threshold |
| `h3_sol_block_select_bf16` | `h3_shaders.metal:4718-4765` | per-head compaction of blocks over threshold |
| `h3_sol_attn_bf16` | `h3_shaders.metal:4768-4860` | exact attention on selected blocks + pooled compensation |
| A/B evidence | `docs/evidence/2026-11-25_solAB.md` | M5 Max 128 GB, 640x352, 13 frames, 6 steps, seed 20261125, CFG 1.0 |

Measured result (FACT, the only Mac measurement in this document):

- exact dense baseline: **4.362 s** denoise, attention 300 ops, peak 18.631 GiB;
- Sol-Attn tau=1.3: **14.774 s** denoise (3.39x slower), attention 12 ops,
  peak 18.631 GiB, output **pure noise** (vision-checked);
- degenerate all-exact run (tau=-1000): also **pure noise**.

---

## 2. Correctness autopsy: why v1 produced noise

### 2.1 Bug A (FACT): the score kernel compares pooled Q with pooled Q

The pool kernel writes `pooled` as `[which][heads][nqb][128]`
(`h3_shaders.metal:4670`). The score kernel computes

- query offset `cq = (h*nqb + i)*128` (`:4688`) - correct, `which=0`;
- key offset `ck = (h*nqb + j)*128` (`:4702`) - **missing the `heads*nqb*128`
  plane offset for `which=1`**.

So every block score is a dot product of pooled Q with pooled Q. The routing
decision is effectively independent of K. The same line is unchanged on all
six branches that carry Sol-Attn (`rd/dot-h3c-metal:4702`,
`lead_r40:4669`, `mi04_h3unified:4669`, `docs/evidence/h3_r08_emu:4669`,
`r11_unif_engine:4669`, `feat/mac-pika-flex:4669`). The scores are also used
for the compensation logits in the attention kernel (`:4832-4838`), so the
compensation is wrong for the same reason.

### 2.2 Bug B (FACT, design-level): the pooled compensation is not mass-preserving

For a dropped key block the kernel adds one pseudo-key with logit
`s = scale * (q_pool . k_pool)` and value `v_pool`
(`h3_shaders.metal:4828-4840`), i.e. it adds `exp(s)` to the softmax
denominator and `exp(s)*mean(V)` to the numerator. A 128-key block's true
contribution is `sum_j exp(q.k_j)` (roughly `128 * exp(mean + var/2)`) and
`sum_j exp(q.k_j) v_j`. The compensation is therefore short by a factor of
order 128 in mass and replaces the weighted value by the unweighted mean. Even
with correct scores this systematically under-weights the dropped blocks.

### 2.3 Bug C (FACT): the threshold budget is unbounded and data-dependent

`threshold = mean + tau*std` over the video blocks (`:4714`). There is no
guarantee on how many blocks survive. In a low-variance score row almost
nothing survives; in a high-variance row a large fraction does. The kernel's
cost and the output quality both become input-dependent, which is exactly what
a real-time engine cannot schedule. (The R04 routing oracle measures this:
tau=1.3 kept 1.2-1.3 of 14 video blocks on average while recovering only
25-31% of the attention mass - PROXY numbers, §6.)

### 2.4 Bug D (FACT): per-row binary search per key block

For every query row and every key block the attention kernel binary-searches
the selected list (`h3_shaders.metal:4804-4812`), inside the block loop. With
`maxk` entries this is `log2(maxk)` dependent global loads per (row, block), on
top of the K/V loads, and it is divergent across rows.

### 2.5 Unresolved (INFERENCE): the all-exact run was also noise

Bugs A and B do not explain the degenerate run (tau=-1000 makes every block
exact, so neither selection nor compensation is used) still producing noise.
Candidate causes not yet excluded: the `sel_offsets`/`sel_indices` buffers are
allocated as `i8` tensors of `4*count` bytes but consumed as `uint32`
(`h3_dit.c:2411-2415`), so any mismatch between element counts and 4-byte
stride is a silent out-of-bounds; the online-softmax rescale across 64-key
sub-tiles (`:4842-4856`); or the output layout expectation. This is an open
item for R04-B and must be closed with a CPU reference before any timing.

**Conclusion:** v1 is not "a sparse kernel that is slow"; it is a broken
routing pipeline whose kernel is also inefficient. v2 must be validated
numerically per block against dense SDPA on the Mac before it is timed.

---

## 3. Performance autopsy: why 3.4x slower

All numbers in this section are DERIVED from the code geometry unless marked.

### 3.1 Dispatch count and serialization

- v1 issues **4 dependent dispatches per DiT block** (pool → scores → select →
  attn) inside one encoder (`h3_gpu.m:5099-5145`), versus **1 MPSGraph
  encode** for dense SDPA (`h3_gpu.m:1522-1575`).
- At 50 blocks x 6 steps that is **1200 native dispatches** per generation, each
  depending on the previous one.
- Measured delta at the A/B geometry: `(14.774 - 4.362) s / 1200 = 8.7 ms` per
  dispatch. At S~1000 the actual arithmetic per dispatch is microseconds, so
  most of that is launch/serialization and the tiny grids, not math.

Threadgroup shapes: pool `(nqb, heads, 3)` x 128 threads; scores
`(heads, ceil(nqb/128))` x 128; select `(heads)` x up to 1024 (barriers and a
serial prefix sum over `nqb` by thread 0); attn `(nqb, heads)` x 128
(`h3_gpu.m:5105-5145`). At the A/B geometry `nqb ~ 9`, so the select dispatch is
**56 threadgroups** and the attention dispatch `9*56 = 504` threadgroups - far
below what saturates an M5 Max.

### 3.2 The attention kernel is scalar, not MMA

`h3_sol_attn_bf16` gives one **thread per query row** and computes every QK dot
product with a serial 128-iteration FMA loop over `d`
(`h3_shaders.metal:4816-4826`), then a serial PV loop (`:4842-4856`). A
`simdgroup_matrix`/`matmul2d` tile computes an 8x8x8 MMA per instruction. The
engine itself uses Metal 4 `matmul2d` for its linear kernels
(`h3_shaders.metal:940-1000`), so the platform has the fast path; v1 simply does
not use it. DERIVED gap: roughly one to two orders of magnitude fewer
instructions for the same MACs.

### 3.3 Register pressure and local memory

Each attention thread declares `float acc[128]` and `float keyscores[64]`
(`:4785-4787`), i.e. **192 floats** plus scalars. `keyscores` is indexed by a
runtime bound `kn` (`:4840-4852`), so the compiler cannot fully register-allocate
it (INFERENCE: it will live in local memory / spill). With 128-thread
threadgroups and ~192+ registers per thread, occupancy is limited to a couple
of threadgroups per core - no latency hiding for the global K/V loads.

### 3.4 Memory traffic and reuse

- Every one of the 128 threads in a threadgroup loads the same K/V rows; there
  is no threadgroup-memory staging, so the kernel relies entirely on L1/L2
  broadcast.
- Pooled buffers at the production geometry (S=37,710, nqb=296 at block 128):
  pooled `3*56*296*128*2 B = 12.7 MB`; scores `56*296*296*4 B = 19.6 MB`;
  `sel_indices` up to `4*56*296*296 B = 19.6 MB`; thresholds/offsets 132 KB.
  The score matrix is rebuilt **per layer per step** even though Q/K do not
  change between layers - 50x redundant work.
- The score kernel is `O(nqb^2*d)` with **one thread per row**: per row it
  re-reads the whole pooled K plane (`nqb*128*2 B = 72 KB`) twice (mean/variance
  pass + write pass), so total reads are `heads*nqb*72 KB*2 = 2.4 GB` per
  block-eval, at ~400 GB/s ~6 ms, and the serial 72k-FMA latency per row is the
  real cost.

### 3.5 Why sparsity did not help at the measured geometry

At `nqb ~ 9`, even keeping half the blocks saves only ~4 blocks of scalar work
per row, while the 4-dispatch pipeline and the scalar inner loop cost far more
than the MPSGraph fused SDPA. The A/B evidence itself concludes: "at 13-token
blocks (nqb~9) fixed overhead far exceeds the saving; sol only pays at
sequence length >= tens of thousands" (FACT, `2026-11-25_solAB.md`).

At the production geometry the arithmetic is different: attention is ~70% of
the per-eval FLOPs (R03-B DERIVED: 2.91e15 FLOPs/eval, 70.0% attention at
S=37,710). A sparse kernel keeping ~11% of KV blocks removes ~89% of the
quadratic work. But v1's kernel is ~5-30x less efficient per MAC than the MMA
path, so the net could still be a loss (ESTIMATE, unmeasured). This is the
quantitative reason v2 must use MMA tiles and a fixed budget.

---

## 4. v2 routing design

### 4.1 Principles

1. **Fixed budget, not a threshold.** Cost must be predictable.
2. **No host round trip of the score matrix.** At production it is 19.6 MB per
   step; 50 layers x 6 steps would be gigabytes over the bus.
3. **No gathers.** Selected key blocks are contiguous ranges; loop over them in
   ascending order.
4. **Prefix is always exact** (text + conditioning video + audio), as in both
   Sol-Attn and RoLA.
5. **One routing pass per step, reused by all 50 layers** (v1 rebuilds per
   layer).
6. **MMA tiles** for the attention core.
7. **Dense fallback is a policy decision, not a kernel fallback.**

### 4.2 Selection pipeline (GPU-side, 2 dispatches per step)

Step-level, once per Euler step (not per layer):

1. `spark_pool_scores` - threadgroup per (head, query block), 128 threads.
   Each thread owns one head-dim element; the block dot products are reduced
   across the threadgroup (or each of 4 simdgroups owns 32 query blocks and
   uses `simd_shuffle` reductions). Writes `scores[heads][nqb][video_blocks]`
   f32 (19.6 MB at production).
2. `spark_block_select` - threadgroup per (head, query block), up to 1024
   threads. No sorting: compute the budget `k`, then do a two-pass counting
   selection (pass 1: count entries above a pivot; pivot from a warp-level
   histogram over 32 bins; pass 2: write the mask). Simpler and robust: write a
   **bitmask** of the kept video blocks (`ceil(video_blocks/32)` words per row)
   plus a `count`. The mask is ~663 KB at production, reused by all layers.

Host-side selection is available only for offline debugging
(`H3_SPARK_SELECT=host`), never in the serving path.

### 4.3 Budget policy

```
prefix_blocks = ceil(prefix_rows / block)          # always kept
video_blocks  = ceil(video_rows  / block)
keep(i)       = max(1, ceil(topk_ratio(step) * video_blocks))
diagonal      = block containing the query block's own rows  # always kept
budget(i)     = prefix_blocks + keep(i) + 1
topk_ratio(step) = clamp(base_ratio * ramp(step), base_ratio, 0.5)
ramp          = 1 + (1 - step/(steps-1)) * (early_boost - 1)
```

Defaults: `base_ratio = 0.1`, `early_boost = 2.5` (higher budget at high sigma
where scores are noisy), `dense_layers = 2` (v1's `index >= 2` guard),
`min_rows = 512`, `dense_threshold = 0.5` (if `budget/nqb > 0.5` for the whole
step, use MPSGraph dense instead - the sparse kernel can only win below that).

The budget policy is a config struct so R04-B and the Mac benchmark can sweep
it: `{block, base_ratio, early_boost, dense_layers, min_rows,
dense_threshold, force_diagonal, select_provider}`.

### 4.4 Data structures

```c
typedef struct {
    uint32_t rows;           /* packed sequence length                */
    uint32_t heads;          /* 56                                    */
    uint32_t head_dim;       /* 128                                   */
    uint32_t block;          /* 128 (selection) / 64 (attn tile)       */
    uint32_t prefix_rows;    /* [0, prefix_rows) always exact         */
    uint32_t video_rows;     /* target video rows                     */
    uint32_t nqb;            /* ceil(rows / block)                    */
    uint32_t words;          /* ceil(video_blocks / 32)               */
    float    scale;          /* 1/sqrt(head_dim)                      */
    int      out_head_major; /* 1 = [heads, rows, 128], 0 = [rows, heads, 128] */
} spark_args;

/* Per step, reused by every layer. */
uint32_t *mask;    /* [heads][nqb][words]  bit j = video block j kept  */
uint16_t *count;   /* [heads][nqb]        popcount(mask row)           */
```

### 4.5 Interaction with token reduction

Token reduction pools video rows before QKV (`h3_dit.c:454-500`). In reduced
space the sequence is shorter and every row still exists as a row, so routing
runs unchanged on the reduced Q/K and the bitmask indexes reduced blocks. v1
disables sparse whenever `token_reduction_active` (`h3_dit.c:3716-3719`); v2
should not need that guard, but the A/B must still be a 2x2 (TR on/off x sparse
on/off) because both reduce attention work and the savings overlap. Note the
reduced row map is not block-uniform (`h3_dit.c:477-500` maps reduced rows to
pairs of source rows), so a reduced block covers a non-contiguous source range -
which is fine for the attention itself (it runs in reduced space) but means the
routing mask cannot be reused for anything expressed in source-row space.

### 4.6 Interaction with fused AdaLN

AdaLN (`h3_gpu_adaln_bf16`) runs on rows before QKV and does not change row
counts, so sparse attention is orthogonal to it. The only coupling is the
output layout: the fused int8 output projection has a head-major variant
(`h3_gpu_linear_int8_head_major_bf16`, `h3_dit.c:1937-1948`). The v2 kernel
therefore takes `out_head_major` and writes either `[rows, heads, 128]` or
`[heads, rows, 128]`, so both existing projection paths can consume it without a
transpose.

### 4.7 Dense-tile fallback

Per step: if `nqb < min_rows/block` or the average kept fraction exceeds
`dense_threshold`, call the existing MPSGraph SDPA. Per layer: the first
`dense_layers` blocks stay dense (v1's guard). Per query block: rows whose
budget covers more than half the blocks can branch to a full loop inside the
kernel (`if (budget*2 >= nqb) loop_all = true`), which keeps one dispatch and
bounds the worst case.

---

## 5. Kernel contract for R04-B (MSL)

### 5.1 Signatures

```metal
/* Routing: 2 dispatches per step, before the layer loop. */
kernel void spark_pool_scores_bf16(
    device const ushort *q      [[buffer(0)]],   /* [rows, heads, 128]  */
    device const ushort *k      [[buffer(1)]],
    device float        *scores [[buffer(2)]],   /* [heads, nqb, video_blocks] */
    constant spark_args &args   [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 tid   [[thread_position_in_threadgroup]]);

kernel void spark_block_select(
    device const float  *scores [[buffer(0)]],
    device uint         *mask   [[buffer(1)]],   /* [heads, nqb, words] */
    device ushort       *count  [[buffer(2)]],
    constant spark_args &args   [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tid   [[thread_position_in_threadgroup]]);

/* Attention: 1 dispatch per block, all query blocks and heads. */
kernel void spark_sdpa_bf16(
    device const ushort *q      [[buffer(0)]],
    device const ushort *k      [[buffer(1)]],
    device const ushort *v      [[buffer(2)]],
    device ushort       *out    [[buffer(3)]],
    constant spark_args &args   [[buffer(4)]],
    device const uint   *mask   [[buffer(5)]],
    device const ushort *count  [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tid   [[thread_position_in_threadgroup]]);
```

### 5.2 `spark_sdpa_bf16` contract

- **Grid:** `(ceil(rows/128), heads)`; **threadgroup:** 128 threads
  (4 simdgroups).
- **Ownership:** threadgroup `(i, h)` owns query rows `[i*128, (i+1)*128)` for
  head `h`; each 32-thread simdgroup owns 32 query rows.
- **Tiling:** Q tile 32x128 in MMA fragments (fp32 accumulators per row);
  K/V tiles 64x128 BF16 staged in threadgroup memory (32 KB for K+V at
  64 keys, double-buffered in 16 KB halves if needed). `simdgroup_matrix` or
  `matmul2d` MMA, fp32 accumulate.
- **Loop order:** (1) prefix keys `[0, prefix_rows)` dense, in 64-key tiles;
  (2) video blocks from the mask in ascending order, 128 keys each, skipping
  the prefix range; (3) the diagonal block is guaranteed set by the policy.
- **Online softmax:** running max `m`, running sum `l`, rescale of the
  accumulator per 64-key tile; final `out = acc / l`.
- **Masking:** tail query rows and the last partial key block are masked with
  `-inf` before the max; a fully masked tile must produce finite zeros (the
  regression v1's prototype already has in `tests/metal`).
- **Precision:** BF16 in/out, FP32 accumulate, matching MPSGraph SDPA's
  semantics within BF16 rounding.
- **Determinism:** fixed block order, no atomics, bit-identical across runs.
- **Output:** `out_head_major` selects the layout. Row-major is
  `[(row*heads + h)*128 + d]`; head-major is `[(h*rows + row)*128 + d]`.
- **Counting:** increment `direct_dispatches` once per dispatch
  (`h3_gpu_stats`, `h3_gpu.h:17-33`), like v1 does at `h3_gpu.m:5148-5150`.

### 5.3 Acceptance tests (R04-B must provide, CPU-runnable where possible)

| Test | Contract |
| --- | --- |
| `mask_all_ones == dense` | sparse with every block kept equals dense SDPA bit-for-bit (same tile order if possible, otherwise within 1 BF16 ulp) |
| `mask_prefix_only` | equals attention over the prefix only |
| `mask_order_invariance` | setting the mask bits in a different order does not change output (ascending iteration) |
| `tail_masking` | partial query block and partial key block |
| `diagonal_forced` | the query block's own keys are always present |
| `finite_empty` | fully masked row returns finite zeros, no NaN |
| `head_major_roundtrip` | head-major output equals the transpose of row-major output |
| `budget_count` | `popcount(mask) == count` and `count <= budget` for every row |
| `no_host_roundtrip` | the score matrix never leaves the GPU in the serving path |
| `dispatch_count` | exactly 2 routing + 1 per block in the profile counters |

---

## 6. Routing-quality oracle (PROXY, not video quality)

`tests/test_spark_routing.c` (new, portable C11, runs on the phone) builds
synthetic Q/K with a block-topic structure, computes exact attention mass per
key block, and compares three selection rules at a fixed video-block budget:

- **oracle**: the B blocks with the largest true attention mass (upper bound);
- **rola**: prefix + B blocks with the largest mean-pooled Q.K score;
- **solv1**: prefix + every block above `mean + 1.3*std` of pooled scores.

Synthetic model (an assumption, stated in the source): each block has a topic
vector; a row's content is its topic plus noise; Q/K mix content with
independent noise; the signal fraction is `alpha = 0.10 + 0.85*(1-sigma)`, so
routing is harder at high sigma. Geometry: 512 rows, 16 blocks of 32, 64 prefix
rows, 2 heads, head dim 16. Recall is the softmax mass on the kept blocks,
averaged over video query rows, heads and the steps of each sigma grid.

Results on this phone (gcc 13.3, aarch64; PROXY numbers):

| Grid | Recall at 1 block (7%) | 4 blocks (29%) | 8 blocks (57%) | 14 blocks (100%) | solv1 recall @ kept blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| AnyFlow2 4-step | 0.239 | 0.458 | 0.701 | 1.000 | 0.266 @ 1.29 |
| Pika Flex 6-step | 0.292 | 0.515 | 0.741 | 1.000 | 0.312 @ 1.21 |
| Spark 4-step | 0.229 | 0.447 | 0.693 | 1.000 | 0.253 @ 1.28 |

Observations (PROXY):

1. Mean-pooled top-k is within 0.002 of the mass oracle at every budget on
   this synthetic distribution - the pooling rule is not the weak link; the
   kernel is.
2. Sol-Attn v1's threshold rule spends only ~1.2 blocks on average yet claims
   a quarter to a third of the mass: it is over-conservative and cannot be
   budgeted. A fixed top-k gives 0.45-0.52 recall at 4 blocks.
3. The three grids give measurably different recall at the same budget
   (0.447 / 0.458 / 0.515 at 4 blocks). A topk ratio tuned on one grid must be
   re-checked on another - the routing quality does depend on the sigma grid,
   through the Q/K statistics at each step.
4. Even at 29% budget only ~half the mass is recovered, because mass is
   spread across blocks in this synthetic model. Real H3 attention may be
   sharper or flatter; this oracle cannot say. Only a Mac run with a
   mass-recall dump can.

The oracle asserts only invariants (oracle is an upper bound, monotonicity in
budget, recall 1 at full budget, RoLA beats random) - not quality thresholds.
213 checks, 0 failures.

---

## 7. GitHub archaeology (probed from GitHub, not the local workspace)

### 7.1 Repositories of liuxb99

`GET https://api.github.com/users/liuxb99/repos?per_page=100&sort=updated`
returned **13 public repositories**: `magnitude`, `dsh-Go`, `PolyStrata`,
`tela`, `Strata`, `acadifc`, `h3.c`, `SceneX-Encyclopedia`,
`opencode-telegram-bot`, `openworker`, `AI-Kill-Cancer`, `HubOne`,
`freeCivilcad`. **No repository is named FastH3 / Fast-H3** (FACT of that
probe; the local workspace was not used to decide this).

### 7.2 AI-Movies-go

- URL: https://github.com/liuxb99/AI-Movies-go
- `git ls-remote`: **HEAD `c19088c2b16a1ea9019838d4268ab5e8de5b0d8a`**,
  default branch `master` (`git ls-remote --symref`), **90 head refs,
  49 pull-request pairs, 0 tags** (189 refs total).
- Anomaly (FACT, recorded honestly): `GET
  https://api.github.com/repos/liuxb99/AI-Movies-go` returns **HTTP 404**
  while anonymous `git ls-remote` succeeds. The API listing for the user does
  not show the repository either. Cause unknown; the git refs are the
  authoritative record.

FastH3-related refs in that repository:

| Ref | Commit | URL |
| --- | --- | --- |
| `feat/fasth3-mac-default-20261113` | `2e2e0f8f7c666d703530e38eb8536c4b497faaaf` | https://github.com/liuxb99/AI-Movies-go/tree/feat/fasth3-mac-default-20261113 |
| `feat/h3metal-fasth3-worker-2026-11-12` | `3ed9984e7de6356581a6a4cfeede64e609422ac9` | https://github.com/liuxb99/AI-Movies-go/tree/feat/h3metal-fasth3-worker-2026-11-12 |
| `feat/o87-h3-smart-pipeline-20261121` | `ccf12958eeefbc2d74181490557b581966ffc913` | https://github.com/liuxb99/AI-Movies-go/tree/feat/o87-h3-smart-pipeline-20261121 |
| `docs/hyperflow-h3-flash-oda-20261112` | `a6657ea92608c7609814a17dcda793c901db849b` | https://github.com/liuxb99/AI-Movies-go/tree/docs/hyperflow-h3-flash-oda-20261112 |

### 7.3 What "Fast H3" is

On `feat/fasth3-mac-default-20261113` (`2e2e0f8`):

- `docs/FASTH3_MAC_PRODUCTION_POLICY.md` - "Mac Studio 統一 FastH3 產線政策
  (2026-11-13)": the default Mac engine for production video is
  `fasth3_metal`, running the **MiniMax-H3 FastH3 distilled weights** on Apple
  Metal through the local `h3` daemon in pipe-REPL mode.
- `shuzhetube/backend/fasth3_local.py` - engine id `fasth3_metal`, model id
  `MiniMax-H3.FastH3-4step-serving`, engine flags
  `--fasth3 --use-int8-row-fc2`, grid `17k+5` frames, 832x480, 4 steps
  (8 steps ~1.35x slower), ~3.3-3.7 s/frame measured per the policy doc
  (Mac Studio M5 Max).
- `shuzhetube/tests/test_fasth3_default.py` - the default-engine regression.

"Fast H3" is therefore a **product/engine name for a 4-step distilled H3
weight set served by h3.c**, not a separate repository.

### 7.4 h3.c public refs

`git ls-remote --heads https://github.com/liuxb99/h3.c` returns **18 heads**
(main, feat/mac-pika-flex, the R03/r23 branches, ...). No branch name contains
`fasth3` / `fast`, and `git grep -iE 'fasth3|fast h3|fast-h3'` finds nothing in
the checked-out tree at `8974cc0` (the default branch). This proves absence on
`main`, **not** on all 18 tips: only the default branch is checked out in this
clone, so the other tips were not searched for the flag. What is established
(FACT): the `--fasth3` CLI flag invoked by AI-Movies-go is not on h3.c main at
this probe, and no public branch is named after it. It is presumably a
local/private build or a flag from another fork; that is an open question for
the captain, not something to assume.

---

## 8. Risks and open questions

1. **v1's all-exact noise is unexplained.** Do not time v2 before a CPU
   reference proves correctness (block-level dense equivalence).
2. **The pooled top-k proxy may flatter the rule.** The synthetic distribution
   is block-topic; real attention mass may be flatter (lower recall at a given
   budget) or sharper. The oracle cannot decide; a Mac mass-recall dump can.
3. **MMA availability on M3.** `matmul2d` is Metal 4 / M5-gated in this engine
   (`h3_shaders.metal:1-9`, `h3_gpu.m:363-369`). On M3 the v2 kernel needs a
   `simdgroup_matrix` fallback (BF16 support per GPU family must be checked on
   the Mac).
4. **Threadgroup memory.** 32 KB is the default Apple limit; a 64-key K+V
   stage at head_dim 128 already uses 32 KB, leaving nothing for Q staging.
   The contract uses MMA fragments for Q and 32-key double buffering if the
   Mac reports a tight budget.
5. **Budget vs quality is unmeasured on real video.** topk 0.1 is inherited
   from Spark's trained model; H3's native weights never saw RoLA routing. The
   first Mac run must sweep the budget, not assume 10%.
6. **The `--fasth3` flag discrepancy** (§7.4) means the FastH3 4-step product
   path may not be reproducible from the public h3.c.
7. **No Mac this session**: everything about Metal timing stays BLOCKED.

---

## 9. Mac verification plan (BLOCKED here; no performance claim)

```sh
# 1. Portable suites (must pass on the Mac too)
make spark-oracle
make spark-routing

# 2. Compile the R04-B kernel and check pipeline creation
xcrun -sdk macosx metal -std=metal3.1 -Wall -c shaders/spark/*.metal -o build/spark.air

# 3. Correctness before timing: sparse with all-ones mask must equal MPSGraph SDPA
#    (bit-level or 1-ulp) for one block, then one layer, at S=1866.
H3_SPARK_ATTN=on H3_SPARK_ATTN_DEBUG=1 ./h3 ... --steps 1 --layers 1

# 4. Mass-recall dump (routing quality on real Q/K): H3_SPARK_ATTN_DUMP_REcall=1
#    writes per-step kept mass fraction; compare against the PROXY curves in §6.

# 5. Timing only after 3 and 4: one factor at a time, difference-in-differences
#    (R03_ALGO_INTEGRATION.md §5), never a product of speedup ratios.
```

Return `report.json`, logs and MP4 sha256 through the R03 handover template
(`docs/spark/R03_MAC_HANDOVER.md` §6). Never stop or restart the Strata service
on port 8080.

---

## 10. References

- h3.c `origin/rd/dot-h3c-metal` @ `cb2e795`: `h3_dit.c`, `h3_gpu.m`,
  `h3_shaders.metal`, `docs/evidence/2026-11-25_solAB.md`,
  `docs/evidence/h3_lead_r52_20261207/R52_RECORD.md`,
  `docs/design/2026-11-25_h3c_SolH3目標架構.md`.
- SparkDiffusion @ `307f0321`: `sparkstreamer/serving/rola.py`,
  `rola_sparse_exact.py`, `cache.py`, `attention.py`.
- tela-mobile @ `a9013ce`: `native/src/models/common/sampler.{h,cu}`,
  `native/src/models/common/horizon_basis.{h,cu}`, `native/src/plan/plan.h`.
- GitHub probes (2026-12-10): https://github.com/liuxb99/AI-Movies-go,
  https://github.com/liuxb99/h3.c,
  https://api.github.com/users/liuxb99/repos.
