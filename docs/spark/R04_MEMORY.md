# R04-D: SDPA workspace and VAE decode bounds; refreshed 128/256 GiB tables

**Owner:** memory (worktree `wt/d`, branch `spark/r04/d`, based on
`spark/r03/integration`)
**Target:** 1344x768 canvas, 124 frames, full audio MP4, 128 GiB and 256 GiB Macs
**Read first:** `docs/spark/R03_MEMORY.md`, `docs/spark/R03_ROUND_REPORT.md`

Status vocabulary (same as R03):

| Label | Meaning |
| --- | --- |
| **MEASURED** | Published by h3.c's README from a real Mac run |
| **CALIBRATED** | This model reproduces a MEASURED number within 1% |
| **ESTIMATE** | Source-derived arithmetic, not verified on a Mac |
| **BLOCKED** | Needs a Mac; the Mac worker is unreachable this session |

No CUDA/VRAM number is used. Everything in this document about workspace and
VAE time is an **ESTIMATE**; no Mac number was invented.

---

## 0. Summary

1. **SDPA workspace** (`h3_gpu.m:1449-1517`) is bounded between **0.50 GiB**
   (head-major, fused kernel, output only) and **149.12 GiB** (fully
   materialised BF16 scores). The plausible band is **0.5-17.2 GiB**; the dense
   bound would not fit 128 GiB and only fits 256 GiB in raw RAM, outside Metal's
   recommended working set. A Mac must log the allocation delta around the SDPA
   encode to decide which band it is in. Exact instrumentation is specified in
   §1.4.
2. **Video VAE decode** at 1344x768x124 is **1.667 PFLOP** of forward arithmetic
   (7 chunks x 15 tiles x 36 blocks at sequence 2,805). The ~80 s estimate
   implies **21 TFLOP/s** effective F32 throughput. The defensible bound is
   **37-333 s** for 45 down to 5 TFLOP/s; 80 s is the midpoint assumption, not a
   measurement.
3. The **128/256 GiB tables** are refreshed with the R04 levers (SDPA workspace
   modes, RoLA block budgets, W4A8, chunking, SSD streaming). The R03
   calibration against h3.c's README numbers is unchanged and still passes.
4. Every table row has a **"what would change the answer"** note.

---

## 1. Open question 1: MPSGraph SDPA workspace at 37,810 rows

### 1.1 What the code actually builds

`h3_gpu_sdpa_graph` (`h3_gpu.m:1449-1517`) creates one `MPSGraph` per cache key
`(dtype, batch, sequence, heads, head_dim, scale, causal, headMajor,
outputHeadMajor)`:

- three placeholders shaped `[1, seq, heads, 128]` (row-major) or
  `[1, heads, seq, 128]` (head-major) — placeholders allocate nothing
  (`h3_gpu.m:1470-1475`);
- if the input is row-major, three `transposeTensor` ops to `[1, heads, seq,
  128]` (`h3_gpu.m:1476-1481`);
- the native `scaledDotProductAttentionWithQueryTensor:keyTensor:valueTensor:
  scale:` op (`h3_gpu.m:1483-1512`);
- an optional transpose of the result back to row-major
  (`h3_gpu.m:1513-1515`).

Feeds and results are `MPSGraphTensorData` objects wrapping the **existing**
Metal buffers (`h3_gpu_graph_data`, `h3_gpu.m:137-155`); they are not copies.
The graph object is cached forever in `gpu.sdpaCache` (`h3_gpu.m:1517`), but a
graph holds tensors, not runtime data.

The one code-visible lever is `headMajor`:

| Condition | headMajor | Source |
| --- | --- | --- |
| int8 QKV path on M5 TensorOps | **YES** | `h3_gpu.m:4022` (set), 1530-1532 (used) |
| BF16 grouped QKV + RoPE | NO | `h3_gpu.m:3796` |
| other QKV variants | reset to NO | `h3_gpu.m:3881,3907` |

So on an M5 with the int8 fast path the graph has no transposes; on M3 or with
BF16 QKV it has three input transposes plus an output transpose.

### 1.2 Bounded model

Let `Q = seq * heads * 128 * 2` be one BF16 Q/K/V buffer (0.505 GiB at
37,810 rows) and `H*S*S*2` the dense score matrix. The bounds are:

| Level | Assumption | Workspace | Calculator mode |
| --- | --- | --- | --- |
| L0 | fused attention kernel, head-major inputs | `Q` (output) = **0.50 GiB** | `fused_headmajor` |
| L1 | fused kernel, row-major inputs | `4Q` (3 transposes + output) = **2.02 GiB** | `fused_rowmajor` |
| L2a | unfused softmax, query block 128, FP32 probs | `2*H*128*S*4 + 2Q` = **3.03 GiB** | `tiled128` |
| L2b | query block 512 | **9.09 GiB** | `tiled512` |
| L2c | query block 1024 | **17.16 GiB** | `tiled1024` |
| L3 | all heads materialised, BF16 | `H*S*S*2` = **149.12 GiB** | `dense` |
| L3' | all heads materialised, FP32 | **298.2 GiB** | (not in tables) |

These are not six equally likely outcomes. L0/L1 are what a fused MPS attention
kernel needs; L2 is what a tiled matmul+softmax lowering needs; L3 is what a
naive lowering needs. The op exists on this macOS (`h3_gpu.m:1483-1485` checks
`respondsToSelector`), but its existence does not prove its lowering is fused.
MPSGraph is free to tile internally, and nothing in h3.c can see that choice.

### 1.3 Which code path would land where

- **M5 + int8 QKV (`headMajor=YES`)** is the only path that can reach L0. If
  the lowering is fused, its workspace is one output buffer plus a small tile.
- **BF16 QKV (M3, or `--use-slower-bf16-qkv`)** pays L1's transposes at
  minimum. The transposes are real MPSGraph tensors unless the graph compiler
  folds them into the SDPA kernel.
- **Any path with an unfused softmax** lands at L2; the exact value depends on
  MPSGraph's internal query block, which is not configurable from h3.c.
- **L3 cannot happen in a successful 128 GiB run**; if the graph tried it, the
  process would fail rather than run slowly. At 256 GiB it would technically
  fit in raw RAM (196.07 GiB peak) but exceeds the ~75% recommended working
  set and leaves little room for the Strata service (~27 GiB) that shares the
  Mac. Treat L3 as a failure mode, not an option.

### 1.4 Exact instrumentation to discriminate

`H3_DEBUG_GPU_MEMORY` currently logs only `device.currentAllocatedSize` at GPU
startup and teardown (`h3_gpu.m:347-352,508-522`). That cannot see a per-op
workspace. Add, under the same environment variable (level 2), the following to
`h3_gpu_sdpa` (`h3_gpu.m:1545-1572`):

```objc
NSUInteger alloc_before = gpu.device.currentAllocatedSize;
/* ... feeds/results construction ... */
[cache.graph encodeToCommandBuffer:command feeds:feeds
               targetOperations:nil resultsDictionary:results
                executionDescriptor:nil];
NSUInteger alloc_after_encode = gpu.device.currentAllocatedSize;
/* after h3_gpu_submit() has waited */
NSUInteger alloc_after_wait = gpu.device.currentAllocatedSize;
fprintf(stderr,
    "h3 sdpa seq=%u heads=%u d=%u headMajor=%d causal=%d "
    "alloc_before=%llu alloc_after_encode=%llu delta_encode=%lld "
    "alloc_after_wait=%llu delta_wait=%lld\n", ...);
```

Also log:

1. `task_vm_info_data_t.phys_footprint` via `task_info(mach_task_self(),
   TASK_VM_INFO, ...)` at the same three points (gives the process footprint,
   not just Metal's allocator).
2. `device.recommendedMaxWorkingSetSize` and `device.currentAllocatedSize`
   once per phase.
3. The `sdpaCache` key and its shape, so the log identifies which call site
   (DiT, text encoder, VAE) allocated what.
4. `gpu.command.GPUStartTime/GPUEndTime` for the SDPA command buffer, to pair
   bytes with time.
5. An A/B toggle that forces row-major (`H3_SDPA_FORCE_ROW_MAJOR=1`) versus
   head-major, to measure the transpose cost directly.

What the numbers would mean:

- `delta_encode` ≈ 0.5 GiB → L0.
- ≈ 2.0 GiB → L1 (transposes).
- 3-17 GiB → L2; the value infers the query block size.
- ≫ 17 GiB → L3; stop, it cannot run on 128 GiB.

A Mac operator should run the memory profile in `docs/spark/R03_MAC_HANDOVER.md`
§10 with `H3_DEBUG_GPU_MEMORY=2 H3_PROFILE=1`. The instrumentation patch is
specified here but not applied: `h3_gpu.m` is macOS Objective-C and cannot be
compiled or tested in this Linux/Android environment. **BLOCKED** in this
session.

---

## 2. Open question 10: video VAE decode share at 124 frames

### 2.1 Work decomposition

From `h3_video_vae.c`:

- Tile plan at 1344x768: `configured_tile_pixels` chooses **320 px**
  (`h3_video_vae.c:666-690`), giving **5 x 3 = 15 tiles**.
- Per tile the sequence is `patches + 5` where
  `patches = 7 * (320/16)^2 = 2800`, so **seq = 2,805**
  (`h3_video_vae.c:397-420,906-930`).
- `h3_video_vae_decoder_decode` runs `chunks = (37 - 2) / 5 = 7` chunks
  (`h3_video_vae.c:977-1038`), and each chunk decodes **all 15 tiles**
  (`h3_video_vae.c:831-890`). Total **105 tile decodes**.
- Each tile decode is 36 blocks (`h3_video_vae.c:19`), each with
  QKV (`2048x6144`), attention out (`2048x2048`), FF1 (`2048x16384`), FF2
  (`8192x2048`) and full attention over 2,805 rows with 32 heads x 64 dim
  (`h3_video_vae.c:425-475`).

Per tile decode:

| Term | FLOPs |
| --- | --- |
| Linear (QKV+out+FF1+FF2), 36 blocks | 13.55 TFLOP |
| Attention QK+PV, 36 blocks | 2.32 TFLOP |
| **Total** | **15.87 TFLOP** |

x 105 tile decodes = **1.667 PFLOP** forward FLOPs.

### 2.2 Bounding the time

`vae_decode_seconds = FLOPs / effective_TFLOPs`. The only unknown is the
effective F32 throughput of these kernels:

| Effective TFLOP/s | Time | Basis |
| --- | --- | --- |
| 45 | 37 s | the 45 TFLOP/s scenario used by the R03 Metal study |
| 30 | 56 s | 67% of that peak |
| 21 | **79 s** | what the ~80 s ESTIMATE implies |
| 19.3 | 86 s | h3's measured DiT anchor (BF16/MPS) |
| 10 | 167 s | heavy dispatch overhead |
| 5 | 333 s | worst plausible F32 utilisation |

So the honest bound is **37-333 s**, with 80 s at 21 TFLOP/s (47% of the
assumed peak). Nothing in this environment can narrow it: the VAE is F32, runs
hundreds of small dispatches per block, and synchronises once per tile.

### 2.3 Bytes moved (not the bottleneck)

- Weight traffic: 9.025 GiB x 105 = **948 GiB** from unified memory, since the
  weights do not fit in cache. At an assumed 400 GB/s that is ~2.5 s; at
  200 GB/s ~5 s.
- Activation traffic is of the same order (roughly 1 TB), a few seconds.
- Host-side stitching and unpacking add a bounded copy cost: 15 tiles x 22
  frames x 320x320x3 F32 per chunk, then the 124-frame F32 and uint8 outputs
  (2.14 GiB together, already in the VAE memory row).

Compute, not bandwidth, dominates. That is why the effective TFLOP/s is the
only thing that matters.

### 2.4 Why this is not a measurement

The R03 algorithm study produced "~80 s" by dividing an assumed VAE cost, not
by timing one. The bound above shows that this is a reasonable midpoint but
that 37 s and 333 s are equally consistent with the source. A Mac timing of
`phase:video_vae` (already printed by `--profile`, `h3_gpu.m:184-200`) would
replace the whole column. **BLOCKED** here.

---

## 3. Refreshed tables (R04 levers)

Generated by:

```sh
python3 tools/r03_memory_calculator.py --suite r04 --ram 128
python3 tools/r03_memory_calculator.py --suite r04 --ram 256
```

Full CSVs: `docs/spark/R04_MEMORY_TABLES_128GB.csv`,
`docs/spark/R04_MEMORY_TABLES_256GB.csv` (the R03 CSVs are kept unchanged as
round evidence). Columns: weights, KV, activations, AdaLN schedule, VAE, text
encoder, attention workspace, peak, headroom after OS reserve, headroom against
the ~75% recommended working set, status.

### 3.1 128 GiB

| scenario | weights | KV | act | sched | attn ws | peak GiB | headroom GiB | vs rec. | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ws_fused_headmajor | 35.89 | 3.03 | 5.70 | 0.35 | 0.50 | **46.71** | 73.29 | 49.29 | ESTIMATE |
| ws_fused_rowmajor | 35.89 | 3.03 | 5.70 | 0.35 | 2.02 | **48.23** | 71.77 | 47.77 | ESTIMATE |
| ws_tiled512 | 35.89 | 3.03 | 5.70 | 0.35 | 9.09 | **55.33** | 64.67 | 40.67 | ESTIMATE |
| ws_tiled1024 | 35.89 | 3.03 | 5.70 | 0.35 | 17.16 | **63.45** | 56.55 | 32.55 | ESTIMATE |
| ws_dense_scores | 35.89 | 3.03 | 5.70 | 0.35 | 149.12 | **196.07** | -76.07 | -100.07 | BOUND_ONLY |
| ssd_streaming | 1.49 | 3.03 | 5.70 | 0.35 | 2.02 | **13.65** | 106.35 | 82.35 | ESTIMATE |
| w4a8 | 10.09 | 3.03 | 5.19 | 0.35 | 2.02 | **21.79** | 98.21 | 74.21 | ESTIMATE |
| w4a8_ssd | 1.49 | 3.03 | 5.19 | 0.35 | 2.02 | **13.14** | 106.86 | 82.86 | ESTIMATE |
| sparse_rola10 | 35.89 | 3.03 | 5.70 | 0.35 | 0.23 | **46.44** | 73.56 | 49.56 | ESTIMATE |
| sparse_rola20 | 35.89 | 3.03 | 5.70 | 0.35 | 0.43 | **46.64** | 73.36 | 49.36 | ESTIMATE |
| chunking_kv_window | 35.89 | 1.09 | 2.29 | 0.35 | 2.02 | **42.85** | 77.15 | 53.15 | ESTIMATE |
| chunking_kv_window_rola10 | 35.89 | 1.09 | 2.29 | 0.35 | 0.23 | **41.06** | 78.94 | 54.94 | ESTIMATE |
| best_combined_w4a8 | 10.09 | 1.09 | 2.22 | 0.35 | 0.23 | **15.06** | 104.94 | 80.94 | ESTIMATE |
| best_combined_w4a8_ssd | 1.49 | 1.09 | 2.22 | 0.35 | 0.23 | **6.43** | 113.57 | 89.57 | ESTIMATE |

Peak fitting row: `ws_tiled1024` at 63.45 GiB. `ws_dense_scores` does not fit
(-76.07 GiB).

### 3.2 256 GiB

Components are identical; only headroom changes. The dense bound becomes
196.07 GiB peak with **49.93 GiB raw headroom** but **-4.07 GiB against the
recommended working set**, so it is still not a viable mode (and the Mac also
hosts Strata). The worst *plausible* row, `ws_tiled1024`, has 182.55 GiB
headroom. Full table in the CSV.

| scenario | peak GiB | headroom GiB | vs rec. |
| --- | --- | --- | --- |
| ws_fused_rowmajor | 48.23 | 197.77 | 143.77 |
| ws_tiled1024 | 63.45 | 182.55 | 128.55 |
| ws_dense_scores | 196.07 | 49.93 | -4.07 |
| ssd_streaming | 13.65 | 232.35 | 178.35 |
| w4a8 | 21.79 | 224.21 | 170.21 |
| chunking_kv_window | 42.85 | 203.15 | 149.15 |
| best_combined_w4a8_ssd | 6.43 | 239.57 | 185.57 |

### 3.3 What would change each answer

The same notes apply to both RAM sizes (only headroom changes):

| Row | What would change the answer |
| --- | --- |
| `ws_fused_headmajor` | If MPSGraph lowers SDPA to a fused kernel this is the floor; a Mac encode-delta log decides it. |
| `ws_fused_rowmajor` | Three Q/K/V transposes are added for row-major BF16 inputs; a head-major QKV write removes them. |
| `ws_tiled512` | Assumes unfused softmax with 512-row query blocks; larger blocks or FP32 probabilities raise it. |
| `ws_tiled1024` | Plausible upper bound before the dense case; MPSGraph's internal block size is not configurable from h3.c. |
| `ws_dense_scores` | Only if MPSGraph materialises all heads; impossible on 128 GiB and over the recommended set on 256 GiB. |
| `ssd_streaming` | Memory is stable; the cost is speed (h3.c README reports 84% slower at 512 square). |
| `w4a8` | Needs a packed-W4A8 Metal kernel; if dequant stages a full BF16 block, add ~0.72 GiB. |
| `w4a8_ssd` | Two residency changes at once; only a Mac A/B can validate. |
| `sparse_rola10` | The low-rank branch needs Spark-trained weights the H3 checkpoint lacks; only routing is portable. |
| `sparse_rola20` | Same asset dependency; a larger block budget raises workspace and compute. |
| `chunking_kv_window` | Chunk-causal is a semantics change; if bidirectional output must be preserved, N/A. |
| `chunking_kv_window_rola10` | RoLA and KV window shrink overlapping pools, so the saving is less than the sum. |
| `best_combined_w4a8` | Every factor is unbuilt or unmeasured; a design target, not a result. |
| `best_combined_w4a8_ssd` | Lowest memory, highest I/O and speed risk; needs a Mac A/B against full residency. |
| `phase:video_vae_flops` | Effective F32 throughput: 80 s implies 21 TFLOP/s; the bound is 37-333 s. |

---

## 4. What the R04 levers actually buy

| Lever | Effect in the model | Honest caveat |
| --- | --- | --- |
| RoLA block budget 0.1 | 11.5% of blocks kept; workspace 0.23 GiB vs 2.02 dense (at L1) | Needs Spark-trained low-rank weights; routing-only is portable. |
| RoLA block budget 0.2 | 21.3% kept; workspace 0.43 GiB | Same dependency; more compute saved, more quality risk. |
| W4A8 | Weights 10.09 GiB (from 35.89) with BF16 activations | No kernel in h3.c; R03-B shader is a prototype. |
| Chunking + KV window | -5.38 GiB vs baseline (48.23 -> 42.85) | Semantics change; overlap with RoLA. |
| SSD streaming | -34.58 GiB vs baseline | 84% slower at 512 square per h3.c README. |
| Best combined W4A8 + SSD | 6.43 GiB peak | Four unmeasured factors; not a result. |

RoLA's block map at this geometry is `56 x 591 x 592` bool bytes = **19.6 MB**
(one byte per entry in the Python reference, `rola.py:191-201`), negligible
against the workspace it saves.

---

## 5. Calibration unchanged

The R03 calibration against h3.c's published numbers is retained and re-tested
in R04:

| Check | Model | h3.c | Error |
| --- | --- | --- | --- |
| DiT BF16 tensor peak, 512-class | 36.544 GiB | 36.4 GiB (README.md:716) | +0.39% |
| DiT int8 MLP-only tensor peak | 25.783 GiB | 25.9 GiB (README.md:716) | -0.45% |
| End-to-end 512-class process peak | 40.31 GB | 40.1 GB (README.md:688) | +0.53% |
| Video VAE weight set | 9.025 GiB | "about 9 GiB" (h3_video_vae.c:532) | +0.28% |

The new rows are built on the same calibrated weight/activation model. The
workspace and VAE-time additions are not calibrated by anything.

---

## 6. Corrections to R03

1. R03 said the dense score matrix "fits on neither machine". More precisely:
   it does not fit 128 GiB, and on 256 GiB it fits raw RAM but exceeds Metal's
   recommended working set (and the Mac also runs Strata). It remains a failure
   mode for a real run.
2. R03's `risk_workspace_x4` row (4.04 GiB) was a placeholder. It is now
   replaced by explicit workspace modes with a stated derivation (L0-L3).

---

## 7. Verification and Mac queue

Verified on this host (Linux/Android, no Metal):

```sh
python3 -m unittest tests.test_r03_memory -v   # 26 tests, OK
python3 -m unittest tests.test_r04_memory -v   # 23 tests, OK
python3 tools/r03_memory_calculator.py --calibrate
python3 tools/r03_memory_calculator.py --sensitivity
```

Not verified (all **BLOCKED**): the SDPA workspace level, the VAE decode time,
and every peak in §3. The exact Mac commands are in
`docs/spark/R03_MAC_HANDOVER.md` §10; the memory-specific ones are:

```sh
H3_DEBUG_GPU_MEMORY=2 H3_PROFILE=1 ./h3 --profile -d "$MODEL" \
  -p "$PROMPT" --width 1344 --height 768 --frames 124 --steps 20 \
  -o outputs/r04-memory-baseline.mp4
/usr/bin/time -l ./h3 ... 2>&1 | grep -E "maximum resident|peak memory"
```

After adding the §1.4 log lines, the SDPA line will name the workspace level
directly.

---

## 8. Reproduce

```sh
python3 tools/r03_memory_calculator.py --suite r04 --ram 128
python3 tools/r03_memory_calculator.py --suite r04 --ram 256
python3 tools/r03_memory_calculator.py --suite r04 --ram 128 \
  --csv docs/spark/R04_MEMORY_TABLES_128GB.csv
python3 tools/r03_memory_calculator.py --suite r04 --ram 256 \
  --csv docs/spark/R04_MEMORY_TABLES_256GB.csv
python3 tools/r03_memory_calculator.py --sensitivity
python3 -m unittest tests.test_r03_memory tests.test_r04_memory -v
```
