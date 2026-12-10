# R04-B: v2 MSL SDPA kernel, host harness and SDPA workspace instrumentation

**Task:** t8 (R04-B Metal) · **Author:** metal · **Date:** 2026-12-10
**Worktree:** `/root/workspace/mac-metal/wt/b` · **Branch:** `spark/r04/b`
**Base:** `spark/r03/integration` at `58c406b` (h3.c content from `8974cc0`)

Tags: `MEASURED` (from h3.c's own README/source), `DERIVED` (arithmetic from
shapes or line counts), `ESTIMATE` (unmeasured projection), `NOT_TESTED`,
`BLOCKED` (needs a Mac).

---

## 0. Status

| Item | State |
| --- | --- |
| v2 MSL SDPA kernel (dense fallback + routed block-sparse) | authored, **NOT compiled** |
| CPU mirror reference + Android tests | **DONE**, 19 checks, 0 failures |
| Static shader lint | **DONE**, passes (v2 threadgroup 17,408 B) |
| ObjC++ dispatch harness behind `H3_SPARK_SDPA_V2` | authored, **NOT compiled** |
| MPSGraph SDPA workspace instrumentation | authored, **NOT compiled** (`h3_gpu.m` is Objective-C; this host has no ObjC toolchain) |
| GPU runs, timings, workspace measurement | **BLOCKED** (no Mac access this session) |

**R04-A reconciliation.** `spark/r04/a` had no commits beyond the shared base
when this task started, so v2 proceeds from the R03-B design
(`docs/spark/R03_METAL_BACKENDS.md`). The differences to reconcile in R04-E are
listed in §7.

---

## 1. Why the kernel changed shape

At 1344x768x124 the packed sequence is **S = 37,810 rows** (37,296 video + 414
audio + ~100 text, per `docs/spark/R03_ROUND_REPORT.md` §7), and attention is
**~70% of the arithmetic** (`DERIVED`, R03-B §2: 2.91e15 FLOPs per evaluation,
2.04e15 of them attention). The DiT attention is currently MPSGraph
`scaledDotProductAttention` (`h3_gpu.m:1590-1682`), which cannot express
paging, eviction or an arbitrary block mask.

v1 (`shaders/spark/h3_sdpa_paged_rola_bf16.metal`, R03-B) proved the algorithm
but had three integration problems that v2 fixes:

| v1 problem | v2 change |
| --- | --- |
| KV was an interleaved page pool `[page][token][2][head][dim]`; the engine holds separate `[rows, heads, dim]` K and V tensors | separate K and V row tensors; paging is a row-base indirection |
| tile == page == 64 with no threadgroup padding (guaranteed bank conflicts, 32,768 B exactly) | tile 32, page 64, padded stride 136 → **17,408 B** (`DERIVED`: 2 · 32 · 136 · 2) |
| scalar loads, one `simd_sum` per key, no dense fallback | `ushort4` loads, `float4` accumulation, dense fallback is a runtime mode of the same kernel |

Threadgroup budget is checked mechanically by the lint, which resolves
`H3_K_STRIDE` to `(H3_HEAD_DIM + 8)` and reports 17,408 B.

---

## 2. The v2 kernel

`shaders/spark/h3_sdpa_v2.metal`, one kernel `h3_spark_sdpa_v2`:

* **Grid:** one threadgroup per `(q_block, head)`, 128 threads (4 simdgroups),
  32 query rows per threadgroup, 8 rows per simdgroup.
* **State:** per row, `float4 acc`, running max and sum. A lane owns 4 of the
  128 head dimensions (`lane * 4`), so a `simd_sum` produces the full QK dot.
* **KV walk:** 32-token tiles. Block index is `tile / 2`, so one 64-token page
  spans two tiles.
* **Dense fallback:** `use_page_table = 0` makes the row base `tile * 32`
  (identity); `use_block_map = 0` selects every block. Both are fields of the
  argument struct, so the dense and routed paths are the same compiled code and
  cannot drift.
* **Routed path:** `block_map[(head * q_blocks + q_block) * kv_blocks + block]`
  skips a block before any work is done; the branch is uniform across the
  threadgroup, so it is safe around `threadgroup_barrier`.
* **Paged/evicted path:** `page_table[block]` gives the physical block (64 rows)
  or `H3_PAGE_EVICTED`. An evicted page costs one memory read, not a tile of
  attention.
* **Tail:** keys past `kv_len` are skipped before the softmax update, so a fully
  masked key can never produce `exp(-inf - -inf)`.

The CPU mirror `paged_attention_ref_v2` (`tests/metal/paged_attention_ref.c`)
reproduces the tile/page split, the row mapping and the online-softmax
recurrence line by line.

---

## 3. Host dispatch harness (`H3_SPARK_SDPA_V2`)

New files: `h3_spark_sdpa.h`, `h3_spark_sdpa.mm` (Objective-C++, Mac only).
Hook in `h3_gpu.m` inside `h3_gpu_sdpa`, immediately before the MPSGraph SDPA
graph is created:

* the kernel is tried only when `H3_SPARK_SDPA_V2` is set to a non-zero value,
  `!causal`, `batch == 1` and `head_dim == 128`;
* if it encodes, the function returns and `direct_dispatches` is incremented;
* if it cannot run (disabled, unprepared, unsupported shape, pipeline failure)
  it returns 0 and the existing MPSGraph path runs **unchanged**;
* `H3_SPARK_SDPA_V2_DIAGNOSTIC=1` prints why the fallback happened.

The shader is compiled at first use with `newLibraryWithSource:` (the same
mechanism as the engine at `h3_gpu.m:428`, `MTLMathModeSafe`) from
`shaders/spark/h3_sdpa_v2.metal`, overridable with `H3_SPARK_SDPA_V2_SHADER`.
Pipelines are cached per device (`registryID`). The harness checks
`maxTotalThreadsPerThreadgroup >= 128` and `threadExecutionWidth == 32` before
accepting a pipeline.

`Makefile`: `h3_spark_sdpa.mm` is added to `LIB_OBJ` via `LIB_MM` with an
explicit rule

```make
%.o: %.mm
	$(CC) $(OBJCFLAGS) -I. -x objective-c++ -c $< -o $@
```

so the main build is otherwise unchanged.

**Not claimed:** the `.mm` has never been through a compiler. It follows the
repo's ARC and `-Wconversion -Wpedantic -Wshadow` flags, but Mac-side build
errors are possible and expected to be fixed in the first Mac session.

---

## 4. MPSGraph SDPA workspace instrumentation (open question 1)

`h3_gpu.m`, behind `H3_DEBUG_GPU_MEMORY`:

* level 1 (`H3_DEBUG_GPU_MEMORY=1`): logs the SDPA geometry, Q/K/V/pair bytes,
  the device's `currentAllocatedSize`, the delta since before the encode, the
  **factor** and the size a dense score matrix would need;
* level 2 (`H3_DEBUG_GPU_MEMORY=2` or `wait`): additionally logs the same
  numbers after the next command buffer completes. That sample is taken inside
  `h3_gpu_submit` after its existing wait, so the instrumentation never adds a
  wait or changes scheduling;
* nothing is logged when the variable is unset, and the existing startup
  allocation log (`h3_gpu.m:406-410`) keeps working.

Output format:

```
h3: SDPA workspace [after-encode] seq=37810 heads=56 head_dim=128 dtype=bf16 \
q=516.9 MiB pair=1033.8 MiB device_allocated=... MiB delta=... MiB \
factor=... dense_scores=152700.0 MiB
```

How to read it at the benchmark geometry (`DERIVED` from S = 37,810, 56 heads,
128 dims, BF16):

| Quantity | Bytes |
| --- | --- |
| one Q (or K, or V) tensor | 516.9 MiB |
| a Q+K pair ("factor 1.0") | **1.01 GiB** |
| a dense score matrix, all heads | **~149 GiB** |

| Measured factor | Interpretation | Action |
| --- | --- | --- |
| ~1-4 | tiled workspace, small relative to activations | memory plan stands |
| ~10-40 | MPSGraph materialises a large slice of the score matrix | chunk the attention at the engine level |
| > 40 | the full-matrix regime | native SDPA is mandatory, and 128 GiB may not run the benchmark at all |

**Caveat:** MPSGraph is opaque. If `delta` is ~0 at both samples, the workspace
is either preallocated or transient; the answer then needs a GPU capture
(`MTL_CAPTURE_ENABLED=1` plus an Xcode frame capture) and the doc's conclusion
must say so rather than assume MPSGraph is cheap.

---

## 5. M3 Max vs M5 Max

Source facts (h3.c at `8974cc0`):

| Path | M3 Max | M5 Max | Evidence |
| --- | --- | --- | --- |
| `h3_spark_sdpa_v2` (this work) | **yes** | **yes** | plain MSL 3.1: `simd_sum`, `ushort4`, threadgroup memory; no Metal 4 API |
| SDPA workspace instrumentation | yes | yes | host ObjC only |
| Metal 4 TensorOps BF16 projections | **no** | yes (macOS 26) | `h3_gpu.m:421-428` gates on the M5 device name; `h3_metal.m:42-44` probes Metal4 |
| INT8 KV/MLP projections | **no** | yes | `tensorOpsEnabled` gate at `h3_gpu.m:2760-2762`; `h3_dit.c:1633-1641` |
| MPSGraph matmuls / SDPA | yes | yes | current default on both |

**Primary target: M5 Max.** Reasons: it is the only hardware where the measured
throughput anchor exists (19.3 TFLOP/s effective, `MEASURED`) and where the
projection paths have native TensorOps/INT8; the v2 SDPA kernel is portable, so
M3 Max remains a supported compatibility target at no extra kernel cost. The
M3/M5 split only matters for the projection and quantisation paths, which are
owned by the quant and integration tasks.

---

## 6. Verification on this host (Android, aarch64)

```
$ make -C tests/metal test
...
19 checks, 0 failures

$ python3 tests/metal/lint_shaders.py
checking shaders/spark/h3_linear_w4a8_bf16.metal
  h3_linear_w4a8_bf16.metal:h3_linear_w4a8_bf16: threadgroup 28160 B, 7 buffers
checking shaders/spark/h3_sdpa_paged_rola_bf16.metal
  h3_sdpa_paged_rola_bf16.metal:h3_rola_block_scores: threadgroup 512 B, 4 buffers
  h3_sdpa_paged_rola_bf16.metal:h3_sdpa_paged_rola_bf16: threadgroup 32768 B, 6 buffers
checking shaders/spark/h3_sdpa_v2.metal
  h3_sdpa_v2.metal:h3_spark_sdpa_v2: threadgroup 17408 B, 7 buffers

all shader checks passed
```

New v2 tests and what they pin:

| Test | Result |
| --- | --- |
| `v2_dense_fallback` (q_len 40, kv_len 100, tails) vs exact oracle | pass |
| `v2_matches_v1` (32/64 tiling, same keys) | pass, worst relative error **0.000e+00** |
| `v2_routed_evicted` (RoLA top-k block map + one evicted page) vs oracle | pass |

The v2/v1 agreement is exact because both references accumulate the keys in the
same order with the same operations; only the staging and tiling differ.

`make -C tests/metal probe` prints `skip: the Metal probe needs a Mac` here.

Additional checks done here:

* **UndefinedBehaviourSanitizer**: the full suite rebuilds and passes with
  `-fsanitize=undefined -fno-sanitize-recover=all` (19 checks, 0 failures).
  AddressSanitizer cannot initialise in this proot environment (allocator
  address-space reservation fails), and valgrind is not installed, so
  out-of-bounds reads are not machine-checked on this host.
* **Bounds review** (the reason that matters): while reviewing the v2 staging
  loop it was found to read K/V rows past `kv_len` on the last partial tile
  (`row_base + token >= kv_len`), which is an out-of-bounds read because the
  engine's K/V buffers hold exactly `sequence` rows. Both the shader and the
  CPU reference now guard the staging with `row_base + token >= kv_len`.
* **Bracket balance** of the three edited ObjC/ObjC++ files (after stripping
  comments and strings): `h3_gpu.m` 455/455 braces, `h3_spark_sdpa.mm` 16/16,
  `probe_sdpa_v2.mm` 18/18. This is a typo check, not a compile.

---

## 7. Mac handover (exact commands, BLOCKED here)

Run from the `spark/r04/b` checkout. Never stop or restart Strata on port 8080.

```sh
# 0. Build the engine (includes h3_spark_sdpa.mm)
make -j8

# 1. Portable suites (must match section 6)
make -C tests/metal test lint

# 2. Compile the v2 shader
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -Wall \
  -c shaders/spark/h3_sdpa_v2.metal -o build/sdpa_v2.air
xcrun -sdk macosx metallib build/sdpa_v2.air -o build/sdpa_v2.metallib

# 3. Pipeline creation + GPU-vs-CPU-reference probe
make -C tests/metal probe
./tests/metal/probe_sdpa_v2 shaders/spark/h3_sdpa_v2.metal

# 4. Enable the native path in the engine (falls back automatically)
H3_SPARK_SDPA_V2=1 H3_SPARK_SDPA_V2_DIAGNOSTIC=1 ./h3 --profile \
  -d "$MODEL" -p "A red fox walks through fresh snow." \
  --width 1344 --height 768 --frames 124 --steps 1 -o outputs/r04_probe.mp4

# 5. SDPA workspace at the benchmark geometry (answers open question 1)
H3_DEBUG_GPU_MEMORY=2 ./h3 --profile \
  -d "$MODEL" -p "A red fox walks through fresh snow." \
  --width 1344 --height 768 --frames 124 --steps 1 -o outputs/r04_mem.mp4 2>&1 \
  | grep "SDPA workspace"
```

If step 3 fails to link, the probe rule is the first thing to fix
(`tests/metal/Makefile`, Mac-only `probe` target).

---

## 8. Open questions and risks

1. **Workspace may be invisible** to `currentAllocatedSize` (see §4 caveat).
   A GPU capture is the fallback.
2. **The v2 kernel is unoptimised.** It is a correctness-shaped prototype:
   scalar per-key reductions, no double buffering, no `simdgroup_matrix` for
   QK/PV. Its ceiling is discussed in R03-B §4.1; do not read it as a speed
   claim.
3. **Reconcile with R04-A** when its design lands: v2 uses page 64 / tile 32 and
   separate K/V; if R04-A specifies a different block size or an MMA-based
   score path, the CPU reference and the lint constants must change together.
4. **The harness is unbuilt.** Expect ordinary Mac-side fixes (ARC bridging,
   `-Wconversion` casts) on the first run.
5. **RoLA routing is unchanged from v1** (`h3_rola_block_scores` in
   `h3_sdpa_paged_rola_bf16.metal`); v2 only consumes the block map. The host
   top-k selection is still CPU-side.
