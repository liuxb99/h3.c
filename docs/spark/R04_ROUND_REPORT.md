# Spark R04 round report

Round: R04 (Spark x h3-metal, Mac Apple Silicon).
Date: 2026-12-10. Author: integration (R04-E).
Merged tree: `spark/r04/integration` in `/root/workspace/mac-metal/wt/e`.
Base: `spark/r03/integration` at
`58c406b2e8fc5a5bf6ca6858944e1d668b5e3c0e` (which contains h3.c main
`8974cc055ea9c02fcd14cc27dfda3e1027c05153`).

Status vocabulary in this report is restricted to:

- **PASS** — verified on the Android/Linux host by a command in §3.
- **BLOCKED** — needs a Mac (Metal compile, GPU run, timing, quality, memory).
- **ESTIMATE** — a model, bound or extrapolation, not a measurement.

No Mac-dependent item is marked PASS. The Mac worker was unreachable all
round, so every Metal number is BLOCKED or ESTIMATE.

---

## 1. Executive summary

R04 attacked the R03 conclusion that the sparse-attention path was unproven.
The round delivered:

1. An autopsy of Sol-Attn v1 that explains both its noise and its 3.4x
   slowdown from the code, plus a v2 routing design with a GPU-side selection
   pipeline.
2. A v2 SDPA kernel (MSL), an Objective-C++ dispatch harness behind
   `H3_SPARK_SDPA_V2`, and exact MPSGraph SDPA workspace instrumentation.
3. A W4A8 format with a streaming repacker, a fused reference matmul, an
   engine hook behind `H3_SPARK_W4A8`, and 2,687 parity checks.
4. Explicit SDPA workspace and VAE-decode bounds with refreshed 128/256 GiB
   tables.
5. This integration: a portable CI runner, the merged tree, and decision
   gates for the 300 -> 180 -> 120 -> 60 s ladder.

No Mac run happened. The ladder has **no passed gate**: every gate is
BLOCKED, and the report says exactly which measurement would open it.

---

## 2. Repo inventory (exact commits)

| Branch | Tip commit | Base | Adds |
| --- | --- | --- | --- |
| `spark/r03/integration` | `58c406b2e8fc5a5bf6ca6858944e1d668b5e3c0e` | h3.c main `8974cc0` | R03 merged tree |
| `spark/r04/a` (algo) | `8b99f3bbf6803ce7d430a41b70c89beebf274b25` | `58c406b` | `docs/spark/R04_ALGO_SOLV2.md`, `tests/test_spark_routing.c`, `Makefile` target `spark-routing` |
| `spark/r04/b` (metal) | `1d15a90630ec5e3c954929691f18bc32b6860137` | `58c406b` | `shaders/spark/h3_sdpa_v2.metal`, `h3_spark_sdpa.{h,mm}`, `h3_gpu.m` instrumentation, `Makefile` `.mm` rule, `docs/spark/R04_METAL_KERNEL.md`, `tests/metal/` v2 references and probe |
| `spark/r04/c` (quant) | `aed18dd80617336f6437767ed030b95f73814e2c` (R04-C was `c7b5ff3`; `aed18dd` is the glibc fix) | `58c406b` | `h3_spark_w4a8.{c,h}`, `tools/w4a8_repack/`, `tests/test_spark_w4a8.c`, `shaders/spark/h3_linear_w4a8_int8_bf16.metal`, `docs/spark/R04_QUANT_W4A8.md`, `h3_dit.c` hook |
| `spark/r04/d` (memory) | `6c9956fbfe285fe8990fe4d9bd42df36f60ee028` | `58c406b` | `docs/spark/R04_MEMORY.md`, `docs/spark/R04_MEMORY_TABLES_{128,256}GB.csv`, `tests/test_r04_memory.py`, extended `tools/r03_memory_calculator.py` |
| `spark/r04/e` (integration slot) | `58c406b2e8fc5a5bf6ca6858944e1d668b5e3c0e` | `58c406b` | empty base branch for this merge |
| `spark/r04/integration` | merge commits `4648bf4` (a), `f3fdcbf` (b), `12bc0d4` (c @ `c7b5ff3`), `ea18777` (d), `ed56865` (c fix @ `aed18dd`) + `tools/spark_ci.sh` + this report | `58c406b` | everything above |

Merge conflicts: two, both from `spark/r04/c`, in `Makefile` and
`tests/metal/lint_shaders.py`. Both were resolved by keeping **both** sides:
the `LIB_MM` ObjC++ object list and the `H3_SPARK_W4A8` conditional from b/c,
and both shader-manifest entries (`h3_spark_sdpa_v2` and
`h3_linear_w4a8_int8_bf16`). No member evidence was discarded.

External sources pinned in the R04 docs: h3.c `origin/rd/dot-h3c-metal`
`cb2e7950d669` (Sol-Attn prior art), AI-Movies-go HEAD `c19088c2` (master;
fasth3 branches `2e2e0f8f`, `3ed9984e`), SparkDiffusion `307f03212a86`.

---

## 3. Portable CI (`tools/spark_ci.sh`)

One runner for every Android/Linux-testable suite. It exits non-zero if any
suite fails (`--strict` also fails on skips; `--list` and `--only NAME` are
supported).

```
$ bash tools/spark_ci.sh
spark_ci: root=/root/workspace/mac-metal/wt/e cc=cc python=python3
...
== RESULT: PASS  spark-oracle (0s)
== RESULT: PASS  spark-routing (1s)
== RESULT: PASS  metal-protos (0s)
== RESULT: PASS  quant (0s)
== RESULT: PASS  memory-r03 (1s)
== RESULT: PASS  memory-r04 (0s)
== RESULT: PASS  bench-report (0s)
== RESULT: PASS  bench-cli (8s)
== RESULT: PASS  portable-guard (0s)
== RESULT: PASS  w4a8 (2s)
== RESULT: PASS  w4a8-engine (0s)
== spark_ci summary: 11 passed, 0 failed, 0 skipped
[exit 0]
```

Suite details:

| Suite | Command | Checks |
| --- | --- | --- |
| `spark-oracle` | `make CC=cc spark-oracle` | 1350 checks, 0 failures |
| `spark-routing` | `make CC=cc spark-routing` | 213 checks, 0 failures |
| `metal-protos` | `make -C tests/metal CC=cc test` | 19 checks, 0 failures + shader lint |
| `quant` | `make -C tools/spark_quant CC=cc test` | 4710 checks, 0 failures |
| `memory-r03` | `python3 tests/test_r03_memory.py` | 26 tests OK |
| `memory-r04` | `python3 tests/test_r04_memory.py` | 23 tests OK |
| `bench-report` | `python3 tests/test_spark_bench_report.py` | 14 tests OK |
| `bench-cli` | `bash tests/test_spark_bench.sh` | 54 assertions, 0 failed |
| `portable-guard` | grep for CUDA/torch in portable code | no CUDA/NVIDIA code, no torch/cupy/triton imports |
| `w4a8` | `make -C tools/w4a8_repack CC=cc test` | 2687 checks, 0 failures |
| `w4a8-engine` | `make CC=cc h3_w4a8_tests && ./h3_w4a8_tests` | 2687 checks, 0 failures |

### 3.1 Resolved blocking finding (W4A8 / glibc)

The first merged CI run was **red**:

```
h3_spark_w4a8.c:435:9: warning: implicit declaration of function 'fseeko'
h3_spark_w4a8.c:435:23: error: 'off_t' undeclared (first use in this function)
make: *** [Makefile:224: h3_spark_w4a8.o] Error 1
```

Cause: the engine Makefile passes `-D_DARWIN_C_SOURCE`, which is a no-op under
glibc with strict `-std=c11`, so POSIX `fseeko`/`off_t` were hidden. The captain
assigned the fix to quant (t12); `spark/r04/c` gained
`aed18dd80617336f6437767ed030b95f73814e2c` ("request POSIX feature macros for
fseeko/off_t on glibc"), which defines `_POSIX_C_SOURCE 200809L` and
`_FILE_OFFSET_BITS 64` for non-Apple builds only. That commit was merged into
`spark/r04/integration` (`ed56865`) and the suite now passes 2,687 checks with
0 failures. The Darwin feature set is untouched.

---

## 4. Per-workstream results

| # | Workstream | Claim | Evidence | Status |
| --- | --- | --- | --- | --- |
| A1 | algo | Sol-Attn v1 score kernel reads pooled-K at the pooled-Q offset (all six branches) | code map, `R04_ALGO_SOLV2.md` §2.1 | PASS |
| A2 | algo | v1 pooled compensation is not mass-preserving | §2.2 | PASS |
| A3 | algo | v1 threshold budget is unbounded/data-dependent and does per-row binary search | §2.3-2.4 | PASS |
| A4 | algo | v1 is dispatch/latency bound (4 dependent dispatches/block, 1200/run, 8.7 ms/dispatch) and scalar non-MMA | §3.1-3.3 | PASS |
| A5 | algo | mean-pooled top-k is within 0.002 of the mass oracle | routing proxy oracle (213 checks) | PASS |
| A6 | algo | v1 tau rule spends ~1.2 blocks for only 25-31% of mass | proxy oracle | PASS |
| A7 | algo | the three sigma grids differ measurably (0.447 / 0.458 / 0.515 recall at 4 blocks) | proxy oracle | PASS |
| A8 | algo | v2 routing design + MSL kernel contract | `R04_ALGO_SOLV2.md` §4-5 | PASS |
| A9 | algo | v2 routing improves real video quality | proxy only, no Mac | BLOCKED |
| B1 | metal | v2 kernel CPU mirror: dense fallback vs oracle, v2 vs v1 (0.000e+00), routed+evicted vs oracle | `tests/metal` 19 checks | PASS |
| B2 | metal | v2 staging-loop out-of-bounds read found and fixed in shader and reference | review fix in R04-B | PASS |
| B3 | metal | shader lint cross-checks (`H3_TILE_K`/`H3_PAGE_TOKENS`) | lint passes | PASS |
| B4 | metal | v2 shader compiles and runs on Metal | not compiled | BLOCKED |
| B5 | metal | SDPA workspace actually allocated at S=37,810 | instrumentation added, not run | BLOCKED |
| C1 | quant | W4A8 format + fused reference matmul match the oracle | 2687 checks, 0 failures | PASS |
| C2 | quant | streaming repacker dry-run/manifest/checksums/read-back | tool tests | PASS |
| C3 | quant | Android CPU throughput (repack 344-404 MB/s; matmul 0.73-3.87 GFLOP/s) | measured on this phone | PASS (Android only) |
| C4 | quant | Metal W4A8 kernel compiles/runs and is faster than BF16 | prototype lints only | BLOCKED |
| D1 | memory | R03 calibration still holds after R04 extensions (0.39% / -0.45% / 0.53% / 0.28%) | 49 Python tests total | PASS |
| D2 | memory | SDPA workspace band 0.5-17.2 GiB (dense bound 149.12 GiB BF16) | bounded model | ESTIMATE |
| D3 | memory | VAE decode at 124 frames = 1.667 PFLOP; time 37-333 s | work decomposition | ESTIMATE |
| D4 | memory | 128/256 GiB tables with R04 levers | calculator | ESTIMATE |
| E1 | integration | five R04 branches merge without evidence loss | this tree, `git log` | PASS |
| E2 | integration | portable CI runner covers all suites and fails on failure | `tools/spark_ci.sh`, §3 | PASS |
| E3 | integration | decision gates defined, none passed | §9 | PASS (definition); gates BLOCKED |
| E4 | integration | Mac verification protocol v2 | §8 | PASS (definition); execution BLOCKED |
| R1 | all | any Mac end-to-end speedup of the R04 levers | no Mac timing exists | BLOCKED |

---

## 5. Carried-forward R03 reconciliation

Still true in R04 and must be repeated in every R04 claim:

1. **Sol-Attn v1 was slower and broken.** The measured M5 Max A/B was 4.362 s
   exact vs 14.774 s Sol-Attn (3.4x slower) with noise output. R04-A explains
   the mechanism (wrong pooling offset, non-mass-preserving compensation,
   dispatch-bound scalar kernel); that explanation does not make v2 fast or
   correct. v2 is BLOCKED on a Mac.
2. **No attention KV cache exists on any h3.c branch.** KV eviction cannot
   speed up the current bidirectional DiT; it is a memory/AR-mode lever only.
3. **RoLA's low-rank branch needs trained weights** (`proj_q`, `proj_k`,
   `gate_proj`, `gate_bias`) that the H3 checkpoint does not contain. Only the
   checkpoint-free routing policy is portable.
4. **Step grids differ** (AnyFlow2 4-step euler, Pika Flex 6-step renoise over
   knots, Spark chunk grid with one commit forward per chunk), so speedups must
   never be multiplied; R04-A's proxy shows top-k must even be re-tuned per
   grid.

---

## 6. Interaction analysis

The R03 decomposition still holds:
`T_end = T_load + N_steps * (T_gemm + T_attn(sparse, reuse, tokens)) + T_decode`.

R04 additions:

- **Routing quality x step grid.** Recall at a fixed block budget differs per
  sigma grid (0.447 / 0.458 / 0.515 at 4 blocks, PROXY). A budget tuned on one
  grid does not transfer; evaluate per preset.
- **Sparse attention x workspace.** Keeping 11.5% of blocks at topk 0.1 cuts
  the attention workspace from 2.02 to 0.23 GiB (L1) but not the dense K/V
  tensors themselves; the compute saving is the point, the memory saving is
  secondary.
- **W4A8 x attention.** W4A8 shrinks the projection weights (35.89 -> 10.09
  GiB); attention is ~70% of arithmetic at this geometry and is untouched by it.
- **W4A8 x SSD streaming.** Their memory deltas overlap (both remove resident
  weights). The "best combined 6.43 GiB" row has four unmeasured factors and is
  not a result.
- **SDPA workspace x peak memory.** The workspace band (0.5-17.2 GiB) is large
  enough to move the 128 GiB verdict; it must be measured, not assumed.
- **VAE decode x end-to-end.** 1.667 PFLOP at 5-45 TFLOP/s is 37-333 s, i.e.
  the decode can dominate a 60 s target. Its real share is unknown.

---

## 7. Memory and performance snapshot

| Quantity | Value | Nature |
| --- | --- | --- |
| Packed sequence at 1344x768x124 | S = 37,810 rows (37,296 video + 414 audio + 100 text) | DERIVED |
| DiT BF16 block weights | 35.89 GiB | DERIVED |
| Baseline DiT phase peak (R03 table) | 47.22 GiB | ESTIMATE (calibrated at 512) |
| SDPA workspace band | 0.5-17.2 GiB (dense bound 149.12 GiB BF16) | ESTIMATE |
| W4A8 DiT block weights | 10.09 GiB | DERIVED |
| Best combined W4A8 + SSD | 6.43 GiB | ESTIMATE (four unmeasured factors) |
| Chunking + KV window | -5.38 GiB vs baseline | ESTIMATE |
| VAE decode work at 124 frames | 1.667 PFLOP; 37-333 s at 45-5 TFLOP/s | ESTIMATE |
| Attention share of FLOPs at S=37,810 | 70.0% | DERIVED |
| Per-eval time at S=37,810 | 151 s dense / 59 s RoLA-12.7% | ESTIMATE (19.3 TFLOP/s anchor) |

No row here is a Mac measurement.

---

## 8. Mac verification protocol v2

Prerequisites: a Mac reachable by the operator (M5 Max primary, M3 Max
compatibility), a complete h3 model directory, Xcode Command Line Tools,
FFmpeg/FFprobe, python3, `gh` credentials. Safety rules are unchanged: never
stop/restart/reconfigure Strata on port 8080; only GET-probe it. Memory guard:
swap > 45 GiB, used > 88%, or repeated Strata API failures -> terminate h3, keep
logs, report FAIL.

Order of work (each step attaches artifacts; a step that fails stops the
queue):

1. Checkout `spark/r04/integration`, `make -j8`, `./h3 --info -d "$MODEL"`.
2. Re-run `tools/spark_ci.sh` on the Mac. It must be 11/11 green (it is
   portable, so a Mac-only failure is a real portability bug).
3. Baseline unified benchmark, both presets, `--repeat 3`, with
   `--strata-url` probe: `tools/spark_bench.sh ... --preset anyflow2` and
   `--preset pika-flex`.
4. Instrumented workspace run: `H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3
   --profile ...` at 1344x768x124 (level 2 for post-completion sampling).
5. v2 SDPA: compile the shader, create the pipeline, run the GPU-vs-CPU probe,
   then A/B `H3_SPARK_SDPA_V2=1` vs off at the same seed/steps.
6. W4A8: `make -j && ./h3_w4a8_tests`, then the guarded engine parity and the
   Metal kernel once wired.
7. VAE decode timing at 124 frames (isolate decode from the profile).
8. M3 Max compatibility run (BF16 fallback, no TensorOps).
9. Fill the gate table (§9) from the reports and send them back with the
   `SPARK R03 RESULT` template from `docs/spark/R03_MAC_HANDOVER.md` §6.

Artifacts per run: `report.json`, `run-N.stderr.log`, `run-N.mp4` + sha256,
`capture.env`, `h3-argv.nul`, `runs.tsv`.

---

## 9. Decision gates for the 300 -> 180 -> 120 -> 60 s ladder

No gate is passed. "Advance" requires a measured Mac result from the unified
benchmark with quality and A/V sync passing; anything else stops.

| Gate | Advance only if (measured on Mac) | Stop if | Experiment that produces it | Status |
| --- | --- | --- | --- | --- |
| **G0: baseline** | AnyFlow2 4-step and Pika Flex 6-step both complete at 1344x768/124 with audio, `report.json` status pass, and median wall recorded | Cannot produce a valid MP4, or AV sync/quality fails, or peak exceeds the memory guard | `tools/spark_bench.sh --preset {anyflow2,pika-flex} --repeat 3` | BLOCKED |
| **G1: 300 -> 180 s** | At least one preset's median end-to-end wall <= 180 s with quality pass, AV pass, and peak <= 80% of RAM | Median > 300 s (no improvement over baseline) or any quality/AV failure | G0 run + one accepted single lever (measured DiD < 0) | BLOCKED |
| **G2: 180 -> 120 s** | Median <= 120 s with v2 SDPA on/off DiD strictly negative, W4A8 engine parity pass, quality pass, AV pass | SDPA DiD >= 0 (no gain), SDPA workspace pushes peak over the guard, or W4A8 parity fails | v2 SDPA A/B + W4A8 parity + full unified benchmark | BLOCKED |
| **G3: 120 -> 60 s** | Median <= 60 s with all levers combined, quality pass, AV pass, peak <= 75% of recommended working set, and interaction factor I = S_combined/(prod S_i) >= 0.8 | I < 0.5 (savings mostly overlap), quality fail, or memory guard trips | full A/B matrix (one factor at a time + combined) | BLOCKED |

Gate evidence rules: a gate row needs the report JSON and the MP4 sha256; a
speedup alone never opens a gate; a gate opened on one preset does not open it
for the other.

---

## 10. Open questions and prioritized Mac queue

Q1. What SDPA workspace does MPSGraph allocate at S=37,810 (L0 0.50, L1 2.02,
tiled 3.03/9.09/17.16, dense 149.12 GiB)?
Q2. Does the v2 SDPA kernel match the CPU reference on GPU, and what is its
latency vs MPSGraph?
Q3. Does v2 routing capture enough attention mass, and must top-k be re-tuned
per sigma grid?
Q4. What is the real VAE decode share at 124 frames (bound 37-333 s)?
Q5. Does W4A8 Metal parity hold within the documented tolerances, and is it
faster than BF16/INT8?
Q6. Do the `H3_SPARK_SDPA_V2` and `H3_SPARK_W4A8` hooks preserve output quality?
Q7. What is the real peak unified memory at the benchmark geometry, and does it
fit 128 GiB?
Q8. What is the measured attention share / per-eval time vs the 19.3 TFLOP/s
extrapolation?
Q9. Do AnyFlow2 4-step and Pika Flex 6-step respond the same way to sparse,
reuse and token reduction?
Q10. Is M3 Max compatible (no TensorOps), and what regresses there?

Prioritized queue:

| Priority | Step | Answers | Exact command |
| --- | --- | --- | --- |
| P0 | Mac access + build + CI green | Q5 (build) | `make -j8 && tools/spark_ci.sh` |
| P1 | Instrumented baseline | Q1, Q7, Q8 | `H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3 --profile -d "$MODEL" -p "$PROMPT" --width 1344 --height 768 --frames 124 --steps 20 -o outputs/r04-baseline.mp4` |
| P2 | Unified baseline both presets | Q7, Q9 | `tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" --preset anyflow2 --repeat 3 --strata-url http://127.0.0.1:8080/` (then `--preset pika-flex`) |
| P3 | v2 SDPA compile + probe + A/B | Q2, Q6, Q8 | shader commands in `docs/spark/R04_METAL_KERNEL.md` §7, then A/B with `H3_SPARK_SDPA_V2=1` |
| P4 | Routing-quality check per grid | Q3, Q9 | run the routing oracle and a small-canvas A/B on each preset |
| P5 | W4A8 parity and hook A/B | Q5, Q6 | `make -j && ./h3_w4a8_tests`, then `H3_SPARK_W4A8=1` vs off (tolerances in `R04_QUANT_W4A8.md` §7) |
| P6 | VAE decode timing | Q4 | profile a 124-frame run, subtract DiT/text/mux |
| P7 | Peak-memory verdict 128/256 GiB | Q1, Q7 | `report.json` `peak_metal_gib` + `/usr/bin/time -l` + swap |
| P8 | M3 Max compatibility | Q10 | repeat P1-P3 on M3 Max |

---

## 11. GitHub branches

Repository: https://github.com/liuxb99/h3.c

| Branch | URL |
| --- | --- |
| `spark/r04/a` | https://github.com/liuxb99/h3.c/tree/spark/r04/a |
| `spark/r04/b` | https://github.com/liuxb99/h3.c/tree/spark/r04/b |
| `spark/r04/c` | https://github.com/liuxb99/h3.c/tree/spark/r04/c |
| `spark/r04/d` | https://github.com/liuxb99/h3.c/tree/spark/r04/d |
| `spark/r04/e` | https://github.com/liuxb99/h3.c/tree/spark/r04/e |
| `spark/r04/integration` | https://github.com/liuxb99/h3.c/tree/spark/r04/integration |

Push verification is `git ls-remote --heads origin 'spark/r04/*'`; the exact
output is recorded in the integration task report. If a push fails, the exact
error is reported there instead of claiming success.

---

## 12. Deliverable index

| File | Owner | Purpose |
| --- | --- | --- |
| `docs/spark/R04_ALGO_SOLV2.md` | algo | v1 autopsy, v2 routing, proxy oracle |
| `tests/test_spark_routing.c` | algo | 213-check routing oracle |
| `docs/spark/R04_METAL_KERNEL.md` | metal | v2 kernel, harness, workspace instrumentation |
| `shaders/spark/h3_sdpa_v2.metal` | metal | v2 SDPA kernel |
| `h3_spark_sdpa.{h,mm}` | metal | dispatch harness |
| `tests/metal/` | metal | v2 references and probe |
| `docs/spark/R04_QUANT_W4A8.md` | quant | W4A8 format, tool, hook, parity |
| `tools/w4a8_repack/` | quant | streaming repacker and benchmark |
| `h3_spark_w4a8.{c,h}` | quant | format + reference matmul |
| `tests/test_spark_w4a8.c` | quant | 2687-check parity suite |
| `docs/spark/R04_MEMORY.md` + CSVs | memory | workspace/VAE bounds and refreshed tables |
| `tools/r03_memory_calculator.py`, `tests/test_r04_memory.py` | memory | calculator and 23 R04 tests |
| `tools/spark_ci.sh` | integration | portable CI runner |
| `docs/spark/R04_ROUND_REPORT.md` | integration | this report |
