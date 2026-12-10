# Spark R03 round report

Round: R03 (Spark x h3-metal, Mac Apple Silicon).
Date: 2026-12-10. Author: integration (R03-E2), from the merged tree
`spark/r03/integration` in `/root/workspace/mac-metal/wt/e`.
Base: h3.c `main` at `8974cc055ea9c02fcd14cc27dfda3e1027c05153`.

Status vocabulary in this report is restricted to:

- **PASS** — verified on the Android/Linux host by a command in §4.
- **BLOCKED** — needs a Mac (Metal compile, GPU run, timing, quality, memory).
- **ESTIMATE** — a model or extrapolation, not a measurement.

No Mac-dependent item is marked PASS. The Mac worker was unreachable this
round (SSH authentication failed), so every Metal claim is BLOCKED or
ESTIMATE.

---

## 1. Executive summary

The round produced five workstreams on five branches plus this integration
branch. All five merged into `spark/r03/integration` without conflicts. Every
test in the merged tree that can run without a Mac passes (§4).

The honest headline is that **no Mac speedup was measured**. The round's
durable results are:

1. A source-grounded map of where Spark's three optimisations can and cannot
   plug into h3.c, with a portable oracle for the policies.
2. A backend study that locates the real bottleneck (attention is ~70% of the
   arithmetic at the benchmark geometry) and provides CPU-verified prototypes
   for the two kernels that matter.
3. A portable quantization reference with measured memory ratios and a fused
   dequant matmul that does not expand the model.
4. A calibrated unified-memory calculator for 128 GiB and 256 GiB Macs.
5. A unified benchmark CLI and Mac handover package that fail honestly when a
   metric is missing.

The 300 -> 180 -> 120 -> 60 s ladder was **not reached or verified**. The best
end-to-end ESTIMATE (190-225 s, §8) is not a result and must not be quoted as
one.

---

## 2. Repo inventory (exact commits)

| Branch | Tip commit | Base | Adds |
| --- | --- | --- | --- |
| `main` | `8974cc055ea9c02fcd14cc27dfda3e1027c05153` | — | baseline engine |
| `spark/r03/a` (algo) | `1e55bdfc178a355923e209ca82f35ab24ad7d716` | main | `docs/spark/R03_ALGO_INTEGRATION.md`, `tests/test_spark_window.c`, `Makefile` target `spark-oracle` |
| `spark/r03/b` (metal) | `efd18ecbeeb287964a1f8d9ff430ee7f9a72f631` | main | `docs/spark/R03_METAL_BACKENDS.md`, `shaders/spark/h3_sdpa_paged_rola_bf16.metal`, `shaders/spark/h3_linear_w4a8_bf16.metal`, `tests/metal/` |
| `spark/r03/c` (quant) | `81ddb6d956f1f19883397a924f3df33ccb468209` | main | `docs/spark/R03_QUANT.md`, `tools/spark_quant/`, `tests/test_spark_quant.c` |
| `spark/r03/d` (memory) | `b8be489ea714a2d6f5871a2bfd0ca0963c96b038` | main | `docs/spark/R03_MEMORY.md`, `docs/spark/R03_MEMORY_TABLES_{128,256}GB.csv`, `tools/r03_memory_calculator.py`, `tests/test_r03_memory.py` |
| `spark/r03/e` (e2e/acceptance) | `b99d9ee588b65ca6c69719a0e38a26fe5d2494bc` | main | `docs/spark/R03_ACCEPTANCE.md`, `docs/spark/R03_MAC_HANDOVER.md`, `tools/spark_bench.sh`, `tools/spark_bench_report.py`, `tests/test_spark_bench{,_report}.*` |
| `spark/r03/integration` | merge of a,b,c,d,e (merge HEAD `ace89806b578cab1cfbbe552d2fffc1452d789da`) + this report | main | all of the above |

The five merges were clean: no conflicts, no member evidence was discarded.
The root `Makefile` merged both the `spark-oracle` target and the existing
targets intact.

External sources pinned in the member docs: SparkDiffusion
`307f03212a86`, tela-mobile `a9013ce8d6d1`, h3.c `feat/mac-pika-flex`
`8595ee98d596`, h3.c `origin/rd/dot-h3c-metal` `cb2e7950d669`.

---

## 3. Per-workstream results

| # | Workstream | Claim | Evidence | Status |
| --- | --- | --- | --- | --- |
| A1 | algo | KV sliding window + host offload + paged eviction policy matches brute force | `tests/test_spark_window.c` (1350 checks) | PASS |
| A2 | algo | RoLA block routing (prefix always, top-k video, current block forced) matches brute force | same oracle | PASS |
| A3 | algo | Sol-Attn threshold rule (higher tau never selects more blocks) | same oracle | PASS |
| A4 | algo | h3.c already contains block-sparse Sol-Attn; v1 was slower and broken | `docs/evidence/2026-11-25_solAB.md` on `rd/dot-h3c-metal`: 4.362 s baseline vs 14.774 s Sol-Attn (3.4x slower), output noise; all-exact run also noise | PASS (source audit of a measured Mac FAIL) |
| A5 | algo | No attention KV cache exists on any h3.c branch | `git grep -il 'kv[_ ]cache'` across branches; only a cooperative QKV projection buffer cache | PASS |
| A6 | algo | RoLA low-rank branch is usable on the native checkpoint | requires trained `proj_q/proj_k/gate_proj/gate_bias`; H3 checkpoint has none (Spark-trained) | BLOCKED |
| A7 | algo | RoLA sparse-attention net speedup | 1.3x-4x attention ESTIMATE; end-to-end ~190-225 s ESTIMATE | ESTIMATE |
| A8 | algo | Chunk scheduler speeds up the current DiT | h3.c DiT is bidirectional; chunk-causal is a semantics change, not an optimisation | ESTIMATE (0% as-is) |
| B1 | metal | Paged/evicted SDPA and RoLA block-score CPU references | `tests/metal` (16 checks, 0 failures) | PASS |
| B2 | metal | Shader static checks | `lint_shaders.py`: all shader checks passed | PASS |
| B3 | metal | Shaders compile and run on Metal | `xcrun metal` not run (no Mac) | BLOCKED |
| B4 | metal | Workload model at 1344x768x124: S ~ 37,710, 2.91e15 FLOPs/eval, attention 70.0% | derived from `h3_host.c`, `h3_dit.c` | ESTIMATE |
| B5 | metal | Per-eval time at S=37,710: 151 s dense, 59 s at RoLA 12.7% blocks | 2.49 s anchor at 512x512x22 = 19.3 TFLOP/s, extrapolated | ESTIMATE |
| C1 | quant | MXFP8/INT8/INT4/GGUF Q8_0/Q4_K/Q6_K block dequant + fused matvec/N=4 matmul match references | `tools/spark_quant` (4710 checks, 0 failures, UBSan clean reported) | PASS |
| C2 | quant | DiT block weight memory: BF16 35.89 GiB -> INT4/Q4_K 10.09 GiB (3.56x), INT8 17.96 (2.00x), MXFP8 18.51 (1.94x) | arithmetic over `19,267,584,000` params | PASS |
| C3 | quant | Android CPU throughput per format | measured on this phone, single-thread scalar | PASS (Android only; not a Mac number) |
| C4 | quant | Metal fused-dequant kernel | design only | BLOCKED |
| D1 | memory | Calculator reproduces h3.c published numbers | BF16 tensor peak 36.544 vs 36.4 GiB (+0.39%), int8 MLP-only 25.783 vs 25.9 (-0.45%), 512-class e2e 40.31 vs 40.1 GB (+0.53%), video VAE 9.025 vs ~9 GiB (+0.28%); 26 Python tests | PASS |
| D2 | memory | Baseline DiT phase peak at 1344x768x124 | 47.22 GiB (weights 35.89 + KV 3.03 + act 5.70 + sched 0.35 + attn ws 1.01) | ESTIMATE (CALIBRATED_512) |
| D3 | memory | MPSGraph SDPA workspace at 37.8k rows | unknown; dense scores would be ~149 GiB BF16 (~318 GB FP32) | BLOCKED |
| E1 | e2e | Benchmark CLI argument parsing, preset mapping (4/6 steps), report schema | `tests/test_spark_bench.sh` (54 assertions) | PASS |
| E2 | e2e | Report engine parses profile peak, ffprobe streams, AV sync, PSNR/SSIM and fails honestly when a metric is missing | `tests/test_spark_bench_report.py` (14 tests) | PASS |
| E3 | e2e | Unified benchmark 1344x768x124 audio MP4 on Mac | not run | BLOCKED |
| E4 | e2e | Quality and A/V sync at the benchmark geometry | not run | BLOCKED |
| R1 | all | Mac end-to-end speedup of any Spark lever | no Mac timing exists | BLOCKED |

---

## 4. Verification log (merged tree, this host)

Host: Ubuntu 24.04 proot on Android, aarch64, GCC 13.3.0, Python 3.12.15,
FFmpeg 6.1.1. No CUDA, no Metal.

| Command | Result |
| --- | --- |
| `make CC=gcc spark-oracle` | `spark_window_oracle: 1350 checks, 0 failures` |
| `make -C tests/metal CC=gcc test` | `16 checks, 0 failures` |
| `make -C tests/metal lint` | `all shader checks passed` |
| `make -C tools/spark_quant CC=gcc test` | `4710 checks, 0 failures` |
| `python3 tests/test_r03_memory.py` | `Ran 26 tests ... OK` |
| `python3 tests/test_spark_bench_report.py` | `Ran 14 tests ... OK` |
| `bash tests/test_spark_bench.sh` | `54 passed, 0 failed` |

No-CUDA / portable rule check:

```sh
grep -rIn --exclude-dir=.git --exclude='*.md' -iE 'cuda|nvcc|nvidia|cudnn|torch\.cuda' .
# only tools/r03_memory_calculator.py:10, a docstring stating it contains no CUDA numbers
grep -rIn --exclude-dir=.git -E '^\s*(import|from)\s+(torch|cupy|triton)' tools tests
# no matches
```

Not runnable here, and not claimed: the root `make test` / `make parity`
targets, which need macOS `clang`, Objective-C, Metal frameworks and model
weights. The Spark additions are deliberately separate from that build.

---

## 5. Reconciliation with the original direction

The original direction assumed Spark's three optimisations would stack onto
h3.c for a large Mac speedup. Measured and source-audited facts require a
narrower statement:

1. **Sparse attention is not new in h3.c.** Sol-Attn block-sparse attention
   already exists on many branches (introduced by `7f9d549`; `h3_dit.c:2390-2416`,
   `:3698-3732`, `h3_gpu.m:5062-5140`, `h3_shaders.metal:4654-4860`). Its v1 A/B
   on M5 Max was **3.4x slower** (4.362 s -> 14.774 s) and produced noise. Any
   Spark sparse proposal must be framed as fixing/replacing that path, and the
   first Mac experiment is a correctness A/B, not a speed claim.
2. **KV eviction yields no current speedup.** There is no attention KV cache in
   h3.c on any branch: the DiT re-runs all tokens for every Euler step over a
   bidirectional latent. Eviction would only matter after a chunk-causal AR
   rollout is introduced, which changes model semantics and needs quality
   validation. Memory-wise it is a small win at 124 frames (the 5-chunk window
   covers 25 of 37 latent frames).
3. **RoLA's low-rank branch needs weights the checkpoint does not have.**
   `proj_q`, `proj_k`, `gate_proj` and `gate_bias` are Spark-trained. On the
   native H3 checkpoint only the checkpoint-free block-routing policy is
   portable. This is an asset dependency, not an engineering gap.
4. **Step grids differ, so speedups must never be multiplied.** AnyFlow2 is a
   4-step euler preset (`shift=12/3`, `cfg=1.0`, LoRA folded), Pika Flex is a
   6-step renoise schedule over knots `[1000,750,500,250,100,40,0]`, and Spark's
   chunk sampler uses its own shifted grid with one commit forward per chunk.
   A step reduction measured on one grid does not transfer to another, and
   sparse/reuse/quant factors interact inside each evaluation.

Consequence for the project goal: the Mac speedup is still possible, but it
must come from a measured attention kernel plus a measured step schedule, not
from adding three "independent" multipliers. No number in this round supports a
claim that 60 s is reachable.

---

## 6. Interaction analysis (why the factors do not multiply)

End-to-end time decomposes roughly as

```
T_end = T_load + N_steps * (T_gemm + T_attn(sparse, reuse, tokens)) + T_decode
```

- **Sparse x steps.** The sparse factor applies inside every evaluation, so in
  the ideal case it is independent of the step count. In practice routing
  quality and kernel efficiency depend on the step grid (different sigma
  spacing). The correct estimator is a difference-in-differences term
  `T(A4) - T(A3) - T(A1) + T(A0)` (algo doc §5), not a product of ratios.
- **KV eviction x anything.** In the current engine the time effect is zero and
  the memory effect overlaps with chunking (both shrink KV). In an AR mode
  eviction trades recompute for memory and can *increase* time (-10% to +10%
  ESTIMATE).
- **Reuse x sparse.** Both cut work per step; `--reuse` also degrades velocity
  extrapolation, and the two quality losses compound. h3 already restricts the
  reuse space at 4 steps (steps {0,R,last} only), so the same `--reuse 2` saves
  1 of 4 evaluations but 2 of 6.
- **Chunking x `--core-reuse`.** `core-reuse` counts DiT *forwards*
  (`h3_dit.c:2317`), and chunking multiplies forwards per step, so a nominal
  interval of C means a different saving per step than in a non-chunked run.
- **Token reduction x RoLA.** Both reduce attention work (query rows vs KV
  blocks); their savings overlap. R52 measured attention dropping from ~70% to
  ~30% of denoise with token reduction, which shrinks what sparse attention can
  still win.
- **Quantization x attention.** INT8/TensorOps on h3.c applies to projections
  (and is M5-only); attention stays MPSGraph. Since attention is 70% of the
  arithmetic at this geometry, quantization alone cannot deliver the target.
- **Memory deltas are not additive.** Chunking, KV window and sparse workspace
  all shrink overlapping pools (memory doc §6).

---

## 7. Memory accounting (R03-D, ESTIMATE at 1344x768x124)

Geometry: S = 37,810 rows = 37,296 video + 414 audio + 100 text (the text row
count is prompt-dependent). The Metal study quotes S ~ 37,710 for video+audio;
the two documents agree once text rows are included.

128 GiB Mac, after an 8 GiB OS reserve:

| Scenario | Peak GiB | Headroom GiB |
| --- | ---: | ---: |
| baseline BF16 | 47.22 | 72.78 |
| SSD streaming | 12.64 | 107.36 |
| int8 all weights | 29.19 | 90.81 |
| int8 MLP-only (calibrated) | 36.40 | 83.60 |
| INT4 (no kernel exists) | 21.29 | 98.71 |
| chunking + KV window + sparse | 41.03 | 78.97 |
| best combined INT4 | 13.71 | 106.29 |
| worst workspace risk (x4) | 50.25 | 69.75 |

256 GiB adds 126 GiB of headroom (128 GiB more RAM minus a 2 GiB larger OS
reserve): baseline 198.78 GiB, SSD streaming 233.36, best combined INT4 232.29,
worst workspace risk 195.75.
Full tables: `docs/spark/R03_MEMORY_TABLES_128GB.csv`,
`docs/spark/R03_MEMORY_TABLES_256GB.csv`.

Deltas vs the 47.22 GiB baseline: SSD streaming -34.58 (but h3.c's README
reports 84% slower at 512 square), INT4 -25.93, INT8 all -18.03, chunking
-5.19, + KV window -5.57, + RoLA -6.19, + 25% KV residency -7.58.

The dominant unknown is MPSGraph's SDPA workspace at 37.8k rows. A dense score
matrix would be ~149 GiB in BF16 (~318 GB in FP32) for 56 heads, so the real
implementation must tile; only a Mac `--profile` can say how much workspace it
actually allocates. Until then, peak memory at the benchmark geometry is an
ESTIMATE.

---

## 8. Performance estimates (all ESTIMATE, no Mac timing)

Two independent estimates exist and are reported separately, not averaged:

- **Metal study (R03-B)**, from h3.c's own 2.49 s / 50-block forward anchor at
  512x512x22 = 19.3 TFLOP/s: at S=37,710 one evaluation is ~151 s dense or
  ~59 s with RoLA keeping 12.7% of blocks. A 4-step run is therefore ~603 s
  dense vs ~234 s sparse, excluding VAE/TE/mux.
- **Algorithm study (R03-A)**, from a 1.3x-4x net attention-speedup range:
  denoise 156.6 s -> 125-145 s (6-step, token reduction 2:48) or 217.7 s ->
  175-205 s (40 blocks), i.e. ~190-225 s end-to-end including ~80 s VAE decode.

They differ because they assume different block budgets, token reduction and
sparse-kernel efficiency. Neither reaches 120 s, and neither is a measurement.
The ladder 300 -> 180 -> 120 -> 60 s remains **unverified**.

---

## 9. Open questions

1. How much SDPA workspace does MPSGraph allocate at 37.8k rows on 128 GiB?
2. What is the real RoLA gather/GEMM efficiency on Metal (the v1 Sol-Attn
   kernel was 3.4x slower than dense)?
3. Does RoLA routing quality hold on the AnyFlow2 4-step grid as well as on a
   6-step grid?
4. Will a RoLA-finetuned H3 checkpoint be provided? Without it the low-rank
   branch stays BLOCKED.
5. Is a chunk-causal AR product mode in scope? It changes model semantics and
   needs quality validation against the bidirectional baseline.
6. Is the target M3 Max, M5 Max or both? TensorOps/INT8 paths are M5-only.
7. What is the real prompt text-token count (100 assumed) and its effect on S?
8. Can the broken Sol-Attn v1 kernel be fixed, or should it be replaced?
9. How do thermal state and a coexisting Strata service affect wall time?
10. What is the actual VAE decode share at 124 frames (~80 s is an ESTIMATE)?

---

## 10. Mac verification queue (exact commands)

Run from the merged checkout (`spark/r03/integration`). Never stop or restart
Strata on port 8080; only GET-probe it.

```sh
# 0. Build and sanity check
make -j8
./h3 --info -d "$MODEL"

# 1. Re-run every portable suite on the Mac (must match §4)
make spark-oracle
make -C tests/metal test lint
make -C tools/spark_quant test
python3 tests/test_r03_memory.py
python3 tests/test_spark_bench_report.py
bash tests/test_spark_bench.sh

# 2. Compile the prototype shaders (R03-B §6.4)
mkdir -p build
xcrun -sdk macosx metal -std=metal3.1 -Wall -c shaders/spark/h3_sdpa_paged_rola_bf16.metal -o build/paged.air
xcrun -sdk macosx metal -std=metal3.1 -Wall -c shaders/spark/h3_linear_w4a8_bf16.metal -o build/w4a8.air
xcrun -sdk macosx metallib build/paged.air build/w4a8.air -o build/spark.metallib
# then the pipeline-creation check and the GPU-vs-CPU-reference harness
# (R03-B §6.4; the Mac-side dispatch harness still has to be written)

# 3. Baseline unified benchmark, both presets, 3 runs each
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset anyflow2 --repeat 3 --strata-url http://127.0.0.1:8080/ \
  --outdir bench-out/anyflow2-baseline
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset pika-flex --repeat 3 --strata-url http://127.0.0.1:8080/ \
  --outdir bench-out/pika-flex-baseline

# 4. A/B levers (one factor at a time; see R03_ACCEPTANCE.md §3.4)
tools/spark_bench.sh ... --variant reuse2 --reuse 2
tools/spark_bench.sh ... --variant layers45 --layers 45
tools/spark_bench.sh ... --variant tokenred --token-reduction
# RoLA / eviction / chunking rows: --h3-arg <flag> once the flags exist

# 5. Memory profile at the benchmark canvas (R03-D §8)
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3 --profile -d "$MODEL" \
  -p "$PROMPT" --width 1344 --height 768 --frames 124 --steps 20 \
  -o outputs/r03-memory-baseline.mp4
/usr/bin/time -l ./h3 ... 2>&1 | grep -E "maximum resident|peak memory"

# 6. Quant parity (R03-C §7), one format at a time
make -j && ./h3 --profile -d "$MODEL" -p "$PROMPT" \
  --width 512 --height 512 --frames 22 --steps 20 --layers 50 --reuse 1 \
  -o outputs/quant-parity.mp4
```

Return the `report.json` + logs + MP4 sha256 to the captain using the template
in `docs/spark/R03_MAC_HANDOVER.md` §6.

---

## 11. GitHub branches

Repository: https://github.com/liuxb99/h3.c

| Branch | URL |
| --- | --- |
| `spark/r03/a` | https://github.com/liuxb99/h3.c/tree/spark/r03/a |
| `spark/r03/b` | https://github.com/liuxb99/h3.c/tree/spark/r03/b |
| `spark/r03/c` | https://github.com/liuxb99/h3.c/tree/spark/r03/c |
| `spark/r03/d` | https://github.com/liuxb99/h3.c/tree/spark/r03/d |
| `spark/r03/e` | https://github.com/liuxb99/h3.c/tree/spark/r03/e |
| `spark/r03/integration` | https://github.com/liuxb99/h3.c/tree/spark/r03/integration |

Push commands and fallbacks (git-over-HTTPS hang, SSH, Data API, `git bundle`)
are documented in `docs/spark/R03_MAC_HANDOVER.md` §7.

---

## 12. Deliverable index

| File | Owner | Purpose |
| --- | --- | --- |
| `docs/spark/R03_ALGO_INTEGRATION.md` | algo | Spark anatomy, h3.c hook points, prior-art audit, A/B matrix |
| `tests/test_spark_window.c` | algo | portable policy oracle (1350 checks) |
| `docs/spark/R03_METAL_BACKENDS.md` | metal | backend comparison, workload model, Mac commands |
| `shaders/spark/*.metal` | metal | paged/RoLA SDPA and W4A8 prototypes |
| `tests/metal/` | metal | CPU references, 16-check test, shader lint |
| `docs/spark/R03_QUANT.md` | quant | quantization inventory, formats, kernel design |
| `tools/spark_quant/` | quant | dequant/fused matmul reference and benchmark |
| `tests/test_spark_quant.c` | quant | 4710-check suite |
| `docs/spark/R03_MEMORY.md` + CSVs | memory | unified-memory accounting |
| `tools/r03_memory_calculator.py` | memory | calculator |
| `tests/test_r03_memory.py` | memory | 26 calculator tests |
| `docs/spark/R03_ACCEPTANCE.md` | integration | benchmark contract, compatibility matrix |
| `docs/spark/R03_MAC_HANDOVER.md` | integration | Mac handover package |
| `tools/spark_bench.sh`, `tools/spark_bench_report.py` | integration | benchmark CLI and report engine |
| `tests/test_spark_bench.sh`, `tests/test_spark_bench_report.py` | integration | CLI/report tests |
| `docs/spark/R03_ROUND_REPORT.md` | integration | this report |
