# Mac Metal mainline handoff → Mac Hermes

Written 2026-12-10 by the Team Lead (S25 mainline switch). Metal R&D is **no longer the
mainline**; the S25 Ultra native H3 engine is. This document lets a Mac operator (Mac
Hermes / DirectWork) continue the Metal work without re-discovery.

## Repository

- `h3.c` (native Mac H3 engine, `h3-metal`): <https://github.com/liuxb99/h3.c>
- Local source repo on the phone: `/root/workspace/research/h3.c` (`main` = `8974cc0`)
- Production Mac Strata service runs on port 8080 — **never interrupt it**.

## Preserved branches (pushed to origin, 2026-12-10)

| Branch | Tip | R03 deliverable |
| --- | --- | --- |
| `spark/r03/a` | `1e55bdf` | `docs/spark/R03_ALGO_INTEGRATION.md` (446 L) + `tests/test_spark_window.c` (536 L portable policy oracle) |
| `spark/r03/b` | `685975d` | Metal shader prototypes `shaders/spark/h3_sdpa_paged_rola_bf16.metal`, `h3_linear_w4a8_bf16.metal`; reference tests `tests/metal/` (dequant + paged attention) |
| `spark/r03/c` | `81ddb6d` | `tools/spark_quant/` block dequant + fused matmul reference for MXFP8/INT8/INT4/GGUF |
| `spark/r03/d` | `f74e9d0` | `tools/r03_memory_calculator.py` H3 memory budget model |
| `spark/r03/e` | `626fc6e` | `tools/spark_bench.sh` + `tools/spark_bench_report.py` unified benchmark harness |

All five branches descend from `main@8974cc0` ("Clarify SSD streaming memory and speed
tradeoff"), which already contains the original-BF16 SSD-streamed DiT mode. Nothing is
merged into `main`; `main` is unchanged.

Fetch them with:

```sh
git fetch origin
git worktree add ../wt/a origin/spark/r03/a
# ... same for b, c, d, e
```

## What is verified vs. blocked

Verified on the phone (Android aarch64 proot, Adreno 830 device, no CUDA):
portable C/C++ references, the algorithm design doc, the memory model, the benchmark
harness logic, and the quant/dequant reference implementations (CPU).

**Blocked:** no Mac was reachable from the phone session (`mac-studio` SSH auth failed),
so there is **no** Metal compilation, no Metal runtime result, no Apple Silicon
performance number, and no H3 end-to-end Mac generation from these branches. Do not
treat any branch as Mac-validated.

## First commands for the Mac operator

```sh
git clone https://github.com/liuxb99/h3.c && cd h3.c
git fetch origin 'refs/heads/spark/r03/*:refs/remotes/origin/spark/r03/*'
git checkout -b spark/r03/integration main
make -j8
# Unity benchmark contract (the only performance claim that counts):
#   1344x768 canvas, 124 frames, full audio MP4; AnyFlow2 4-step and Pika H3 Flex 6-step separately.
#   Report wall time, peak memory, quality, A/V sync; stage targets 300s -> 180s -> 120s -> 60s.
```

Merge one branch at a time into `spark/r03/integration` and re-run the benchmark after
each merge so regressions are attributable. The R03-A design doc names the intended
integration points in `h3.c`.

## Honesty rules (still binding)

1. Never mark PASS without real Mac-device verification. Android CPU numbers,
   estimates and CUDA-derived numbers are `ESTIMATE` / `NOT_TESTED`.
2. Do not multiply speedups; measure interactions.
3. Do not equate CUDA VRAM peaks with Metal unified-memory needs.
4. Quote commit hashes, file paths and line numbers.
5. Keep Android-only work labelled as such.

## S25 mainline

The new mainline is the S25 Ultra native H3 engine in `tela-mobile`
(<https://github.com/liuxb99/tela-mobile>, branch `android-port`). Metal work continues
only on these branches, under Mac Hermes.
