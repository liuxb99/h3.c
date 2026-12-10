# R03 acceptance contract — unified benchmark, compatibility matrix, report schema

Owner: integration (R03-E1). Branch `spark/r03/e`, worktree `/root/workspace/mac-metal/wt/e`.
Base commit `8974cc055ea9` (h3.c main). Written 2026-12-10.

This document is the acceptance contract for Spark R03. A performance number is
accepted only if it was produced by the benchmark described here, on a Mac, with
the report artifacts intact. Anything else is `ESTIMATE` or `NOT_TESTED`.

---

## 1. The unified benchmark (the only performance claim that counts)

One configuration, one command shape, two step schedules:

| Field | Value |
| --- | --- |
| Canvas | 1344 x 768 |
| Frames | 124 (aligned: 124 = 5 + 17*7) |
| FPS / container | 24 fps, MP4 with H.264 video **and** AAC audio |
| Preset A | AnyFlow2, 4 steps |
| Preset B | Pika H3 Flex, 6 steps |
| Metrics | end-to-end wall seconds, peak unified memory, video quality, A/V sync |
| Stage targets | 300 s -> 180 s -> 120 s -> 60 s |

The targets are goals, not results. No stage is "reached" until a Mac run of
this benchmark shows it with the artifacts below.

### 1.1 Metric definitions

| Metric | Definition | Required |
| --- | --- | --- |
| `wall_seconds` | Monotonic clock around the single `h3` process, including model load, TE, DiT, VAE and mux. Excludes the benchmark harness itself. | yes |
| `peak_metal_gib` | Maximum `peak=` value over every `h3 profile:` line emitted by `h3 --profile`. This is Metal-buffer peak, not process RSS. | yes |
| `peak_rss_kib` | `/usr/bin/time -l` maximum resident set size when available (Darwin). Supplementary, not a substitute for Metal peak. | no |
| `video_stream` | ffprobe finds a video stream; codec, width, height, frame count recorded. | yes |
| `audio_stream` | ffprobe finds an audio stream; codec, sample rate, channels, duration recorded. | yes |
| `frame_count` | `nb_frames` when present, else `round(video_duration * fps)`. Must equal 124. | yes |
| `av_sync` | `audio_duration - video_duration`, tolerance 1/24 s (one frame). AAC priming/padding is why the tolerance is one frame, not zero. | yes |
| `quality` | PSNR and SSIM of the output against an operator-supplied reference MP4, computed with ffmpeg. | only with `--require-quality` |

The CLI fails with exit code 3 and lists `missing_metrics` rather than
reporting a partial pass. A benchmark that cannot produce its MP4, its
`--profile` peak or an audio stream is a failed benchmark, not a fast one.

### 1.2 Measurement protocol

1. Same Mac, same macOS, same power mode, no other GPU work except the
   coexisting Strata service (which must be left running, see §5).
2. Record `uname`, chip, macOS version, swap before/after, and the Strata probe.
3. `--repeat 3`, report the median wall time and the maximum peak memory.
   Single runs are `ESTIMATE` for any claim below ~5%.
4. Never compare numbers across different chips, different presets, or different
   `--layers/--reuse/--core-reuse/--token-reduction` settings without saying so.
5. Quality and A/V sync are checked on **every** run, including A/B variants:
   a faster variant that drops frames, audio or sync is invalid.

---

## 2. Benchmark CLI

Delivered on `spark/r03/e`:

| File | Role |
| --- | --- |
| `tools/spark_bench.sh` | Mac runner: argument parsing, preset mapping, h3 invocation, timing, capture files, report invocation |
| `tools/spark_bench_report.py` | Portable report engine: profile parsing, ffprobe normalization, quality metrics, schema validation, exit codes |
| `tests/test_spark_bench_report.py` | Unit tests for the report engine (portable) |
| `tests/test_spark_bench.sh` | End-to-end CLI tests with a fake `h3` and real synthetic MP4s (portable) |

### 2.1 Usage

```sh
# AnyFlow2 4-step
tools/spark_bench.sh \
  --model-dir /Volumes/SSD2T/models/MiniMax-H3-flex-ref2va \
  --prompt "a lighthouse in a storm, cinematic" \
  --preset anyflow2 --repeat 3 --outdir bench-out/anyflow2-baseline

# Pika H3 Flex 6-step
tools/spark_bench.sh \
  --model-dir /Volumes/SSD2T/models/MiniMax-H3-flex-ref2va \
  --prompt "a lighthouse in a storm, cinematic" \
  --preset pika-flex --repeat 3 --outdir bench-out/pika-flex-baseline

# A/B a lever (here: h3 denoiser reuse 2) at the same step count
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset anyflow2 --variant reuse2 --reuse 2 \
  --outdir bench-out/anyflow2-reuse2

# Quality gate against a reference render
tools/spark_bench.sh ... --reference ref/anyflow2-ref.mp4 --require-quality

# Print the exact h3 command without running it
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" --dry-run
```

Preset mapping:

| Preset | h3 `--steps` | Notes |
| --- | --- | --- |
| `anyflow2` | 4 | Requires a model directory with AnyFlow2 LoRA already folded (h3.c main has no runtime LoRA loader). |
| `pika-flex` | 6 | h3.c main has no native Flex knots/renoise/SelfLift schedule; the run uses h3's uniform shifted-sigma Euler grid unless a native implementation is supplied via `--h3-arg`. Must be labelled exactly that way. |

### 2.2 Exit codes

| Code | Meaning |
| --- | --- |
| 0 | every required metric present and valid |
| 1 | at least one `h3` run exited non-zero |
| 2 | usage error (bad argument, missing model dir/prompt, unknown preset) |
| 3 | a required metric is missing or failed validation |

### 2.3 Report schema (`spark-bench/v1`)

Written to `<outdir>/report.json`. Top-level keys:

```json
{
  "schema": "spark-bench/v1",
  "status": "pass|fail",
  "generated_at": "2026-12-10T10:00:00Z",
  "host": {"uname": "...", "node": "...", "product": "macOS ...", "chip": "Apple M..."},
  "benchmark": {"name": "unified-h3", "preset": "anyflow2", "variant": "baseline",
                 "steps": 4, "width": 1344, "height": 768, "frames": 124,
                 "fps": 24, "seed": 42, "model_dir": "...", "prompt_sha256": "...",
                 "h3_argv": ["..."], "notes": ["..."],
                 "swap_before": "...", "swap_after": "...",
                 "strata_probe_before": "200 0.01", "strata_probe_after": "200 0.01"},
  "expect": {"width": 1344, "height": 768, "frames": 124, "fps": 24,
              "av_tolerance_seconds": 0.041666667},
  "quality_required": false,
  "runs": [{
    "index": 0, "exit_code": 0, "wall_seconds": 123.45,
    "peak_metal_gib": 42.5, "peak_rss_kib": null, "profile_phases": ["..."],
    "output": {"path": "...", "sha256": "...", "bytes": 123,
                "video": {"codec": "h264", "width": 1344, "height": 768,
                           "fps": 24.0, "frames": 124, "frames_source": "nb_frames"},
                "audio": {"codec": "aac", "sample_rate": 32000, "channels": 2},
                "av_sync": {"delta_seconds": 0.001, "tolerance_seconds": 0.0417,
                             "status": "pass"}},
    "quality": {"status": "pass|not_tested|error", "psnr_db": 31.2,
                 "psnr_infinite": false, "ssim": 0.95},
    "failures": [], "missing_metrics": [], "warnings": []
  }],
  "summary": {"runs_requested": 3, "runs_completed": 3,
               "wall_seconds_median": 123.45, "peak_metal_gib_max": 42.5},
  "required_metrics": {"wall_seconds": {"status": "present"},
                        "peak_metal_gib": {"status": "present"}, "...": {}},
  "missing_metrics": [], "failures": [], "warnings": []
}
```

Every file the run leaves behind (`run-N.mp4`, `run-N.stderr.log`,
`run-N.stdout.log`, `capture.env`, `h3-argv.nul`, `runs.tsv`, `report.json`)
is evidence and must be kept with the report. `report.json` alone is not
enough to re-derive a number.

### 2.4 What is verified where

| Part | Status on this host (Linux/Android, 2026-12-10) |
| --- | --- |
| Argument parsing, preset mapping, dry run | PASS (`tests/test_spark_bench.sh`) |
| Capture files and report schema | PASS |
| Profile peak parsing, multi-line max, missing-peak failure | PASS |
| Real ffprobe on synthetic MP4 (streams, frames, A/V sync) | PASS |
| Quality PSNR/SSIM against an identical reference | PASS |
| Honest failure: missing profile, h3 exit 1, AV mismatch, missing audio, wrong frame count | PASS |
| The actual 1344x768 / 124-frame Metal run | **BLOCKED** — needs the Mac |

---

## 3. Compatibility matrix

Sources read for this section (commit hashes exact):

- **SparkStreamer / SparkDiffusion** `307f03212a86` (`/root/workspace/spark-official/SparkDiffusion`):
  `sparkstreamer/backends/minimax_h3/{geometry.py,eval_sampler.py,rola_config.py,av_layout.py}`,
  `sparkstreamer/serving/{cache.py,pipeline.py}`.
- **h3.c** `8974cc055ea9` (main, this worktree): `h3_dit.c`, `h3.c`, `main.c`, `h3_host.c`.
- **h3.c Pika Flex port** `8595ee98d596` (`origin/feat/mac-pika-flex`):
  `docs/design/2026-11-25_h3c_Pika_Flex_移植設計.md`, `recipes/pika_flex_ref2va_manifest.json`,
  `scripts/fold_flex_lora.py`.
- **AnyFlow2 presets** `/root/workspace/tela-mobile` `a9013ce8d6d1`:
  `native/presets/anyflow2-{t2va,ref2va}.txt`, `scripts/convert_anyflow2.py`.

### 3.1 The levers and what each one actually changes

| Lever | Where | What it changes | Reduces | Does **not** reduce |
| --- | --- | --- | --- | --- |
| Few-step schedule (4 / 6) | AnyFlow2 preset, Pika Flex manifest | Number of denoise steps `S` | DiT forwards ~linearly (before reuse) | Per-forward cost, VAE/TE decode, mux |
| Spark chunk scheduler | `SparkARChunkEuler` / `SparkARChunkFlowMap`, `commit_forwards_per_chunk=1`, H3 geometry 17 pixel / 5 latent frames per chunk | Turns one long sequence into a chunk-causal loop: ~7 chunk forwards for 124 frames (37 latent frames = 2 prefix + 7*5) | Attention over the *whole* sequence; memory | MLP/FFN work per forward; weight traffic — it *multiplies* forwards |
| KV eviction | `SparkARServingKVCache` / `RawKVWindow`, `history_chunks` (default 5 in `pipeline.py`), paged blocks, evicted `null_block_id` | Caps how many past chunks attend | KV memory and attention cost per forward once history saturates | Query rows, MLP, chunk count |
| RoLA sparse attention | `SparkARRoLaConfig`: `topk_ratio=0.1`, `rank=128`, `block_size=64`, `dense_chunks=1` | Selects top-k KV blocks (+ low-rank path) per query block | Attention work per forward | Everything outside attention; the first `dense_chunks` chunks stay dense |
| h3 `--reuse R` | `h3_dit_reuse_schedule` (h3_dit.c:2540) | Evaluates steps `{0, R, 2R, ...} ∪ {S-1}`, extrapolates the skipped velocities from the last two evaluations | DiT forwards: `S=4,R=2 -> 3`, `S=4,R=3 -> 2`, `S=6,R=2 -> 4`, `S=6,R=3 -> 3` | Per-forward cost; quality is at risk, especially at 4 steps |
| h3 `--core-reuse C` | `core_reuse_interval` (h3_dit.c:2161-2172) | Re-evaluates the full core every `C` **forwards** (counter increments per forward, h3_dit.c:2317), reuses the core residual otherwise | DiT core work | The number of forwards; with chunking the forward count is `chunks * steps`, so the same `C` saves a different fraction than without chunking |
| h3 `--layers L` | `configure_active_blocks` / `configure_gate_ranked_blocks` (h3_dit.c:1181-1235) | Runs `L` of 50 blocks; by default drops the lowest gate-scored blocks (blocks 0, 1 and 49 are protected) | Per-forward block work ~`L/50` | Attention over retained blocks' KV, weights load traffic |
| h3 `--token-reduction` | `configure_token_reduction` (h3_dit.c:378-470) | Pools video target rows by 2 along width in blocks 4..30 (4..40 for the first 10 steps when end < 40) | Attention query rows in the middle stack | KV length, MLP rows outside the range, and it is skipped when the core is not evaluated |
| h3 `--ssd-streaming` | `h3.c` | Streams BF16 layers from SSD | Resident memory | Per-forward weight traffic, which chunking multiplies |
| int8 / row-fc2 | `h3.c`, `h3_dit.c` | Weight bandwidth and matmul format | Per-forward cost | Attention structure |

### 3.2 Interaction rules (why speedups do not multiply)

1. **Overlapping savings.** RoLA, KV eviction and token reduction all act on
   attention. If eviction already cut the KV to 5 chunks, RoLA's `topk_ratio`
   selects from that smaller set; the second lever's marginal gain is smaller
   than its standalone gain. Same for token reduction, which reduces query rows
   while RoLA reduces KV blocks.
2. **Chunking multiplies forwards.** Per-forward levers (`--reuse`,
   `--core-reuse`, `--layers`, RoLA) apply to every chunk forward. Levers that
   reduce forwards (`--reuse`, fewer steps) compete with chunking's extra
   forwards. `--core-reuse C` counts forwards, not steps, so its effective
   interval per step changes with the chunk count.
3. **Few-step schedules shrink the reuse space.** `--reuse` already special-cases
   the last step; at `S=4` there are only 4 steps to work with, so `R=2` saves
   1 evaluation and `R=3` saves 2. At `S=6`, `R=2` saves 2 and `R=3` saves 3.
   The same `R` is a different relative gain, and velocity extrapolation is
   riskier when steps are few and far apart.
4. **`--core-reuse` and `--reuse` are mutually exclusive** (h3.c:574). Never
   report a configuration that sets both; h3 rejects it.
5. **Memory is not additive either.** Chunking + eviction lowers KV, but TE,
   VAE, audio and the DiT weights still peak; SSD streaming trades memory for
   time. Peak unified memory must be measured, never summed from component
   estimates.
6. **Quantization interacts with bandwidth-bound levers.** When the workload
   becomes bandwidth-bound, reducing FLOPs (sparse attention) may not reduce
   time proportionally.

### 3.3 Forbidden claims

- **Never multiply speedups.** `4/6 steps x 10x RoLA x 2x eviction = 13x` is
  forbidden. The only allowed combined claim is a measured combined run.
- Do not present CUDA-derived or Android-CPU numbers as Mac results.
- Do not present `--profile` Metal peak as process RSS or as "RAM needed".
- Do not compare a variant with `--reuse`/`--layers`/`--token-reduction` against
  a baseline without them and call the difference "Spark speedup". Label the
  variant's full flag set.
- Do not claim Pika Flex native semantics unless a native Flex schedule
  implementation is actually in the binary.

### 3.4 A/B experiments that measure the interaction

Every experiment uses the unified benchmark (1344x768, 124 frames, audio MP4),
the same prompt/seed, `--repeat 3`, and must pass the MP4/AV-sync/quality checks.
Define `S_x = T_baseline / T_x` for a lever `x`, and the interaction factor
`I(a,b) = S_ab / (S_a * S_b)`. `I = 1` means independent; `I < 1` means the
savings overlap; `I > 1` means they help each other.

| ID | Factors | Command delta vs baseline | Question answered |
| --- | --- | --- | --- |
| E0 | Baseline 4-step, dense, 50 layers, no reuse | `--preset anyflow2` | Reference time and peak for `S_4` |
| E1 | Step schedule | `--preset pika-flex` | How much does 6 vs 4 steps cost? `S_steps = T_E0 / T_E1` is < 6/4 because fixed costs (TE/VAE/mux) do not scale |
| E2 | RoLA on/off | `--h3-arg <rola flag>` | `S_rola` at 4 steps, and again at 6 steps |
| E3 | KV window | `--h3-arg <history_chunks=N>` for N in {1,3,5,full} | Where per-forward attention cost saturates |
| E4 | Chunking on/off or chunk size | `--h3-arg <chunk flag>` | Forwards vs per-forward cost trade-off |
| E5 | h3 reuse at 4 steps | `--reuse 2`, `--reuse 3` | Real gain and quality at the few-step limit |
| E6 | h3 reuse at 6 steps | `--reuse 2`, `--reuse 3` | Same lever, different schedule |
| E7 | core reuse | `--core-reuse 2/4/6` at 4 and 6 steps | Whether forward-count semantics surprise us under chunking |
| E8 | layers | `--layers 45`, `--layers 40` | Linear-ish block saving and quality cost |
| E9 | token reduction | `--token-reduction`, alone and with RoLA | Whether its saving overlaps RoLA (`I < 1`) |
| E10 | Pairwise interaction | best RoLA config x best eviction config x 4 steps | `I(rola, evict)` from measured times |
| E11 | Full stack | all accepted levers at once, 4 and 6 steps | Only place a combined speedup may be quoted |
| E12 | Quantization | `--h3-arg` int8 on/off at the E0 config | Whether compute savings survive bandwidth limits |
| E13 | Memory | record `peak_metal_gib`, `peak_rss_kib`, swap before/after for E0/E4/E7/E11 | Unified-memory accounting, not a sum of estimates |

Rules for the table: one factor changes per row (except E10/E11); report every
run, including regressions; a variant that fails quality or AV sync is recorded
as `FAIL`, not dropped.

---

## 4. Acceptance checklist (R03-E1)

A Mac operator run is accepted only when all of these are attached:

- [ ] `report.json` with `schema = spark-bench/v1` and `status = pass`
- [ ] `h3-argv.nul` showing the exact flags of the run
- [ ] `run-N.stderr.log` containing the `h3 profile:` lines
- [ ] `run-N.mp4` with its sha256 matching the report
- [ ] AnyFlow2 4-step and Pika Flex 6-step each run at least once
- [ ] A/B rows E0-E9 with medians of 3
- [ ] A statement of which levers are native h3.c, which are Spark ports, and
      which are approximations (e.g. Pika Flex schedule)
- [ ] Explicit `BLOCKED`/`NOT_TESTED` for anything not measured

The current round cannot run the Metal benchmark (the Mac SSH host rejected
this session's authentication), so every performance item above is `BLOCKED`,
and the non-Mac items are `PASS` as listed in §2.4.

---

## 5. Safety and honesty rules

1. Never stop, restart or reconfigure the Mac Strata service on port 8080. The
   benchmark only probes it (`--strata-url`, GET) and records the response.
2. Memory guard (from the Pika Flex port design, `feat/mac-pika-flex`):
   swap > 45 GiB, or memory used > 88%, or repeated Strata API failures means
   terminate `h3` immediately, keep logs and report `FAIL`, not `PASS`.
3. Never mark a metric `PASS` without the artifact that measured it. Use
   `BLOCKED`, `NOT_TESTED` or `ESTIMATE`.
4. Quote exact commit hashes, paths and lines for source claims.
5. Keep Android/Linux-only work clearly labelled.

---

## 6. Status of this deliverable

| Item | Status |
| --- | --- |
| Benchmark CLI (`tools/spark_bench.sh`, `tools/spark_bench_report.py`) | DONE |
| Report schema and honest-failure tests | PASS on this host |
| Compatibility matrix and A/B design | DONE (source-grounded) |
| Mac handover (`docs/spark/R03_MAC_HANDOVER.md`) | DONE |
| Real Metal benchmark, memory, quality, AV sync at 1344x768/124 | **BLOCKED** (Mac authentication failed this session) |
