# R03 Mac handover package

Owner: integration (R03-E1). Written 2026-12-10 on the Linux/Android host.
Target: a Mac operator (Mac Hermes / DirectWork) running the unified benchmark on
Apple Silicon (`mac-studio`, M5 Max 128GB class).

This package exists because the Mac SSH host rejected this session's
authentication (`All configured authentication methods failed`). Nothing in R03
may be called `PASS` until a Mac operator returns the artifacts described here.

Read `docs/spark/R03_ACCEPTANCE.md` first: it defines the benchmark, the report
schema and the compatibility matrix.

---

## 0. Safety rules (read before running anything)

1. **Never stop, restart, reconfigure or kill the Strata service on port 8080.**
   It serves other Hermes nodes. The benchmark only does an optional GET probe
   (`--strata-url`) and records the response. If you are unsure whether a
   command touches it, do not run it.
2. **Memory guard.** The Mac is shared with Strata (~27 GiB). If swap exceeds
   45 GiB, memory used exceeds 88%, or Strata's API starts failing repeatedly,
   terminate `h3` immediately, keep the logs, and report `FAIL`. Do not reboot
   the machine or kill Strata.
3. Do not `git clean`, `git reset --hard`, or delete another member's worktree.
   The Mac checkout is a shared asset.
4. Do not install or upgrade system packages while Strata is serving. Ask first.
5. Keep every artifact: `run-N.mp4`, `run-N.stderr.log`, `run-N.stdout.log`,
   `capture.env`, `h3-argv.nul`, `runs.tsv`, `report.json`.
6. Report `BLOCKED`/`NOT_TESTED` rather than guessing. A fast wrong number is
   worse than an honest gap.

---

## 1. Repositories, branches, commits

| Repo | Local path on the R03 host | Branch / commit | Role |
| --- | --- | --- | --- |
| h3.c (Mac engine) | `/root/workspace/research/h3.c` | `spark/r03/e` based on `8974cc055ea9` (main) | Benchmark CLI, docs, tests |
| h3.c Pika Flex port | same clone | `feat/mac-pika-flex` @ `8595ee98d596` | Pika Flex design, manifest, LoRA fold |
| Spark source | `/root/workspace/spark-official/SparkDiffusion` | `main` @ `307f03212a86` | Chunk scheduler, KV eviction, RoLA reference |
| tela-mobile | `/root/workspace/tela-mobile` | `a9013ce8d6d1` | AnyFlow2 presets and converter |

GitHub remotes:

- `https://github.com/liuxb99/h3.c`
- `https://github.com/liuxb99/tela-mobile`
- `https://github.com/AlibabaResearch/SparkDiffusion`

The Mac operator should check out `spark/r03/e` (or apply the delivered patch)
and, for Pika Flex reference material, inspect `feat/mac-pika-flex` read-only:
`git show origin/feat/mac-pika-flex:recipes/pika_flex_ref2va_manifest.json`.

---

## 2. Model path assumptions

- `h3` takes the model directory with `-d/--model-dir`; the benchmark CLI takes
  `--model-dir` and forwards it. No path is hardcoded in the benchmark scripts.
- The directory must be a complete h3.c model layout: transformer weights,
  text encoder, tokenizer, video VAE, audio VAE, processor.
- The Pika Flex work used `/Volumes/SSD2T/models/MiniMax-H3-flex-ref2va`, with
  `Ref2VA/transformer` plus symlinked `text_encoder/`, `tokenizer/`, `vae/`,
  `audio_vae/`, `processor/`. Treat these as operator-owned paths; substitute
  your own.
- **AnyFlow2** needs the AnyFlow2 LoRA folded into the base weights before
  benchmarking (`tela-mobile/scripts/convert_anyflow2.py` converts the NVIDIA
  checkpoint; `h3.c`'s `scripts/fold_flex_lora.py` on `feat/mac-pika-flex`
  folds LoRA into h3.c shards). h3.c main has no runtime LoRA loader.
- **Pika H3 Flex** similarly needs `pika_h3_flex_ref2va` folded. The native Flex
  knots/renoise/SelfLift schedule is **not implemented in h3.c main**; the
  6-step benchmark uses h3's uniform shifted-sigma Euler grid unless a native
  implementation is on the branch. Label results accordingly.
- FFmpeg and FFprobe must be on `PATH` (h3 muxes H.264 + AAC through them; the
  report validates with ffprobe and computes PSNR/SSIM with ffmpeg).

---

## 3. Build

Requirements: macOS with Xcode Command Line Tools (clang, Metal frameworks),
FFmpeg/FFprobe, python3.

```sh
git clone https://github.com/liuxb99/h3.c
cd h3.c
git checkout spark/r03/e        # or apply the delivered patch/bundle
make -j8                       # builds ./h3 and libh3.a
./h3 --help
```

Sanity checks before any benchmark:

```sh
./h3 --info -d "$MODEL_DIR"     # device + model layout, no weight mapping
chmod +x tools/spark_bench.sh tools/spark_bench_report.py tests/test_spark_bench.sh
python3 tests/test_spark_bench_report.py     # portable report-engine tests
tests/test_spark_bench.sh                    # portable CLI tests (fake h3)
```

`tests/test_spark_bench.sh` uses a fake `h3` and real synthetic MP4s, so it must
pass on the Mac too. It does not run Metal.

---

## 4. Benchmark commands

Smoke run first (smaller canvas/frames; proves the whole chain works before
spending minutes per run):

```sh
export MODEL=h3-flex-ref2va        # your -d directory
export PROMPT="a lighthouse in a storm, cinematic"
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset anyflow2 --width 640 --height 352 --frames 22 --expect-frames 22 \
  --outdir bench-out/smoke
```

Unified benchmark (1344x768, 124 frames, full audio MP4):

```sh
# AnyFlow2 4-step
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset anyflow2 --repeat 3 --outdir bench-out/anyflow2-baseline

# Pika H3 Flex 6-step (same caveat as §2 about native Flex schedule)
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset pika-flex --repeat 3 --outdir bench-out/pika-flex-baseline
```

A/B variants (see R03_ACCEPTANCE.md §3.4 for the full table). One factor at a
time, same prompt, seed and preset:

```sh
# h3 denoiser reuse 2 at 4 steps
tools/spark_bench.sh --model-dir "$MODEL" --prompt "$PROMPT" \
  --preset anyflow2 --variant reuse2 --reuse 2 --repeat 3 \
  --outdir bench-out/anyflow2-reuse2

# layer pruning
tools/spark_bench.sh ... --variant layers45 --layers 45 --repeat 3 ...

# token reduction
tools/spark_bench.sh ... --variant tokenred --token-reduction --repeat 3 ...

# quality gate against a trusted reference render
tools/spark_bench.sh ... --reference ref/anyflow2-ref.mp4 --require-quality

# probe Strata without touching it
tools/spark_bench.sh ... --strata-url http://127.0.0.1:8080/
```

Exit codes: `0` pass, `1` h3 failed, `2` usage, `3` a required metric is
missing or invalid. A non-zero exit means the run is **not** a result.

---

## 5. Expected artifacts

Per run directory (`bench-out/<stamp>-<preset>-<variant>/`):

```
run-0.mp4            generated video+audio
run-0.stderr.log     h3 progress and "h3 profile:" lines
run-0.stdout.log
capture.env          host, preset, steps, swap, Strata probe, notes
h3-argv.nul          exact h3 arguments
runs.tsv             index, exit, wall seconds, output, log
report.json          spark-bench/v1 (see R03_ACCEPTANCE.md §2.3)
```

`report.json` is valid only with the logs and MP4 beside it. The report records
`peak_metal_gib` (from `--profile`), optional `peak_rss_kib` (from
`/usr/bin/time -l`), swap before/after, AV-sync delta, and quality only if a
reference was supplied.

---

## 6. How Mac Hermes / DirectWork reports results back

Send one message per completed benchmark to the R03 captain (`captain`) and
integration (`integration`), using this template. Attach or point to the
artifacts on the Mac; do not paste whole logs.

```text
SPARK R03 RESULT
host:        mac-studio, M5 Max 128GB, macOS <version>
commit:      h3.c spark/r03/e@<sha> (+ any local patch sha256)
preset:      anyflow2 | pika-flex
variant:     baseline | reuse2 | layers45 | <name>
command:     <exact tools/spark_bench.sh line>
report:      <path> sha256=<...>
mp4:         <path> sha256=<...>
wall_s:      median=<...> runs=[...]
peak_metal:  <...> GiB   peak_rss: <...> KiB   swap: before=<...> after=<...>
quality:     psnr=<...> ssim=<...> | NOT_TESTED (no reference)
av_sync:     delta=<...>s tolerance=<...>s -> pass|fail
strata:      probe before=<code time> after=<code time>
verdict:     PASS | FAIL | BLOCKED   (per metric, never overall-only)
notes:       <regressions, thermal state, anything unexpected>
```

Rules for reporting:

- Report every metric you measured, including regressions.
- `PASS` only for metrics backed by the artifacts; otherwise `BLOCKED` or
  `NOT_TESTED`.
- Never quote a combined speedup from multiplied single-lever numbers.
- If a run fails quality or AV sync, report `FAIL` and do not continue with the
  next A/B row until the cause is understood.
- Do not edit `.agent-teams/` state on the host; results are relayed by the
  team messaging tools.

---

## 7. GitHub submission

1. Commit on your branch with a clear message (include the report path and the
   benchmark verdict in the body, never the raw numbers only):
   ```sh
   git add tools/spark_bench.sh tools/spark_bench_report.py \
           tests/test_spark_bench.sh tests/test_spark_bench_report.py \
           docs/spark/R03_ACCEPTANCE.md docs/spark/R03_MAC_HANDOVER.md
   git commit -m "R03-E1: unified benchmark CLI, compatibility matrix, Mac handover"
   ```
2. Push:
   ```sh
   git push -u origin spark/r03/e
   ```
3. Open a pull request into `main` at `https://github.com/liuxb99/h3.c` (or with
   `gh pr create --base main --head spark/r03/e`). In the PR body include:
   what was verified on the non-Mac host, what is `BLOCKED` on Mac, the exact
   benchmark command, and the report schema version.
4. **Known issue:** git-over-HTTPS has hung on this project before (see
   `feat/mac-pika-flex` design §7.5). If `git push` hangs, do not retry forever:
   - Push over SSH (`git remote set-url origin git@github.com:liuxb99/h3.c.git`).
   - Or use the GitHub Data API / `gh api` to create the branch contents and the
     PR (Contents API + Pulls API), as the Pika Flex design notes describe.
   - Or hand the operator a `git bundle`:
     `git bundle create r03-e.bundle spark/r03/e` and transfer it out of band.
5. After pushing, record the remote branch commit sha in the report message so
   the captain can verify what was submitted.

---

## 8. Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `h3 binary not found in PATH` | Pass `--h3 ./h3` or add the build dir to `PATH`. |
| exit 3 with `peak_metal_gib` missing | `--profile` produced no `h3 profile:` lines; check `run-N.stderr.log` and that `H3_PROFILE` was not cleared. |
| exit 3 with `audio_stream` missing | The mux produced no audio; check the audio VAE and FFmpeg/AAC support. |
| AV-sync `fail` | Audio/video durations differ by more than one frame; investigate before treating the run as valid. |
| Quality `error` | Reference resolution/frame count differs from the output; ffmpeg cannot compute PSNR/SSIM across mismatched sizes. |
| Very low memory headroom | Stop other GPU work, use `--ssd-streaming`, and watch the memory guard; do not touch Strata. |
| `core reuse and denoiser reuse cannot be combined` | h3 rejects the combination (h3.c:574). Run them as separate A/B rows. |

---

## 9. What is blocked and what is not

| Item | State |
| --- | --- |
| Benchmark CLI, report schema, tests | delivered and tested on the non-Mac host |
| Compatibility matrix and A/B plan | delivered (source-grounded) |
| Real Metal benchmark, peak memory, quality, AV sync | **BLOCKED** until a Mac operator runs §4 and returns §6 |
| Any speedup claim at 1344x768/124 | **BLOCKED** |
