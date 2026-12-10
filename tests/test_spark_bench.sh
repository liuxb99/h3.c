#!/usr/bin/env bash
# End-to-end tests for tools/spark_bench.sh on a non-Mac host.
#
# The Metal h3 run is replaced by a fake h3 executable; everything else is
# real: argument parsing, capture files, the report schema, ffprobe on a
# synthetic MP4, and ffmpeg PSNR/SSIM.
#
# Requires: bash, python3, ffmpeg, ffprobe.
# Run: tests/test_spark_bench.sh
set -u

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BENCH="$ROOT/tools/spark_bench.sh"
PYTHON=${SPARK_BENCH_PYTHON:-python3}

for tool in ffmpeg ffprobe "$PYTHON"; do
    command -v "$tool" >/dev/null 2>&1 || {
        echo "skip: $tool is not installed" >&2
        exit 0
    }
done

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
PASS=0
FAIL=0

ok() {
    PASS=$((PASS + 1))
    printf 'ok   %s\n' "$1"
}

bad() {
    FAIL=$((FAIL + 1))
    printf 'FAIL %s\n' "$1"
}

expect_eq() { # description expected actual
    if [ "$2" = "$3" ]; then ok "$1"; else bad "$1 (expected '$2', got '$3')"; fi
}

expect_contains() { # description haystack needle
    case "$2" in
        *"$3"*) ok "$1" ;;
        *) bad "$1 (missing '$3' in: $2)" ;;
    esac
}

expect_exit() { # description expected actual
    expect_eq "$1" "$2" "$3"
}

jget() { # report.json dotted.path (numeric parts index lists)
    "$PYTHON" - "$1" "$2" <<'PY'
import json, sys
value = json.load(open(sys.argv[1]))
for part in sys.argv[2].split("."):
    if not part:
        continue
    if isinstance(value, list):
        value = value[int(part)]
    else:
        value = value[part]
print(value)
PY
}

jcontains() { # report.json list.key value
    "$PYTHON" - "$1" "$2" "$3" <<'PY'
import json, sys
report = json.load(open(sys.argv[1]))
items = report
for part in sys.argv[2].split("."):
    items = items[part]
print("yes" if sys.argv[3] in items else "no")
PY
}

# ---------------------------------------------------------------------------
# Synthetic media (320x240, 24 frames @ 24 fps)
# ---------------------------------------------------------------------------
mkdir -p "$TMP/media"
ffmpeg -y -loglevel error -f lavfi -i "testsrc=size=320x240:rate=24:duration=1" \
    -f lavfi -i "sine=frequency=440:sample_rate=32000:duration=1" \
    -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest "$TMP/media/av.mp4"
ffmpeg -y -loglevel error -f lavfi -i "testsrc=size=320x240:rate=24:duration=1" \
    -f lavfi -i "sine=frequency=440:sample_rate=32000:duration=2" \
    -c:v libx264 -pix_fmt yuv420p -c:a aac "$TMP/media/avlong.mp4"
ffmpeg -y -loglevel error -f lavfi -i "testsrc=size=320x240:rate=24:duration=1" \
    -c:v libx264 -pix_fmt yuv420p "$TMP/media/vonly.mp4"

# ---------------------------------------------------------------------------
# Fake h3: records argv, copies a source MP4, prints a profile line
# ---------------------------------------------------------------------------
mkdir -p "$TMP/bin"
cat > "$TMP/bin/h3" <<'FAKE'
#!/bin/sh
out=
prev=
for arg in "$@"; do
    if [ "$prev" = "-o" ]; then out=$arg; fi
    prev=$arg
done
if [ -n "${FAKE_H3_ARGV:-}" ]; then printf '%s\n' "$@" > "$FAKE_H3_ARGV"; fi
if [ -n "${FAKE_H3_SOURCE:-}" ] && [ -n "$out" ]; then
    mkdir -p "$(dirname "$out")"
    cp "$FAKE_H3_SOURCE" "$out"
fi
if [ "${FAKE_H3_PROFILE:-1}" = 1 ]; then
    echo 'h3 profile: Metal context            total          wall=   1.234s encode=  0.100s wait=   0.200s root-gpu=  0.300s peak=  12.345GiB alloc=   1.000GiB submissions=10 direct=1 linear=2 conv=0 attention=3' >&2
fi
exit "${FAKE_H3_EXIT:-0}"
FAKE
chmod +x "$TMP/bin/h3"
FAKE="$TMP/bin/h3"

run_bench() { # writes $TMP/last.err, echoes exit code
    "$BENCH" "$@" >"$TMP/last.out" 2>"$TMP/last.err"
    echo $?
}

# ---------------------------------------------------------------------------
# 1. Argument parsing
# ---------------------------------------------------------------------------
"$BENCH" --help >/dev/null 2>&1
expect_exit "help exits 0" 0 $?

expect_exit "unknown argument exits 2" 2 "$(run_bench --bogus)"
expect_contains "unknown argument message" "$(cat "$TMP/last.err")" "unknown argument"
expect_exit "missing model dir exits 2" 2 "$(run_bench --prompt x)"
expect_exit "missing prompt exits 2" 2 "$(run_bench --model-dir "$TMP/model")"
expect_exit "bad preset exits 2" 2 \
    "$(run_bench --model-dir m --prompt p --preset nope)"
expect_exit "bad width exits 2" 2 \
    "$(run_bench --model-dir m --prompt p --width abc)"
expect_contains "list presets" "$("$BENCH" --list-presets)" "pika-flex"

"$BENCH" --model-dir "$TMP/model" --prompt "a cat" --dry-run >"$TMP/dry.txt" 2>/dev/null
expect_exit "dry run exits 0" 0 $?
DRY=$(cat "$TMP/dry.txt")
expect_contains "dry run canvas width" "$DRY" "--width 1344"
expect_contains "dry run canvas height" "$DRY" "--height 768"
expect_contains "dry run frames" "$DRY" "--frames 124"
expect_contains "dry run anyflow2 steps" "$DRY" "--steps 4"
expect_contains "dry run profile" "$DRY" "--profile"

"$BENCH" --model-dir m --prompt p --preset pika-flex --dry-run 2>/dev/null \
    | grep -q -- "--steps 6"
expect_exit "dry run pika-flex steps" 0 $?

"$BENCH" --model-dir m --prompt p --dry-run --reuse 2 --layers 45 \
    --core-reuse 4 --token-reduction --h3-arg=--ssd-streaming 2>/dev/null \
    >"$TMP/dry2.txt"
DRY2=$(cat "$TMP/dry2.txt")
expect_contains "dry run reuse" "$DRY2" "--reuse 2"
expect_contains "dry run layers" "$DRY2" "--layers 45"
expect_contains "dry run core reuse" "$DRY2" "--core-reuse 4"
expect_contains "dry run token reduction" "$DRY2" "--token-reduction"
expect_contains "dry run h3-arg" "$DRY2" "--ssd-streaming"

# ---------------------------------------------------------------------------
# 2. Valid run: report schema and metrics
# ---------------------------------------------------------------------------
OUT1="$TMP/out1"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" FAKE_H3_ARGV="$TMP/argv1.txt" \
    run_bench --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT1" --no-time --seed 7 --variant baseline)
expect_exit "valid run exits 0" 0 "$CODE"
REPORT1="$OUT1/report.json"
expect_eq "report schema" "spark-bench/v1" "$(jget "$REPORT1" schema)"
expect_eq "report status" "pass" "$(jget "$REPORT1" status)"
expect_eq "preset recorded" "anyflow2" "$(jget "$REPORT1" benchmark.preset)"
expect_eq "steps recorded" "4" "$(jget "$REPORT1" benchmark.steps)"
expect_eq "seed recorded" "7" "$(jget "$REPORT1" benchmark.seed)"
expect_eq "peak Metal memory" "12.345" "$(jget "$REPORT1" summary.peak_metal_gib_max)"
expect_eq "video codec" "h264" "$(jget "$REPORT1" runs.0.output.video.codec)"
expect_eq "video width" "320" "$(jget "$REPORT1" runs.0.output.video.width)"
expect_eq "frame count" "24" "$(jget "$REPORT1" runs.0.output.frame_count)"
expect_eq "av sync" "pass" "$(jget "$REPORT1" runs.0.output.av_sync.status)"
expect_eq "quality not tested without reference" "not_tested" \
    "$(jget "$REPORT1" runs.0.quality.status)"
expect_eq "missing metrics empty" "[]" "$(jget "$REPORT1" missing_metrics)"
expect_eq "h3 argv has profile" "yes" \
    "$(grep -q -- '--profile' "$TMP/argv1.txt" && echo yes || echo no)"
expect_eq "h3 argv has steps 4" "yes" \
    "$(grep -q -A1 -- '--steps' "$TMP/argv1.txt" && grep -q '^4$' "$TMP/argv1.txt" && echo yes || echo no)"

# Pika Flex preset maps to 6 steps.
OUT2="$TMP/out2"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" --preset pika-flex \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT2" --no-time)
expect_exit "pika-flex run exits 0" 0 "$CODE"
expect_eq "pika-flex steps recorded" "6" "$(jget "$OUT2/report.json" benchmark.steps)"

# ---------------------------------------------------------------------------
# 3. Quality with a reference (real ffmpeg PSNR/SSIM)
# ---------------------------------------------------------------------------
OUT3="$TMP/out3"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT3" --no-time \
    --reference "$TMP/media/av.mp4" --require-quality)
expect_exit "quality run exits 0" 0 "$CODE"
expect_eq "quality status" "pass" "$(jget "$OUT3/report.json" runs.0.quality.status)"
expect_eq "identical reference is infinite PSNR" "True" \
    "$(jget "$OUT3/report.json" runs.0.quality.psnr_infinite)"
expect_eq "identical reference SSIM" "1.0" \
    "$(jget "$OUT3/report.json" runs.0.quality.ssim)"

# ---------------------------------------------------------------------------
# 4. A/B repeat: every run is reported
# ---------------------------------------------------------------------------
OUT4="$TMP/out4"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT4" --no-time --repeat 3)
expect_exit "repeat run exits 0" 0 "$CODE"
expect_eq "repeat runs recorded" "3" "$(jget "$OUT4/report.json" summary.runs_requested)"
expect_eq "repeat runs completed" "3" "$(jget "$OUT4/report.json" summary.runs_completed)"

# ---------------------------------------------------------------------------
# 5. Honest failures
# ---------------------------------------------------------------------------
OUT5="$TMP/out5"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" FAKE_H3_PROFILE=0 run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT5" --no-time)
expect_exit "missing profile exits 3" 3 "$CODE"
expect_eq "missing peak is reported" "yes" \
    "$(jcontains "$OUT5/report.json" missing_metrics peak_metal_gib)"
expect_eq "missing profile status" "fail" "$(jget "$OUT5/report.json" status)"

OUT6="$TMP/out6"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" FAKE_H3_EXIT=1 run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT6" --no-time)
expect_exit "h3 failure exits 1" 1 "$CODE"
expect_eq "h3 failure status" "fail" "$(jget "$OUT6/report.json" status)"

OUT7="$TMP/out7"
CODE=$(FAKE_H3_SOURCE="$TMP/media/avlong.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT7" --no-time)
expect_exit "AV sync mismatch exits 3" 3 "$CODE"
expect_eq "AV sync failure recorded" "fail" \
    "$(jget "$OUT7/report.json" runs.0.output.av_sync.status)"

OUT8="$TMP/out8"
CODE=$(FAKE_H3_SOURCE="$TMP/media/vonly.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 24 \
    --h3 "$FAKE" --outdir "$OUT8" --no-time)
expect_exit "missing audio exits 3" 3 "$CODE"
expect_eq "missing audio stream reported" "yes" \
    "$(jcontains "$OUT8/report.json" missing_metrics audio_stream)"

OUT9="$TMP/out9"
CODE=$(FAKE_H3_SOURCE="$TMP/media/av.mp4" run_bench \
    --model-dir "$TMP/model" --prompt "a cat" \
    --width 320 --height 240 --frames 24 --expect-frames 99 \
    --h3 "$FAKE" --outdir "$OUT9" --no-time)
expect_exit "wrong frame count exits 3" 3 "$CODE"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
printf '\n%d passed, %d failed\n' "$PASS" "$FAIL"
[ "$FAIL" -eq 0 ]
