#!/usr/bin/env bash
# Spark R03 unified benchmark runner for MiniMax-H3 on Mac Apple Silicon.
#
# Runs 1344x768 / 124-frame / full-audio-MP4 generation for one preset
# (AnyFlow2 4-step or Pika H3 Flex 6-step), captures end-to-end wall time and
# the --profile peak Metal allocation, then validates the produced MP4 and
# writes a spark-bench/v1 JSON report.
#
# The benchmark itself needs a Mac (Metal).  Everything except the h3 run is
# portable and is covered by tests/test_spark_bench.sh on Linux.
#
# Exit codes: 0 pass, 1 h3 run failed, 2 usage, 3 metric missing/invalid.
set -u

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${SPARK_BENCH_PYTHON:-python3}

PRESET=anyflow2
VARIANT=baseline
STEPS=
WIDTH=1344
HEIGHT=768
FRAMES=124
FPS=24
SEED=42
PROMPT=
PROMPT_FILE=
MODEL_DIR=
OUTDIR=
REPORT=
REFERENCE=
QUALITY_REQUIRED=0
REPEAT=1
DRY_RUN=0
QUIET=0
USE_TIME=1
AV_TOLERANCE=0.041666667
STRATA_URL=
EXPECT_FRAMES=
H3_BIN=${H3:-h3}
FFPROBE_BIN=${FFPROBE:-ffprobe}
FFMPEG_BIN=${FFMPEG:-ffmpeg}
REUSE=
LAYERS=
CORE_REUSE=
TOKEN_REDUCTION=0
EXTRA_H3_ARGS=()

usage() {
    cat <<'EOF'
Usage: spark_bench.sh --model-dir DIR (--prompt TEXT | --prompt-file FILE) [options]

Unified benchmark: 1344x768 canvas, 124 frames, full audio MP4, end-to-end
wall time and --profile peak Metal memory, then MP4/AV-sync validation.

Required:
  -d, --model-dir DIR        MiniMax-H3 model directory
  -p, --prompt TEXT          Prompt text
      --prompt-file FILE     Read the prompt from FILE instead

Benchmark selection:
      --preset NAME          anyflow2 (4-step) | pika-flex (6-step)
                             default: anyflow2
      --steps N              Override the preset step count
      --variant NAME         Free label recorded in the report (A/B runs)
      --width N              Canvas width  (default 1344)
      --height N             Canvas height (default 768)
      --frames N             Frames        (default 124; must be 5+17n)
      --seed N               Seed          (default 42)
      --repeat N             Run the benchmark N times (default 1)

h3 engine knobs (passed through):
      --reuse N              h3 --reuse
      --layers N             h3 --layers
      --core-reuse N         h3 --core-reuse
      --token-reduction      h3 --token-reduction
      --h3-arg ARG           Repeatable raw h3 argument (e.g. --h3-arg=--ssd-streaming)

Output and validation:
  -o, --outdir DIR           Run directory (default bench-out/<stamp>-<preset>-<variant>)
      --report PATH          Report JSON (default <outdir>/report.json)
      --reference MP4        Reference MP4 for PSNR/SSIM quality metrics
      --require-quality      Fail when quality cannot be measured
      --av-tolerance SEC     AV sync tolerance (default 1/24 s)
      --expect-frames N      Override the expected decoded frame count
      --strata-url URL       Probe (never control) a coexisting Strata service
      --h3 PATH              h3 binary (default $H3 or "h3")
      --ffprobe PATH         ffprobe binary (default $FFPROBE or "ffprobe")
      --ffmpeg PATH          ffmpeg binary (default $FFMPEG or "ffmpeg")
      --no-time              Do not wrap h3 in /usr/bin/time (peak RSS skipped)
      --dry-run              Print the h3 command and exit
      --list-presets         Print known presets and exit
  -q, --quiet
  -h, --help
EOF
}

die() {
    printf 'spark_bench: %s\n' "$*" >&2
    exit 2
}

note() {
    if [ "$QUIET" -eq 0 ]; then printf 'spark_bench: %s\n' "$*" >&2; fi
}

require_uint() {
    case "$2" in
        ''|*[!0-9]*) die "invalid $1: '$2' (expected a non-negative integer)" ;;
    esac
}

preset_steps() {
    case "$1" in
        anyflow2) printf '4' ;;
        pika-flex) printf '6' ;;
        *) return 1 ;;
    esac
}

preset_note() {
    case "$1" in
        anyflow2)
            printf '%s' "AnyFlow2 4-step distilled LoRA. h3.c main has no runtime LoRA loader: MODEL_DIR must already contain folded AnyFlow2 weights (tela-mobile scripts/convert_anyflow2.py; h3.c scripts/fold_flex_lora.py)."
            ;;
        pika-flex)
            printf '%s' "Pika H3 Flex 6-step. h3.c main has no native Flex knots/renoise/SelfLift schedule; this run uses h3.c's uniform shifted-sigma (12/3) Euler grid at 6 steps unless --h3-arg supplies a native Flex implementation. Results must be labelled accordingly, never as 'native Flex'."
            ;;
    esac
}

now() {
    "$PYTHON" -c 'import time; print("%.6f" % time.monotonic())'
}

sha256_text() {
    if command -v sha256sum >/dev/null 2>&1; then
        printf '%s' "$1" | sha256sum | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        printf '%s' "$1" | shasum -a 256 | cut -d' ' -f1
    else
        printf 'unavailable'
    fi
}

host_value() {
    "$@" 2>/dev/null | head -1 | tr -d '\r'
}

# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
while [ $# -gt 0 ]; do
    case "$1" in
        -d|--model-dir)     [ $# -ge 2 ] || die "$1 needs a value"; MODEL_DIR=$2; shift 2 ;;
        -p|--prompt)        [ $# -ge 2 ] || die "$1 needs a value"; PROMPT=$2; shift 2 ;;
        --prompt-file)      [ $# -ge 2 ] || die "$1 needs a value"; PROMPT_FILE=$2; shift 2 ;;
        --preset)           [ $# -ge 2 ] || die "$1 needs a value"; PRESET=$2; shift 2 ;;
        --steps)            [ $# -ge 2 ] || die "$1 needs a value"; STEPS=$2; shift 2 ;;
        --variant)          [ $# -ge 2 ] || die "$1 needs a value"; VARIANT=$2; shift 2 ;;
        --width)            [ $# -ge 2 ] || die "$1 needs a value"; WIDTH=$2; shift 2 ;;
        --height)           [ $# -ge 2 ] || die "$1 needs a value"; HEIGHT=$2; shift 2 ;;
        --frames)           [ $# -ge 2 ] || die "$1 needs a value"; FRAMES=$2; shift 2 ;;
        --seed)             [ $# -ge 2 ] || die "$1 needs a value"; SEED=$2; shift 2 ;;
        --repeat)           [ $# -ge 2 ] || die "$1 needs a value"; REPEAT=$2; shift 2 ;;
        --reuse)            [ $# -ge 2 ] || die "$1 needs a value"; REUSE=$2; shift 2 ;;
        --layers)           [ $# -ge 2 ] || die "$1 needs a value"; LAYERS=$2; shift 2 ;;
        --core-reuse)       [ $# -ge 2 ] || die "$1 needs a value"; CORE_REUSE=$2; shift 2 ;;
        --token-reduction)  TOKEN_REDUCTION=1; shift ;;
        --h3-arg)           [ $# -ge 2 ] || die "$1 needs a value"; EXTRA_H3_ARGS+=("$2"); shift 2 ;;
        --h3-arg=*)         EXTRA_H3_ARGS+=("${1#--h3-arg=}"); shift ;;
        -o|--outdir)        [ $# -ge 2 ] || die "$1 needs a value"; OUTDIR=$2; shift 2 ;;
        --report)           [ $# -ge 2 ] || die "$1 needs a value"; REPORT=$2; shift 2 ;;
        --reference)        [ $# -ge 2 ] || die "$1 needs a value"; REFERENCE=$2; shift 2 ;;
        --require-quality)  QUALITY_REQUIRED=1; shift ;;
        --av-tolerance)     [ $# -ge 2 ] || die "$1 needs a value"; AV_TOLERANCE=$2; shift 2 ;;
        --expect-frames)    [ $# -ge 2 ] || die "$1 needs a value"; EXPECT_FRAMES=$2; shift 2 ;;
        --strata-url)       [ $# -ge 2 ] || die "$1 needs a value"; STRATA_URL=$2; shift 2 ;;
        --h3)               [ $# -ge 2 ] || die "$1 needs a value"; H3_BIN=$2; shift 2 ;;
        --ffprobe)          [ $# -ge 2 ] || die "$1 needs a value"; FFPROBE_BIN=$2; shift 2 ;;
        --ffmpeg)           [ $# -ge 2 ] || die "$1 needs a value"; FFMPEG_BIN=$2; shift 2 ;;
        --no-time)          USE_TIME=0; shift ;;
        --dry-run)          DRY_RUN=1; shift ;;
        --list-presets)     printf 'anyflow2\t4-step\npika-flex\t6-step\n'; exit 0 ;;
        -q|--quiet)         QUIET=1; shift ;;
        -h|--help)          usage; exit 0 ;;
        *)                  die "unknown argument '$1' (try --help)" ;;
    esac
done

# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
preset_steps "$PRESET" >/dev/null || die "unknown preset '$PRESET' (anyflow2|pika-flex)"
[ -n "$MODEL_DIR" ] || die "--model-dir is required"
if [ -z "$PROMPT" ] && [ -z "$PROMPT_FILE" ]; then
    die "one of --prompt or --prompt-file is required"
fi
if [ -n "$PROMPT_FILE" ]; then
    [ -r "$PROMPT_FILE" ] || die "cannot read prompt file '$PROMPT_FILE'"
    PROMPT=$(cat "$PROMPT_FILE")
fi
[ -n "$PROMPT" ] || die "prompt is empty"
[ -n "$STEPS" ] || STEPS=$(preset_steps "$PRESET")
require_uint width "$WIDTH"
require_uint height "$HEIGHT"
require_uint frames "$FRAMES"
require_uint seed "$SEED"
require_uint steps "$STEPS"
[ "$WIDTH" -gt 0 ] || die "--width must be > 0"
[ "$HEIGHT" -gt 0 ] || die "--height must be > 0"
[ "$FRAMES" -gt 0 ] || die "--frames must be > 0"
[ "$STEPS" -ge 2 ] || die "--steps must be >= 2 (h3 range)"
[ "$REPEAT" -ge 1 ] 2>/dev/null || die "--repeat must be >= 1"
[ -n "$EXPECT_FRAMES" ] || EXPECT_FRAMES=$FRAMES

command -v "$PYTHON" >/dev/null 2>&1 || die "python3 is required (set SPARK_BENCH_PYTHON)"
if [ "$DRY_RUN" -eq 0 ]; then
    case "$H3_BIN" in
        */*) [ -x "$H3_BIN" ] || die "h3 binary '$H3_BIN' is not executable" ;;
        *)   command -v "$H3_BIN" >/dev/null 2>&1 || die "h3 binary '$H3_BIN' not found in PATH" ;;
    esac
fi

STAMP=$(date +%Y%m%d-%H%M%S)
[ -n "$OUTDIR" ] || OUTDIR="bench-out/${STAMP}-${PRESET}-${VARIANT}"
[ -n "$REPORT" ] || REPORT="$OUTDIR/report.json"

# ---------------------------------------------------------------------------
# Build the h3 command line
# ---------------------------------------------------------------------------
H3_ARGS=( -d "$MODEL_DIR" -p "$PROMPT"
          --width "$WIDTH" --height "$HEIGHT" --frames "$FRAMES"
          --steps "$STEPS" --seed "$SEED" --profile )
[ -n "$REUSE" ] && H3_ARGS+=( --reuse "$REUSE" )
[ -n "$LAYERS" ] && H3_ARGS+=( --layers "$LAYERS" )
[ -n "$CORE_REUSE" ] && H3_ARGS+=( --core-reuse "$CORE_REUSE" )
[ "$TOKEN_REDUCTION" -eq 1 ] && H3_ARGS+=( --token-reduction )
if [ "${#EXTRA_H3_ARGS[@]}" -gt 0 ]; then
    for extra in "${EXTRA_H3_ARGS[@]}"; do
        H3_ARGS+=("$extra")
    done
fi

if [ "$DRY_RUN" -eq 1 ]; then
    printf '%s' "$H3_BIN"
    for arg in "${H3_ARGS[@]}"; do
        printf ' %q' "$arg"
    done
    printf ' -o %q\n' "$OUTDIR/run-0.mp4"
    exit 0
fi

mkdir -p "$OUTDIR"
OUTDIR=$(cd "$OUTDIR" && pwd)
[ -n "$REPORT" ] || REPORT="$OUTDIR/report.json"
case "$REPORT" in
    /*) ;;
    *) REPORT="$PWD/$REPORT" ;;
esac

# ---------------------------------------------------------------------------
# Host capture
# ---------------------------------------------------------------------------
HOST_UNAME=$(host_value uname -srm)
HOST_NODE=$(host_value hostname)
HOST_PRODUCT=
HOST_CHIP=
case "$(uname -s)" in
    Darwin)
        HOST_PRODUCT="macOS $(host_value sw_vers -productVersion)"
        HOST_CHIP=$(host_value sysctl -n machdep.cpu.brand_string)
        ;;
    *)
        HOST_PRODUCT=$(host_value uname -sr)
        HOST_CHIP=$(host_value uname -m)
        ;;
esac
SWAP_BEFORE=
SWAP_AFTER=
if [ "$(uname -s)" = Darwin ]; then
    SWAP_BEFORE=$(host_value sysctl -n vm.swapusage)
fi

probe_strata() {
    [ -n "$STRATA_URL" ] || return 0
    if command -v curl >/dev/null 2>&1; then
        curl -sS -o /dev/null -w '%{http_code} %{time_total}' --max-time 5 \
            "$STRATA_URL" 2>&1 || true
    else
        printf 'curl-unavailable'
    fi
}
STRATA_BEFORE=$(probe_strata)

TIME_BIN=
TIME_FLAG=
if [ "$USE_TIME" -eq 1 ] && [ -x /usr/bin/time ]; then
    TIME_BIN=/usr/bin/time
    case "$(uname -s)" in
        Darwin) TIME_FLAG=-l ;;
        *)      TIME_FLAG=-v ;;
    esac
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
# NUL-separated so prompts containing newlines or tabs survive verbatim.
: > "$OUTDIR/h3-argv.nul"
for arg in "${H3_ARGS[@]}"; do printf '%s\0' "$arg" >> "$OUTDIR/h3-argv.nul"; done

: > "$OUTDIR/runs.tsv"
RUNS_DONE=0
RUNS_REQUESTED=$REPEAT
INDEX=0
while [ "$INDEX" -lt "$REPEAT" ]; do
    RUN_MP4="$OUTDIR/run-$INDEX.mp4"
    ARGS_THIS_RUN=("${H3_ARGS[@]}" -o "$RUN_MP4")
    STDERR_LOG="$OUTDIR/run-$INDEX.stderr.log"
    STDOUT_LOG="$OUTDIR/run-$INDEX.stdout.log"
    note "run $((INDEX + 1))/$REPEAT: $H3_BIN ... -o $RUN_MP4"
    START=$(now)
    if [ -n "$TIME_BIN" ]; then
        "$TIME_BIN" "$TIME_FLAG" "$H3_BIN" "${ARGS_THIS_RUN[@]}" \
            >"$STDOUT_LOG" 2>"$STDERR_LOG"
        STATUS=$?
    else
        "$H3_BIN" "${ARGS_THIS_RUN[@]}" >"$STDOUT_LOG" 2>"$STDERR_LOG"
        STATUS=$?
    fi
    END=$(now)
    WALL=$("$PYTHON" -c "print('%.6f' % ($END - $START))")
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$INDEX" "$STATUS" "$WALL" "$RUN_MP4" "$STDERR_LOG" "" \
        >> "$OUTDIR/runs.tsv"
    if [ "$STATUS" -eq 0 ]; then
        RUNS_DONE=$((RUNS_DONE + 1))
    else
        note "run $INDEX failed with exit $STATUS; stopping"
        break
    fi
    INDEX=$((INDEX + 1))
done

if [ "$(uname -s)" = Darwin ]; then
    SWAP_AFTER=$(host_value sysctl -n vm.swapusage)
fi
STRATA_AFTER=$(probe_strata)

# ---------------------------------------------------------------------------
# Capture for the report engine
# ---------------------------------------------------------------------------
{
    printf 'HOST_UNAME=%s\n' "$HOST_UNAME"
    printf 'HOST_NODE=%s\n' "$HOST_NODE"
    printf 'HOST_PRODUCT=%s\n' "$HOST_PRODUCT"
    printf 'HOST_CHIP=%s\n' "$HOST_CHIP"
    printf 'BENCH_PRESET=%s\n' "$PRESET"
    printf 'BENCH_VARIANT=%s\n' "$VARIANT"
    printf 'BENCH_STEPS=%s\n' "$STEPS"
    printf 'BENCH_WIDTH=%s\n' "$WIDTH"
    printf 'BENCH_HEIGHT=%s\n' "$HEIGHT"
    printf 'BENCH_FRAMES=%s\n' "$FRAMES"
    printf 'BENCH_FPS=%s\n' "$FPS"
    printf 'BENCH_SEED=%s\n' "$SEED"
    printf 'BENCH_MODEL_DIR=%s\n' "$MODEL_DIR"
    printf 'BENCH_PROMPT_SHA256=%s\n' "$(sha256_text "$PROMPT")"
    printf 'BENCH_REFERENCE=%s\n' "$REFERENCE"
    printf 'EXPECT_WIDTH=%s\n' "$WIDTH"
    printf 'EXPECT_HEIGHT=%s\n' "$HEIGHT"
    printf 'EXPECT_FRAMES=%s\n' "$EXPECT_FRAMES"
    printf 'EXPECT_FPS=%s\n' "$FPS"
    printf 'AV_TOLERANCE=%s\n' "$AV_TOLERANCE"
    printf 'QUALITY_REQUIRED=%s\n' "$QUALITY_REQUIRED"
    printf 'RUNS_REQUESTED=%s\n' "$RUNS_REQUESTED"
    printf 'RUNS_COMPLETED=%s\n' "$RUNS_DONE"
    printf 'SWAP_BEFORE=%s\n' "$SWAP_BEFORE"
    printf 'SWAP_AFTER=%s\n' "$SWAP_AFTER"
    printf 'STRATA_BEFORE=%s\n' "$STRATA_BEFORE"
    printf 'STRATA_AFTER=%s\n' "$STRATA_AFTER"
    printf 'BENCH_NOTE=%s\n' "$(preset_note "$PRESET")"
} > "$OUTDIR/capture.env"

"$PYTHON" "$SCRIPT_DIR/spark_bench_report.py" \
    --capture-dir "$OUTDIR" \
    --report "$REPORT" \
    --ffprobe "$FFPROBE_BIN" \
    --ffmpeg "$FFMPEG_BIN"
exit $?
