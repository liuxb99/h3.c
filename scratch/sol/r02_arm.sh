#!/bin/bash
# R02 h3 arm runner (attribution pair).  usage: r02_arm.sh <gguf|mainline>
# Identical prompt/seed/res/frames/steps/dump taps; ONLY H3_GGUF_MODEL differs.
# Same seed => identical initial latents + conditioning => per-tap diffs isolate
# the weight-backend numerics (GGUF IQ1_S vs BF16 mainline) from everything else.
set -u
cd "$(dirname "$0")/../.." || exit 1
ARM="${1:?usage: r02_arm.sh gguf|mainline}"
EV=docs/evidence/h3_r02_20261129
mkdir -p "$EV"
DUMP=/Volumes/SSD2T/tmp/h3_r02_dumps/taps_$ARM
rm -rf "$DUMP"; mkdir -p "$DUMP"
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
GGUF_SHA=76f1d0bcc9052978489814004b0aaefd1a60fc8b7b8223029749085915b2946f
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
MP4="$EV/r02_${ARM}_seed42.mp4"
LOG="$EV/run_${ARM}.log"
SAMP="$EV/sampling_${ARM}.log"
SHADER_RESOLVED=$(python3 -c 'import os;print(os.path.realpath("/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/transformer/h3_shaders.metal"))')
{
  echo "=== R02 arm=$ARM (instrumented dump run; timings NOT a bench number) ==="
  date '+start %F %H:%M:%S %Z'
  echo "git HEAD: $(git rev-parse HEAD)"
  echo "h3 binary sha256: $(shasum -a 256 ./h3 | cut -d' ' -f1)"
  echo "shader (model-dir resolved path $SHADER_RESOLVED) sha256: $(shasum -a 256 "$SHADER_RESOLVED" | cut -d' ' -f1)"
  echo "gguf sha256: $GGUF_SHA"
  echo "cli: ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built --prompt \"$PROMPT\" --width 256 --height 256 --frames 25 --steps 2 --seed 42 -o $MP4"
  if [ "$ARM" = gguf ]; then echo "env: H3_GGUF_MODEL=$G"; else echo "env: H3_GGUF_MODEL unset (mainline BF16 reference arm)"; fi
  echo "taps: H3_DUMP_DIR=$DUMP H3_DUMP_ALL=1  (latents+velocity+all block taps, both steps)"
  echo "swap at start: $(sysctl -n vm.swapusage)"
  echo "mem_free at start: $(memory_pressure -Q | grep -o 'percentage: [0-9]*')"
} > "$LOG" 2>&1

( while :; do
    ts=$(date '+%F %H:%M:%S')
    sw=$(sysctl -n vm.swapusage)
    mp=$(memory_pressure -Q | grep -o 'percentage: [0-9]*')
    rss=$(ps -axo rss,comm | awk '/\/h3$/{print $1; exit}')
    echo "$ts | swap: $sw | mem_free $mp | h3_rss_kb=${rss:-0}" >> "$SAMP"
    sleep 10
  done ) &
SAMP_PID=$!
trap 'kill $SAMP_PID 2>/dev/null' EXIT

if [ "$ARM" = gguf ]; then export H3_GGUF_MODEL="$G"; fi
export H3_DUMP_DIR="$DUMP" H3_DUMP_ALL=1 HF_HUB_OFFLINE=1
./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --prompt "$PROMPT" --width 256 --height 256 --frames 25 --steps 2 --seed 42 \
  -o "$MP4" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
{ echo "exit=$rc"; date '+end %F %H:%M:%S'
  echo "swap at end: $(sysctl -n vm.swapusage)"
  df -m /Volumes/SSD2T | tail -1
} >> "$LOG"
exit $rc
