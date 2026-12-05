#!/bin/bash
# R01: h3.c native GGUF (IQ1_S) end-to-end MP4 — minimal legal spec
# 25 frames x 2 steps, 256x256.  All artifacts land in this directory.
cd "$(dirname "$0")/../../.." || exit 1
EV=docs/evidence/h3_r6_20261129
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
: > "$EV/sampling.log"
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
( while :; do
    ts=$(date '+%F %H:%M:%S')
    busy=$(ioreg -r -c IOAccelerator 2>/dev/null | grep -oE '"GPU Busy" = [0-9]+' | awk '{s+=$4} END {print s+0}')
    sw=$(sysctl -n vm.swapusage)
    mp=$(memory_pressure -Q | grep -o 'percentage: [0-9]*')
    echo "$ts gpu_busy=$busy | swap: $sw | mem_free $mp" >> "$EV/sampling.log"
    sleep 10
  done ) &
SAMP=$!
trap 'kill $SAMP 2>/dev/null' EXIT
{
  echo "=== R01 run header ==="
  date '+start %F %H:%M:%S %Z'
  echo "git HEAD: $(git rev-parse HEAD)"
  echo "h3 binary sha256: $(shasum -a 256 ./h3 | cut -d' ' -f1)"
  echo "shader sha256: $(shasum -a 256 gpu/h3_shaders.metal | cut -d' ' -f1)"
  echo "gguf sha256: $(cat $EV/h3_r6_20261129_gguf_sha.txt 2>/dev/null | cut -d' ' -f1)"
  echo "cli: ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built --prompt \"$PROMPT\" --width 256 --height 256 --frames 25 --steps 2 -o $EV/r01_gguf_256.mp4"
  echo "env: H3_GGUF_MODEL=$G"
  echo "swap at start: $(sysctl -n vm.swapusage)"
} > "$EV/run_log.txt" 2>&1
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
H3_GGUF_MODEL="$G" HF_HUB_OFFLINE=1 \
  ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --prompt "$PROMPT" --width 256 --height 256 --frames 25 --steps 2 \
  -o "$EV/r01_gguf_256.mp4" 2>&1 | tee -a "$EV/run_log.txt"
rc=${PIPESTATUS[0]}
{ echo "exit=$rc"; echo "swap at end: $(sysctl -n vm.swapusage)"; date '+end %F %H:%M:%S'; } >> "$EV/run_log.txt"
exit $rc
