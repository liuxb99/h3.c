#!/bin/bash
# R02 2x2 semantics matrix cell runner (CPU Euler sampler; Metal matmul only
# in DiT forward).  usage: r02_2x2.sh <A|B|C|D>
#   A = H3_T_SIGMA_MODE=0 H3_PRED_MODE=0  (native 1-sigma + velocity)
#   B = H3_T_SIGMA_MODE=1 H3_PRED_MODE=0  (t=sigma        + velocity)
#   C = H3_T_SIGMA_MODE=0 H3_PRED_MODE=1  (native 1-sigma + eps/Euler)
#   D = H3_T_SIGMA_MODE=1 H3_PRED_MODE=1  (t=sigma        + eps/Euler)
set -u
cd "$(dirname "$0")/../.." || exit 1
CELL="${1:?usage: r02_2x2.sh A|B|C|D}"
case "$CELL" in
  A) TM=0; PM=0;; B) TM=1; PM=0;; C) TM=0; PM=1;; D) TM=1; PM=1;;
  *) echo "bad cell"; exit 2;;
esac
EV=docs/evidence/h3_r02_20261129
D=/Volumes/SSD2T/tmp/h3_r02_dumps
DUMP="$D/taps_cell_${CELL}_cpu"
rm -rf "$DUMP"; mkdir -p "$DUMP"
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
MP4="$EV/r02_cell_${CELL}.mp4"; LOG="$EV/run_cell_${CELL}.log"
{
  echo "=== R02 2x2 cell=$CELL T_SIGMA_MODE=$TM PRED_MODE=$PM CPU_SAMPLER=1 (instrumented; timings not a bench number) ==="
  date '+start %F %H:%M:%S %Z'
  echo "git HEAD: $(git rev-parse HEAD)"
  echo "h3 binary sha256: $(shasum -a 256 ./h3 | cut -d' ' -f1)"
  echo "gguf sha256: $(cat $D/gguf_sha.txt 2>/dev/null || shasum -a 256 "$G" | cut -d' ' -f1)"
  echo "cli: /usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built --prompt \"<fixed prompt>\" --width 256 --height 256 --frames 25 --steps 2 --seed 42 -o $MP4"
  echo "env: H3_GGUF_MODEL=$G H3_T_SIGMA_MODE=$TM H3_PRED_MODE=$PM H3_CPU_SAMPLER=1 H3_SIGMA_VIDEO_CSV=1.0,0.0118694 H3_INIT_VIDEO_BIN=$D/inject/h3_video24.raw H3_ZERO_AUDIO=1"
  echo "swap at start: $(sysctl -n vm.swapusage)"
} > "$LOG" 2>&1

export H3_GGUF_MODEL="$G" H3_T_SIGMA_MODE="$TM" H3_PRED_MODE="$PM"
export H3_CPU_SAMPLER=1
export H3_SIGMA_VIDEO_CSV="1.0,0.0118694"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
export H3_DUMP_DIR="$DUMP" H3_DUMP_ALL=1 HF_HUB_OFFLINE=1
( while :; do
    echo "$(date '+%F %H:%M:%S') | swap: $(sysctl -n vm.swapusage) | mem_free $(memory_pressure -Q | grep -o 'percentage: [0-9]*')" >> "$EV/sampling_cell_${CELL}.log"
    sleep 15
  done ) &
SP=$!
trap 'kill $SP 2>/dev/null' EXIT
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --prompt "$PROMPT" --width 256 --height 256 --frames 25 --steps 2 --seed 42 \
  -o "$MP4" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
kill $SP 2>/dev/null
{ echo "exit=$rc"; date '+end %F %H:%M:%S'
  echo "swap at end: $(sysctl -n vm.swapusage)"
  grep -A0 "maximum resident" "$LOG" | tail -1 || grep "maximum resident" "$LOG" | tail -1
  df -m /Volumes/SSD2T | tail -1
} >> "$LOG"
exit $rc
