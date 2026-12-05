#!/bin/bash
# R06 qkv-rowmap validation (2026-11-30): same cell semantics as r02_2x2.sh
# (CPU Euler sampler, Metal iq1_s DiT) but with the GGUF qkv row-order fix
# (file split q|k|v -> engine per-head interleaved, bind_copy).
# usage: r06_rowmap.sh <A|B>
set -u
cd "$(dirname "$0")/../.." || exit 1
CELL="${1:?usage: r06_rowmap.sh A|B}"
case "$CELL" in
  A) TM=0; PM=0;; B) TM=1; PM=0;;
  AA) TM=0; PM=0;; AB) TM=1; PM=0;; AC) TM=0; PM=1;; AD) TM=1; PM=1;;
  *) echo "bad cell"; exit 2;;
esac
EV=docs/evidence/h3_r06_qkv_rowmap_20261130
D=/Volumes/SSD2T/tmp/h3_r02_dumps
DUMP="$D/algn_full_${CELL}_cpu"
rm -rf "$DUMP"; mkdir -p "$DUMP" "$EV"
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
MP4="$EV/r06_cell_${CELL}.mp4"; LOG="$EV/run_cell_${CELL}.log"
{
  echo "=== R06 qkv-rowmap cell=$CELL T_SIGMA_MODE=$TM PRED_MODE=$PM CPU_SAMPLER=1 (instrumented; timings not a bench number) ==="
  date '+start %F %H:%M:%S %Z'
  echo "git HEAD: $(git rev-parse HEAD)"
  echo "h3 binary sha256: $(shasum -a 256 ./h3 | cut -d' ' -f1)"
  echo "gguf sha256: $(cat $D/gguf_sha.txt 2>/dev/null || shasum -a 256 "$G" | cut -d' ' -f1)"
  echo "qkv layout override: ${H3_GGUF_QKV_LAYOUT:-auto(detect adaln_t_table)}"
  echo "cli: /usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built --prompt \"<fixed prompt>\" --width 256 --height 256 --frames 25 --steps 2 --seed 42 -o $MP4"
  echo "swap at start: $(sysctl -n vm.swapusage)"
} > "$LOG" 2>&1

export H3_GGUF_MODEL="$G" H3_T_SIGMA_MODE="$TM" H3_PRED_MODE="$PM"
export H3_CPU_SAMPLER=1
export H3_SIGMA_VIDEO_CSV="1.0,0.0118694"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
export H3_DUMP_MIN_FREE_GB=52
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
  grep "maximum resident" "$LOG" | tail -1
  df -m /Volumes/SSD2T | tail -1
} >> "$LOG"
exit $rc
