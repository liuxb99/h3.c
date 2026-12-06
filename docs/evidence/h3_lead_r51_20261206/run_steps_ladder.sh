#!/bin/bash
# R51 Phase A: steps ladder on the frozen R41 baseline.
# 448x256, condA (oracle raw_text replay), seed 42, DEFAULT sigma grid.
# Step counts: 8, 12, 16, 20 (2 and 6 already recorded in R41).
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
for STEPS in 8 12 16 20; do
  TAG="steps_${STEPS}"
  EV=docs/evidence/h3_lead_r51_20261206/$TAG
  mkdir -p "$EV"
  date +%s > "$EV/t_start.txt"
  sysctl vm.swapusage > "$EV/swap_before.txt"
  H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 \
  /usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
    -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
    --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
    --cond-file docs/evidence/h3_lead_r05_20261206/r41/oracle_raw_cond.cond \
    --width 448 --height 256 --frames 22 --steps $STEPS --seed 42 \
    -o "$EV/out.mp4" \
    > "$EV/run_stdout.log" 2> "$EV/run_stderr.log"
  RC=$?
  echo "EXIT=$RC" > "$EV/engine_exit.txt"
  date +%s > "$EV/t_end.txt"
  sysctl vm.swapusage > "$EV/swap_after.txt"
  if [ -s "$EV/out.mp4" ]; then
    ffmpeg -y -v error -i "$EV/out.mp4" -f rawvideo -pix_fmt gray "$EV/allframes.gray" 2>/dev/null
    for n in 0 10 21; do
      ffmpeg -y -v error -i "$EV/out.mp4" -vf "select=eq(n\,$n)" -frames:v 1 "$EV/frame_$n.png" 2>/dev/null
    done
  fi
  echo "LADDER_DONE steps=$STEPS rc=$RC"
done
echo "PHASE_A_LADDER_COMPLETE"
