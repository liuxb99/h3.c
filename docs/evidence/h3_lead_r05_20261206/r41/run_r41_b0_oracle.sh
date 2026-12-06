#!/bin/bash
# R41-B0: oracle (sd-cli) instrumented run at the r02 contract — its OWN init
# and OWN bf16-TE cond. Captures refined_text (the oracle cond tensor) so the
# engine can replay the EXACT same conditioning, plus per-step velocity taps.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/r41
D=/Volumes/SSD2T/tmp/h3_r41_oracle_b0
rm -rf "$D"; mkdir -p "$D"
date +%s > "$EV/t_b0_start.txt"
sysctl vm.swapusage > "$EV/swap_b0_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_b0_before.json"
( while :; do echo "$(date +%H:%M:%S) swap=$(sysctl -n vm.swapusage) strata=$(curl -s -m 2 http://127.0.0.1:8080/health | head -c 60)"; sleep 60; done ) > "$EV/b0_monitor.log" 2>&1 &
MON=$!
SD_TENSOR_DUMP_DIR="$D" \
/usr/bin/time -l /Users/cyliu99/tools/stable-diffusion.cpp/build/bin/sd-cli -M vid_gen \
  --diffusion-model /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --vae /Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/vae/minimax_h3_video_vae_fp16.safetensors \
  --llm /Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
  --cfg-scale 1.0 --steps 2 --seed 42 --rng cpu -W 256 -H 256 --video-frames 25 --fps 24 \
  -v -o "$EV/b0_oracle.mp4" \
  > "$EV/b0_stdout.log" 2> "$EV/b0_stderr.log"
RC=$?
kill $MON 2>/dev/null
echo "B0_EXIT=$RC" | tee "$EV/b0_exit.txt"
date +%s > "$EV/t_b0_end.txt"
sysctl vm.swapusage > "$EV/swap_b0_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_b0_after.json"
ls "$D" | head -20
echo "B0_DONE rc=$RC"
