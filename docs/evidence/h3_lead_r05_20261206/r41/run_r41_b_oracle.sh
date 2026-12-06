#!/bin/bash
# R41-B': oracle rerun with the ENGINE's x0 video injected (audio zeroed).
# Captures step1_velocity_pred under matched x0 + matched cond-source.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/r41
D=/Volumes/SSD2T/tmp/h3_r41_oracle_bprime
rm -rf "$D"; mkdir -p "$D"
date +%s > "$EV/t_bp_start.txt"
sysctl vm.swapusage > "$EV/swap_bp_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_bp_before.json"
( while :; do echo "$(date +%H:%M:%S) swap=$(sysctl -n vm.swapusage) strata=$(curl -s -m 2 http://127.0.0.1:8080/health | head -c 50)"; sleep 90; done ) > "$EV/bp_monitor.log" 2>&1 &
MON=$!
SD_TENSOR_DUMP_DIR="$D" \
SD_INIT_LATENT_FILE=/Volumes/SSD2T/tmp/h3_r41_engine_a2/inj79872_direct.raw \
/Users/cyliu99/tools/stable-diffusion.cpp/build/bin/sd-cli -M vid_gen \
  --diffusion-model /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --vae /Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/vae/minimax_h3_video_vae_fp16.safetensors \
  --llm /Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors \
  -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
  --cfg-scale 1.0 --steps 2 --seed 42 --rng cpu -W 256 -H 256 --video-frames 25 --fps 24 \
  -v -o "$EV/bp_oracle.mp4" \
  > "$EV/bp_stdout.log" 2> "$EV/bp_stderr.log" &
SDPID=$!
# Kill after the step taps land (before the slow VAE crawl), max 40 min.
for i in $(seq 1 80); do
  sleep 30
  if [ -f "$D/step2_velocity_pred_16_16_12_26_1_f32.raw" ]; then
    echo "taps complete at cycle $i" >> "$EV/bp_progress.log"
    break
  fi
  # also break once step1 taps exist (step2 is second eval)
  if [ -f "$D/step1_velocity_pred_16_16_12_26_1_f32.raw" ] && [ $i -gt 4 ]; then
    echo "step1 taps present, waiting one more cycle $i" >> "$EV/bp_progress.log"
    if [ $i -gt 8 ]; then break; fi
  fi
done
kill $SDPID 2>/dev/null; pkill -f "sd-cli -M vid_gen" 2>/dev/null
sleep 2; kill $MON 2>/dev/null
echo "BP_KILLED" | tee "$EV/bp_exit.txt"
date +%s > "$EV/t_bp_end.txt"
sysctl vm.swapusage > "$EV/swap_bp_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_bp_after.json"
ls "$D" | head -20
echo "B_PRIME_DONE"
