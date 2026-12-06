#!/bin/bash
# R41-A2: engine instrumented run at the r02 oracle contract.
# 256x256, frames 25 (aligns 39f -> latent 16x16x12), 2 steps, seed 42,
# English bridge prompt, DEFAULT sigma grid (knots off, matching r02 oracle),
# f16-TE layer-50 cond (A1), CPU sampler ladder taps.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/r41
D=/Volumes/SSD2T/tmp/h3_r41_engine
rm -rf "$D"; mkdir -p "$D"
date +%s > "$EV/t_a2_start.txt"
sysctl vm.swapusage > "$EV/swap_a2_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_a2_before.json"
H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 \
H3_CPU_SAMPLER=1 \
H3_DUMP_DIR="$D" \
H3_DUMP_TAPS="s0_model_raw_f32,s1_model_raw_f32,s0_pred_f32,s1_pred_f32,s0_video_latent_f32,s1_video_latent_f32" \
H3_DUMP_QUOTA_GB=8 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --cond-file "$EV/f16_l50_cond.cond" \
  --width 256 --height 256 --frames 25 --steps 2 --seed 42 \
  -o "$EV/a2_engine.mp4" \
  > "$EV/a2_stdout.log" 2> "$EV/a2_stderr.log"
echo "A2_EXIT=$?" | tee "$EV/a2_exit.txt"
date +%s > "$EV/t_a2_end.txt"
sysctl vm.swapusage > "$EV/swap_a2_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_a2_after.json"
ls -la "$D" | head -20
echo "A2_DONE"
