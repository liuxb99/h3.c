#!/bin/bash
# R41-A2': engine with the ORACLE's raw cond replayed (exact cond match).
# Dumps x0 (video+audio) and the step-0/step-1 raw model output.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/r41
D=/Volumes/SSD2T/tmp/h3_r41_engine_a2
rm -rf "$D"; mkdir -p "$D"
date +%s > "$EV/t_a2_start.txt"
sysctl vm.swapusage > "$EV/swap_a2_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_a2_before.json"
H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 \
H3_CPU_SAMPLER=1 H3_DUMP_ALL=1 H3_REFINE_SUBTAP=1 H3_ZERO_AUDIO=1 \
H3_DUMP_DIR="$D" \
H3_DUMP_TAPS="s0_model_raw_f32,b0_s0_hidden_in,b0_s0_row_map,b0_s0_attn_adaln_out,b0_s0_qkv_w,b0_s0_q_norm_w,b0_s0_norm1_w,b0_s0_rope_cos_bf16,b0_s0_rope_sin_bf16,b0_s0_adaln_mod_table" \
H3_DUMP_QUOTA_GB=4 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --cond-file "$EV/oracle_raw_cond.cond" \
  --width 256 --height 256 --frames 25 --steps 2 --seed 42 --use-reference-rope \
  -o "$EV/a2_engine.mp4" \
  > "$EV/a2_stdout.log" 2> "$EV/a2_stderr.log"
RC=$?
echo "A2_EXIT=$RC" | tee "$EV/a2_exit.txt"
date +%s > "$EV/t_a2_end.txt"
sysctl vm.swapusage > "$EV/swap_a2_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_a2_after.json"
ls "$D"
echo "A2_DONE rc=$RC"
