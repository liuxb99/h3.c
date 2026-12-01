#!/bin/bash
# R08b single-factor RoPE fix verification (2026-12-01):
# identical to AC cell of r07d_fulldump.sh (TM=0 PM=1 CPU_SAMPLER inject run)
# PLUS only one change: --use-reference-rope (spatial_rope_scale 0.5 -> 1.0).
# Selective taps only (rule9): rope tables + block0-s0 ladder around the first
# divergence point. Expected: q/k_post_qknorm_rope match sd.cpp-oracle table
# (emu scale-1.0 emulation) within bf16 rounding; differ from AC exactly by
# the 0.5 h/w angle scaling.
set -u
cd "$(dirname "$0")/../.." || exit 1
EV=docs/evidence/h3_r08_emu_block0_20261201
D=/Volumes/SSD2T/tmp/h3_r02_dumps
DUMP=/Volumes/SSD2T/tmp/h3_r08b_fixrope_ACref
rm -rf "$DUMP"; mkdir -p "$DUMP" "$EV"
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
MP4="$EV/r08b_refrope_AC.mp4"; LOG="$EV/run_r08b_refrope_AC.log"
{
  echo "=== R08b refrope AC(TM=0 PM=1 CPU_SAMPLER=1 +use_reference_rope) instrumented; single factor vs AC ==="
  date '+start %F %H:%M:%S %Z'
  echo "git HEAD: $(git rev-parse HEAD)"
  echo "h3 binary sha256: $(shasum -a 256 ./h3 | cut -d' ' -f1)"
  echo "gguf sha256: $(cat $D/gguf_sha.txt 2>/dev/null || shasum -a 256 "$G" | cut -d' ' -f1)"
  echo "cli: /usr/bin/time -l ./h3 -d MiniMax-H3-h3c-built --use-reference-rope --width 256 --height 256 --frames 25 --steps 2 --seed 42"
  echo "swap at start: $(sysctl -n vm.swapusage)"
} > "$LOG" 2>&1

export H3_GGUF_MODEL="$G" H3_T_SIGMA_MODE=0 H3_PRED_MODE=1
export H3_CPU_SAMPLER=1
export H3_SIGMA_VIDEO_CSV="1.0,0.0118694"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
export H3_DUMP_MIN_FREE_GB=150
export H3_DUMP_DIR="$DUMP" H3_DUMP_ALL=1 HF_HUB_OFFLINE=1
export H3_DUMP_STEPS=0
export H3_DUMP_QUOTA_GB=2
export H3_DUMP_TAPS="b0_layout_positions,b0_rope_cos_table,b0_rope_sin_table,b0_s0_adaln_mod_table,b0_s0_hidden_in,b0_s0_attn_adaln_out,b0_s0_qkv_pre_norm,b0_s0_q_post_qknorm_rope,b0_s0_k_post_qknorm_rope,b0_s0_v_after_qkv,b0_s0_attention_out,b0_s0_out_proj_out,b0_s0_post_attn_hidden,b0_s0_swiglu_out,b0_s0_fc1_out,b0_s0_fc2_out,b0_s0_block_out"
( while :; do
    echo "$(date '+%F %H:%M:%S') | swap: $(sysctl -n vm.swapusage) | mem_free $(memory_pressure -Q | grep -o 'percentage: [0-9]*')" >> "$EV/sampling_r08b_refrope_AC.log"
    sleep 15
  done ) &
SP=$!
trap 'kill $SP 2>/dev/null' EXIT
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --use-reference-rope \
  --prompt "$PROMPT" --width 256 --height 256 --frames 25 --steps 2 --seed 42 \
  -o "$MP4" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
kill $SP 2>/dev/null
{ echo "exit=$rc"; date '+end %F %H:%M:%S'
  echo "swap at end: $(sysctl -n vm.swapusage)"
  grep "maximum resident" "$LOG" | tail -1
  df -m /Volumes/SSD2T | tail -1
} >> "$LOG"
du -sm "$DUMP" | tail -1 >> "$LOG"
exit $rc
