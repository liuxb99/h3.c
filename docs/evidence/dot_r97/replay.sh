#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22 H3_R83_OUT="$PWD/.local-r97-attention-trace"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1
export H3_PIKA_TIME_SILU_FP32=1
export H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_PIKA_RAW_HEAD_AUDIT=1
export H3_DUMP_DIR="$H3_R83_OUT-taps"
export H3_DUMP_STEPS=0,5 H3_DUMP_BLOCKS=0,25,49 H3_DUMP_ALL=0
export H3_DUMP_TAPS='b*_q_post_qknorm_rope,b*_k_post_qknorm_rope,b*_v_after_qkv,b*_attention_out'
export H3_DUMP_QUOTA_GB=.5 H3_DUMP_MIN_FREE_GB=50
mkdir "$H3_DUMP_DIR"
bash docs/evidence/dot_r83/replay.sh
python3 docs/evidence/dot_r97/attention_oracle.py "$H3_DUMP_DIR" > "$H3_R83_OUT/attention.json"
H3_R80_OUT="$H3_R83_OUT" bash docs/evidence/dot_r80/audit.sh
