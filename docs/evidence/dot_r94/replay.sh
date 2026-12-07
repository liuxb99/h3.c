#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22 H3_R83_OUT="$PWD/.local-r94-time-silu"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1
export H3_PIKA_TIME_SILU_FP32=1
bash docs/evidence/dot_r83/replay.sh
H3_R80_OUT="$H3_R83_OUT" bash docs/evidence/dot_r80/audit.sh
