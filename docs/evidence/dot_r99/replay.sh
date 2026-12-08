#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1 H3_PIKA_TIME_SILU_FP32=1 H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_PIKA_RAW_HEAD_AUDIT=1
export H3_DUMP_STEPS=0 H3_DUMP_BLOCKS=0 H3_DUMP_ALL=0
export H3_DUMP_TAPS='step0*,e*' H3_DUMP_QUOTA_GB=.30 H3_DUMP_MIN_FREE_GB=50
for mode in normal neutral; do
  export H3_R83_OUT="$PWD/.local-r99-$mode"
  export H3_DUMP_DIR="$H3_R83_OUT-taps"
  export H3_VISION_AUDIT_DIR="$H3_R83_OUT-vision"
  mkdir "$H3_DUMP_DIR" "$H3_VISION_AUDIT_DIR"
  export H3_FL2VA_NEUTRAL_VISION_DIAG=0
  if [[ "$mode" == neutral ]]; then export H3_FL2VA_NEUTRAL_VISION_DIAG=1; fi
  bash docs/evidence/dot_r83/replay.sh
done
