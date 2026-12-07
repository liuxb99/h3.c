#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
export H3_R83_WIDTH=448 H3_R83_FRAMES=39 H3_R83_OUT="$PWD/.local-r87-f32-39frames"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
bash docs/evidence/dot_r83/replay.sh
H3_R80_OUT="$H3_R83_OUT" bash docs/evidence/dot_r80/audit.sh
