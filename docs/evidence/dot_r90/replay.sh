#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
case "${1:-}" in
  with|zero) label="$1";;
  *) echo 'usage: replay.sh with|zero' >&2; exit 2;;
esac
export H3_R83_WIDTH=256 H3_R83_FRAMES=22 H3_R83_OUT="$PWD/.local-r90-anchor-$label"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_PACKED_ANCHOR_AB_DIR="$PWD/.local-r90-slices-$label"
mkdir "$H3_PACKED_ANCHOR_AB_DIR"
export H3_PACKED_ANCHOR_ZERO_DIAG=0
if [[ "$label" == zero ]]; then export H3_PACKED_ANCHOR_ZERO_DIAG=1; fi
bash docs/evidence/dot_r83/replay.sh
H3_R80_OUT="$H3_R83_OUT" bash docs/evidence/dot_r80/audit.sh
