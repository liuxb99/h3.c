#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
export H3_R83_WIDTH=448
case "${1:-}" in
  control) export H3_PACKED_LORA_STAGE_REUSE=0 H3_R83_OUT="$PWD/.local-r84-control";;
  reuse) export H3_PACKED_LORA_STAGE_REUSE=1 H3_R83_OUT="$PWD/.local-r84-reuse";;
  *) echo 'usage: replay.sh control|reuse' >&2; exit 2;;
esac
bash docs/evidence/dot_r83/replay.sh
H3_R80_OUT="$H3_R83_OUT" bash docs/evidence/dot_r80/audit.sh
