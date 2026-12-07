#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="${H3_R80_OUT:-$PWD/.local-r80-packed-layer-audit}"
test "$(cat "$E/engine.exit")" -eq 0
make -j2 h3_iq1s_row_probe > "$E/probe-build.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l python3 docs/evidence/dot_r80/audit.py "$E/rows" ./h3_iq1s_row_probe \
 /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
 /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
 '/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors' > "$E/audit.json" 2> "$E/audit.time"
