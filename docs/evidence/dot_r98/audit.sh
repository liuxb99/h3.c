#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="$PWD/.local-r98-refiner-contract"
make -j2 h3_iq1s_row_probe > "$E/probe-build.log" 2>&1
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l python3 docs/evidence/dot_r98/refiner_oracle.py "$E-taps" \
  /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
  '/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors' \
  ./h3_iq1s_row_probe /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  > "$E/refiner.json" 2> "$E/refiner.time"
