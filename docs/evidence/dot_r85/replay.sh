#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
Q4='/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-Q4_K.gguf'
SRC='/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json'
LORA='/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors'
E="$PWD/.local-r85-q4-control"
mkdir "$E"
for n in control reuse; do
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l python3 docs/evidence/dot_r85/compare_q4.py \
    ".local-r84-$n/rows" "$Q4" "$SRC" "$LORA" > "$E/$n.json" 2> "$E/$n.time"
done
