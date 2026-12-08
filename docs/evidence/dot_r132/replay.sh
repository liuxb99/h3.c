#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
d=.local-r132-projection-holdout
mkdir "$d"
expected=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 2 http://127.0.0.1:8080/health; }
health > "$d/health.before.json"
test "$(shasum -a 256 "$d/health.before.json"|cut -d' ' -f1)" = "$expected"
sysctl vm.swapusage > "$d/swap.before.txt"
trap 'health > "$d/health.after.json" || true; sysctl vm.swapusage > "$d/swap.after.txt"' EXIT
if pgrep -x h3; then exit 2; fi
test "$(memory_pressure -Q|awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 75
PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l python3 docs/evidence/dot_r132/audit.py \
 .local-r131-smoke-locked-2/rows .local-r131-smoke-locked-5/rows ./h3_iq1s_row_probe \
 /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
 /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
 '/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors' > "$d/results.json" 2> "$d/audit.time"
