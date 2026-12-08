#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test "$#" -eq 1
expected='8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c'
health() { curl -fsS --max-time 3 http://127.0.0.1:8080/health | shasum -a 256 | cut -d ' ' -f1; }
test "$(health)" = "$expected"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 75
! pgrep -x h3
case "$1" in
bench)
  E=.local-r110-bench; mkdir "$E"
  sysctl vm.swapusage > "$E/swap.before.txt"
  make -j3 h3_dot_r110_lora_cache > "$E/build.log" 2>&1
  LORA='/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors'
  /usr/bin/time -l ./h3_dot_r110_lora_cache "$LORA" > "$E/results.txt" 2> "$E/trace.log"
  test "$(health)" = "$expected"
  sysctl vm.swapusage > "$E/swap.after.txt"
  cmp "$E"/swap.{before,after}.txt
  ;;
block)
  export H3_PACKED_LORA_B_CACHE=1
  sed 's/\.local-r108-/\.local-r110-/' docs/evidence/dot_r108/replay.sh | bash -s -- block tiled
  ;;
smoke)
  export H3_PACKED_LORA_B_CACHE=1
  sed 's/\.local-r109-/\.local-r110-/' docs/evidence/dot_r109/replay.sh | bash -s -- both
  ;;
*) exit 2;;
esac
