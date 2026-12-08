#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E=.local-r112-ggml
test -x "$E/probe"; test ! -e "$E/results.txt"
MODEL=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
expected='8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c'
health() { curl -fsS --max-time 3 http://127.0.0.1:8080/health | shasum -a 256 | cut -d ' ' -f1; }
free_now() { memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
test "$(health)" = "$expected"; test "$(free_now)" -ge 75
! pgrep -x h3
! pgrep -x probe
sysctl vm.swapusage > "$E/swap.before.txt"
printf '%s\n' "$(health)" > "$E/health.before.txt"
trap 'health > "$E/health.after.txt"; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
export GGML_METAL_GRAPH_DEBUG=1
/usr/bin/time -l "$E/probe" "$MODEL" > "$E/results.txt" 2> "$E/trace.log" &
timer=$!
t0=$(date +%s)
while kill -0 "$timer" 2>/dev/null; do
 free=$(free_now)
 h=$(health || true)
 child=$(pgrep -P "$timer" -x probe || true)
 rss=0
 if [[ "$child" =~ ^[0-9]+$ ]]; then rss=$(ps -p "$child" -o rss= | tr -d ' '); fi
 printf 'free=%s health=%s rss_kib=%s\n' "$free" "$h" "$rss" >> "$E/resource.log"
 if [[ "$h" != "$expected" ]] || ((free<65 || rss>6291456 || $(date +%s)-t0>90)); then
  if [[ "$child" =~ ^[0-9]+$ ]]; then kill -TERM "$child"; else kill -TERM "$timer"; fi
  wait "$timer" || true
  exit 2
 fi
 sleep 2
done
wait "$timer"
test "$(wc -l < "$E/results.txt")" -eq 4
