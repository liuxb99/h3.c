#!/bin/bash
# Summarize the existing run only. Does not start inference, change weights or
# touch the live service; the guard already captured health before/after.
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
D=.local-r100-q4k-once
test -s "$D/status" && test -s "$D/health.after.json"
O=.local-r100-collector
mkdir "$O"
cp "$D/"{health.before.json,health.after.json,resource.log,swap.before.txt,swap.after.txt,status} "$O/"
cmp "$O/health.before.json" "$O/health.after.json"
shasum -a 256 "$O"/health.*.json > "$O/health.SHA256"
grep -aE 'h3-packed-anchor-audit|Q4_K|packed weights resident|qkv layout=| real |maximum resident|peak memory|MPS module' "$D/engine.log" | \
  grep -av 'kernel=h3_mm_gguf_q4_k_f32' > "$O/stages.txt" || true
grep -ac 'kernel=h3_mm_gguf_q4_k_f32' "$D/engine.log" > "$O/native-q4k-dispatch-count.txt" || true
if test -s "$D/matched.mp4" && test -s "$D/engine.exit" && test "$(cat "$D/engine.exit")" = 0; then
  test -s "$D/strip.png"
  sips -Z 1100 -s format jpeg "$D/strip.png" --out "$O/q4k-review.jpg" >/dev/null
  PYTHONDONTWRITEBYTECODE=1 /usr/bin/time -l python3 docs/evidence/dot_r100/compare_ab.py .local-r99-normal "$D" \
    > "$O/paired.json" 2> "$O/paired.time"
  printf 'PRODUCED; compare results and independently inspect Q4K frames\n' > "$O/status"
else
  printf 'NOT PRODUCED; report the run stop from the status and resource logs\n' > "$O/status"
fi
