#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
for flag in with zero; do
  d=".local-r90-anchor-$flag"
  bash docs/evidence/dot_r89/collect.sh "$d"
done
a=.local-r90-anchor-with
b=.local-r90-anchor-zero
cmp "$a/inputs.SHA256" "$b/inputs.SHA256"
test "$(grep -ac '^\[h3-packed-anchor-zero\]' "$a/engine.log" || true)" = 0
test "$(grep -ac '^\[h3-packed-anchor-zero\]' "$b/engine.log")" = 1
python3 docs/evidence/dot_r90/compare.py
