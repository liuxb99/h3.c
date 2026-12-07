#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
for d in .local-r84-control .local-r84-reuse; do
  test "$(cat "$d/engine.exit")" = 0
  cmp "$d/health.before.json" "$d/health.after.json"
  cmp "$d/swap.before.txt" "$d/swap.after.txt"
  echo "[$d]"
  cat "$d/ffprobe.json"
  echo "Packed adapter tile calls: $(wc -l < "$d/adapter-trace.txt")"
  grep -aE 'h3-packed-(token-tile|lora-reuse)|[0-9]+\.[0-9]+ real|maximum resident|peak memory footprint' "$d/engine.log"
  awk '{n=split($2,a,"/");print $1"  "a[n]}' "$d/inputs.SHA256" "$d/outputs.SHA256"
  shasum -a 256 "$d/health.after.json" | awk '{print "Strata read-only health SHA256: "$1}'
done
python3 - <<'PY'
import json
from pathlib import Path
for d in ('.local-r84-control','.local-r84-reuse'):
    q=json.loads(Path(d,'audit.json').read_text())['samples']
    base=max(x['packed_metal_vs_packed_cpu']['rel_l2'] for x in q.values())
    post=max(x['post_adapter_native_vs_packed_cpu']['rel_l2'] for x in q.values())
    count=sum(x['post_adapter_native_vs_packed_cpu']['n'] for x in q.values())
    assert len(q)==12 and count==2304 and base<5e-6 and post==0
    assert all(len({t//192 for t in x['token_rows']})==6 for x in q.values())
    print(f'{d}: 12 operators, all six tiles sampled, packed vs CPU max relative L2={base:.6g}, final BF16 exact={count}/{count}')
PY
