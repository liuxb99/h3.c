#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
for d in .local-r83-token-tile .local-r83-wide-token-tile; do
  test "$(cat "$d/engine.exit")" -eq 0
  cmp "$d/health.before.json" "$d/health.after.json"
  echo "[$d]"
  cat "$d/ffprobe.json"
  awk '{n=split($2,a,"/");print $1"  "a[n]}' "$d/inputs.SHA256" "$d/outputs.SHA256"
  grep -aE 'h3-packed-token-tile|[0-9]+\.[0-9]+ real|maximum resident|peak memory footprint' "$d/engine.log"
  shasum -a 256 "$d/health.before.json" | awk '{print "Strata read-only health SHA256: "$1}'
done
python3 - <<'PY'
import json
from pathlib import Path
for width,name,coverage in ((256,".local-r83-token-tile",3),(448,".local-r83-wide-token-tile",6)):
    a=json.loads(Path(name,"audit.json").read_text())["samples"]
    print(f"{width}: {len(a)} sampled operators, "
          f"{sum(v['post_adapter_native_vs_packed_cpu']['n'] for v in a.values())} values")
    base=max(v["packed_metal_vs_packed_cpu"]["rel_l2"] for v in a.values())
    post=max(v["post_adapter_native_vs_packed_cpu"]["rel_l2"] for v in a.values())
    print(f"max packed base rel L2 {base}, post-adapter rel L2 {post}")
    assert len(a)==12 and base<5e-6 and post<8e-4
    for v in a.values():
        assert len({t//192 for t in v["token_rows"]})==coverage
    print("tile IDs sampled at all 12 operators:",sorted({t//192 for t in next(iter(a.values()))["token_rows"]}))
PY
