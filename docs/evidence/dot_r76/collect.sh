#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
for d in .local-r76-keyframe-posterior .local-r76-keyframe-sampled; do
  echo "[$d]"
  test "$(cat "$d/engine.exit")" -eq 0
  cat "$d/ffprobe.json"
  awk '{n=split($2,a,"/");print $1"  "a[n]}' "$d/inputs.SHA256" "$d/outputs.SHA256"
  grep -aE 'h3-keyframe-posterior|[0-9]+\.[0-9]+ real|maximum resident|peak memory footprint' "$d/engine.log"
  cmp "$d/health.before.json" "$d/health.after.json"
  shasum -a 256 "$d/health.before.json" | awk '{print "Strata read-only health SHA256: "$1}'
  awk '/free=/ {split($2,f,"="); if (!min || min>f[2]+0) min=f[2]+0; split($4,k,"="); if(k[2]+0>mx) mx=k[2]+0; ++n} END {print "guard_samples="n" min_free_percent="min" max_sampled_rss_kib="mx}' "$d/resource.log"
done
grep -aE 'h3-keyframe-posterior|posterior PASS|[0-9]+\.[0-9]+ real|maximum resident|peak memory footprint' .local-r76-posterior-check/check.log
cmp .local-r76-posterior-check/health.before .local-r76-posterior-check/health.after
