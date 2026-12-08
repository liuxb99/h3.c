#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
d="${1:-$PWD/.local-r106-full}"
test "$(dirname "$d")" = "$PWD"
mkdir "$d"
expected=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 3 http://127.0.0.1:8080/health; }
freepct(){ memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
health > "$d/health.before"
test "$(shasum -a 256 "$d/health.before" | cut -d ' ' -f1)" = "$expected"
test "$(freepct)" -ge 70
! pgrep -x h3
! pgrep -f '^./h3_dot_r105_rect '
sysctl vm.swapusage > "$d/swap.before"
trap 'health > "$d/health.after" || true; sysctl vm.swapusage > "$d/swap.after"' EXIT
make -j2 h3_dot_r105_rect > "$d/build.log" 2>&1
echo RUNNING > "$d/status"
/usr/bin/time -l ./h3_dot_r105_rect full > "$d/measurements.txt" 2>&1 &
p=$!
start=$(date +%s)
while kill -0 "$p" 2>/dev/null; do
  child=$(ps -ax -o pid= -o ppid= -o comm= | awk -v p="$p" '$2==p && $3 ~ /h3_dot_r105_rect$/ {if (!seen++) print $1}')
  rss=0; if [ -n "$child" ]; then rss=$(ps -p "$child" -o rss= | tr -d ' ') || true; fi
  age=$(( $(date +%s)-start )); free=$(freepct)
  h=0; if health > "$d/health.latest" && [[ "$(shasum -a 256 "$d/health.latest" | cut -d ' ' -f1)" == "$expected" ]]; then h=1; fi
  echo "elapsed=$age free=$free rss_kib=${rss:-0} health=$h" >> "$d/guard.log"
  if [[ "$h" != 1 || ${free:-0} -lt 60 || ${rss:-0} -gt 12582912 || "$age" -gt 90 ]]; then
    if [ -n "$child" ]; then kill -TERM "$child" || true; fi
    echo 'GUARD ABORT' > "$d/status"; wait "$p" || true; exit 2
  fi
  sleep 2
done
rc=0; wait "$p" || rc=$?
echo "$rc" > "$d/exit"
if [ "$rc" != 0 ]; then echo 'FAIL OPERATOR' > "$d/status"; exit "$rc"; fi
echo 'FULL SYNTHETIC OPERATOR PASS' > "$d/status"
