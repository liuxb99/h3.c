#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="${1:-$PWD/.local-r105-rect}"
test "$(dirname "$E")" = "$PWD"
mkdir "$E"
expected=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 3 http://127.0.0.1:8080/health; }
freepct(){ memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
health > "$E/health.before.json"
test "$(shasum -a 256 "$E/health.before.json" | cut -d ' ' -f1)" = "$expected"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
make -j2 h3_dot_r105_rect h3 > "$E/build.log" 2>&1
for shape in 16 192; do
  test "$(freepct)" -ge 70
  ! pgrep -x h3
  ! pgrep -f '^./h3_dot_r105_rect '
  /usr/bin/time -l ./h3_dot_r105_rect "$shape" > "$E/q$shape.txt" 2>&1 &
  p=$!
  start=$(date +%s)
  while kill -0 "$p" 2>/dev/null; do
    child=$(ps -ax -o pid= -o ppid= -o comm= | awk -v p="$p" '$2==p && $3 ~ /h3_dot_r105_rect$/ {if (!seen++) print $1}')
    rss=0; if [ -n "$child" ]; then rss=$(ps -p "$child" -o rss= | tr -d ' ') || true; fi
    age=$(( $(date +%s)-start )); free=$(freepct)
    h=0; if health > "$E/health.latest.json" && [[ "$(shasum -a 256 "$E/health.latest.json" | cut -d ' ' -f1)" == "$expected" ]]; then h=1; fi
    echo "q=$shape elapsed=$age free=$free rss_kib=${rss:-0} health=$h" >> "$E/guard.log"
    if [[ "$h" != 1 || ${free:-0} -lt 60 || ${rss:-0} -gt 15728640 || "$age" -gt 100 ]]; then
      if [ -n "$child" ]; then kill -TERM "$child" || true; fi
      echo 'GUARD ABORT' > "$E/status"; wait "$p" || true; exit 2
    fi
    sleep 2
  done
  rc=0; wait "$p" || rc=$?
  echo "$rc" > "$E/q$shape.exit"
  if [ "$rc" != 0 ]; then echo "OPERATOR RUN FAIL q=$shape" > "$E/status"; exit "$rc"; fi
done
echo 'RECT OPERATOR PASS' > "$E/status"
bash docs/evidence/dot_r104/replay.sh "${E}-iq1s"
echo 'OPERATOR AND SMOKE PRODUCED' > "$E/status"
