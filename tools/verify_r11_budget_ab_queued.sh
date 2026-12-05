#!/bin/bash
# R11 T-A/T-B A/B peak-memory validation (640x352x17, steps=1, seed 42).
# Variants, run serially under Governor admission (never bypassing
# heavy_wired_gate, never touching Strata):
#   base  = HEAD binary (scratch/r11_base worktree): depth-1 stream, no planner
#   d2    = new binary, --ssd-streaming only (depth-2 ring, planner off)
#   b8    = new binary, --ssd-streaming --memory-budget-gib 8 (ring + planner)
# Records /usr/bin/time -l peak RSS per run, planner table, mp4 produced,
# and whole-machine swap sampling. Strata 8080 pid + /v1/models are
# snapshot before and after; the script only READS Strata, never acts.
set -u
cd "$(dirname "$0")/.."
TOK=$(grep -o '"token": "[^"]*"' /Users/cyliu99/AI/workbench/governor/rgov.json | head -1 | cut -d'"' -f4)
EV_DIR=docs/evidence/h3_r11_stream
mkdir -p "$EV_DIR"
LOG="$EV_DIR/budget_ab_$(date +%Y%m%d_%H%M%S).log"
DEADLINE=$(( $(date +%s) + 6 * 3600 ))
ROOT=$(pwd -P)
REF=/Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/accepted/r02_first_frame_512x288.png

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

strata_snapshot() {
  local tag=$1
  { ps ax -o pid,comm | grep -i strata | head -4
    curl -s -m 10 http://127.0.0.1:8080/v1/models | shasum -a 256
  } > "$EV_DIR/strata_$tag.txt" 2>&1
}

peer_busy() {
  local job=$1
  curl -s -m 10 -H "Authorization: Bearer $TOK" \
    http://127.0.0.1:8095/queue 2>/dev/null | python3 - "$job" 2>/dev/null <<'EOF'
import json, sys
mine = sys.argv[1]
q = json.load(sys.stdin).get("queue", [])
busy = [r for r in q if r.get("id","").startswith("h3_") and r.get("id") != mine
        and r.get("state") in ("queued","running")]
print("BUSY" if busy else "CLEAR",
      ",".join(r.get("id","?") for r in busy))
EOF
}

wait_admit() {
  local job=$1
  while :; do
    PB=$(peer_busy "$job"); PEER=${PB%% *}; PBUSY=${PB#* }
    RESP=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
      -H 'content-type: application/json' \
      -d "{\"job\":\"$job\",\"peak_ram_gb\":25,\"peak_metal_gb\":85,\"priority\":\"low\"}" \
      http://127.0.0.1:8095/admit)
    VERDICT=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
    if [ "$PEER" = BUSY ]; then VERDICT="QUEUE($PBUSY)"; fi
    say "[$job] admit=$VERDICT"
    [ "$VERDICT" = ALLOW ] && return 0
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED_RESOURCE: 6h window expired ($job)"; return 2; }
    sleep 180
  done
}

run_variant() {
  local name=$1 binary=$2; shift 2
  local out="$ROOT/scratch/r11_ab_$name.mp4" memlog="$EV_DIR/mem_$name.txt"
  rm -f "$out"
  wait_admit "h3_r11_ab_$name" || return 2
  say "run $name start"
  /usr/bin/time -l env TMPDIR=/Volumes/SSD2T/tmp \
      H3_VIDEO_OUTPUT_PATH="$out" \
      "$binary" image-to-video \
        -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
        --ref-image "$REF" \
        --prompt "a golden sunset over a quiet lake" \
        --steps 1 --euler-cpu --width 640 --height 352 --frames 17 \
        --seed 42 --denoise-strength 1.0 "$@" \
        > "$LOG.$name.run" 2> "$LOG.$name.time" &
  local RUNID=$!
  ( while :; do
      sysctl -n vm.swapusage >> "$memlog"
      sleep 15
    done > /dev/null 2>&1 ) &
  local WATCHID=$!
  wait "$RUNID"; local RC=$?
  kill "$WATCHID" 2>/dev/null || true; pkill -P "$WATCHID" 2>/dev/null || true
  local PEAK=$(grep 'maximum resident set size' "$LOG.$name.time" | awk '{print $1}')
  say "run $name rc=$RC peak_rss_bytes=${PEAK:-NA} out=$out $(ls -la "$out" 2>/dev/null | awk '{print $5}') bytes"
  grep -A24 'h3-memplan' "$LOG.$name.run" | head -34 | tee -a "$LOG"
}

strata_snapshot before
BASE_SHA=$(git -C scratch/r11_base rev-parse HEAD 2>/dev/null)
[ "$BASE_SHA" = "$(git rev-parse HEAD~3)" ] || { say "BASELINE_MISMATCH"; exit 3; }
say "base binary verified at pre-R11 tip $BASE_SHA"
run_variant base scratch/r11_base/h3 --ssd-streaming
run_variant d2   ./h3 --ssd-streaming
run_variant b8   ./h3 --ssd-streaming --memory-budget-gib 8
strata_snapshot after
if diff -q "$EV_DIR/strata_before.txt" "$EV_DIR/strata_after.txt" >/dev/null; then
  say "STRATA UNTOUCHED (pid+models hash identical before/after)"
else
  say "STRATA DELTA DETECTED — investigate"
fi
say "VERDICT DONE"
