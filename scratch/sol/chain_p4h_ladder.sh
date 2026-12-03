#!/bin/bash
# P4H: resolution ladder per user spec — 544x288x124f steps6 (3 prompts), then 1280x736x121f steps6 (3 prompts).
# v2 (watchdog 2026-12-04, root-cause fixes):
#   FACT: Nov-28 1280 tier failed 3/3 at arg validation in <1.1s — height 720 is NOT a multiple of 32
#         ("h3: width and height must be multiples of 32"). Fixed: 720 -> 736. Not a resource failure.
#   FACT: 544_girl rc=1 was a transient SSD2T EINTR while reading blocks.15.mlp.fc2.weight safetensors
#         ("Interrupted system call"). The same log's "Failed to import MPS module" + e3_* dump shape
#         mismatches also occur verbatim in BOTH passing 544 runs (106 occurrences) — eliminated as causes.
#   Discipline: every Metal run must pass governor 8095 /admit first (544=medium 14GB, 1280x736x121=heavy
#         60GB estimate vs measured 11.4GB@544 scaled ~6x tokens). QUEUE -> bounded 30-min poll -> honest
#         SKIP_ADMIT (never queue forever, never touch Strata). Re-entrant: finished out.mp4 (>=64KB) is
#         skipped; transient EINTR retries <=2. ARM_DONE line format unchanged (report builder compatible).
set -u
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
EV=/Volumes/SSD2T/h3c_evidence_20261126
P4GLOG=$REPO/scratch/sol/chain_p4g.log
LOG=$REPO/scratch/sol/chain_p4h.log
LOCK=/tmp/h3c_p4h_ladder.lock
cd "$REPO" || exit 9
TOK=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
G="${G:-http://100.82.174.58:8095}"

idle () {
  local q
  q=$(curl -s -m3 http://127.0.0.1:8390/queue 2>/dev/null) || return 0
  [ -z "$q" ] && return 0
  echo "$q" | python3 -c 'import json,sys
d=json.load(sys.stdin)
sys.exit(0 if not d.get("queue_running") and not d.get("queue_pending") else 1)' 2>/dev/null
}

admit () { # $1=job tag  $2=peak_gb  $3=class
  local i V
  for i in $(seq 1 10); do
    V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer $TOK" -H content-type:application/json \
        -d "{\"job\":\"$1\",\"peak_ram_gb\":$2,\"concurrency_class\":\"$3\",\"priority\":\"normal\"}" | jq -r '.verdict')
    if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then return 0; fi
    sleep 180
  done
  return 1
}

run_job () {
  local tag=$1 p=$2 w=$3 h=$4 f=$5
  local D=$EV/$tag; mkdir -p "$D"
  if [ -s "$D/out.mp4" ] && [ "$(stat -f%z "$D/out.mp4")" -ge 65536 ]; then
    echo "SKIP_DONE tag=$tag bytes=$(stat -f%z "$D/out.mp4")"; return 0
  fi
  local peak=14 cls=medium
  if [ "$w" -ge 1280 ]; then peak=60; cls=heavy; fi
  local attempt RC=1
  for attempt in 1 2 3; do
    for i in $(seq 1 480); do idle && break; sleep 30; done
    idle || { echo "ARM_DONE tag=$tag rc=8 mp4_bytes=0 SKIP_BUSY"; return 8; }
    admit "$tag" "$peak" "$cls" || { echo "SKIP_ADMIT tag=$tag peak=${peak}GB class=$cls $(date '+%F %T')"; echo "ARM_DONE tag=$tag rc=9 mp4_bytes=0 SKIP_ADMIT"; return 9; }
    env H3_DUMP_DIR="$D" H3_DUMP_STEPS=0 H3_DUMP_TAPS="b0_s*,e1_after*" \
      /usr/bin/time -l ./h3 -d /Users/cyliu99/AI/h3c_mac_20261125/model_native_v2 \
      -p "$p" --width "$w" --height "$h" --frames "$f" --steps 6 --seed 1 \
      -o "$D/out.mp4" > "$D/run_log.txt" 2>&1
    RC=$?
    [ "$RC" -eq 0 ] && break
    if grep -q "Interrupted system call" "$D/run_log.txt" 2>/dev/null && [ "$attempt" -lt 3 ]; then
      echo "RETRY_TRANSIENT tag=$tag attempt=$attempt $(date '+%F %T')"
      rm -f "$D/out.mp4"; sleep 60
    else
      break
    fi
  done
  echo "ARM_DONE tag=$tag rc=$RC mp4_bytes=$([ -s "$D/out.mp4" ] && stat -f%z "$D/out.mp4" || echo 0) $(grep -E 'maximum resident|real' "$D/run_log.txt" | tr '\n' ' ')"
  [ "$RC" -eq 0 ]
}

{
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "P4H_LOCKED another ladder alive $(date '+%F %T')"; exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
echo "=== P4H ladder v2 start $(date) ==="
for i in $(seq 1 1440); do grep -q "CHAIN_P4G_DONE" "$P4GLOG" && break; sleep 30; done
grep -q "CHAIN_P4G_DONE" "$P4GLOG" || { echo "P4G_TIMEOUT — abort"; exit 7; }
OK=1
run_job p4h_544_cat "一只橘色小貓在草地上歡快地追逐蝴蝶，陽光明媚，卡通風格" 544 288 124 || OK=0
run_job p4h_544_corgi "一隻柯基犬坐在鋼琴前歡快地用爪子彈琴，音樂廳舞台，卡通風格" 544 288 124 || OK=0
run_job p4h_544_girl "一個小女孩坐在摩天輪上開心地笑，夕陽遊樂園，卡通風格" 544 288 124 || OK=0
run_job p4h_1280_cat "一只橘色小貓在草地上歡快地追逐蝴蝶，陽光明媚，卡通風格" 1280 736 121 || OK=0
run_job p4h_1280_corgi "一隻柯基犬坐在鋼琴前歡快地用爪子彈琴，音樂廳舞台，卡通風格" 1280 736 121 || OK=0
run_job p4h_1280_girl "一個小女孩坐在摩天輪上開心地笑，夕陽遊樂園，卡通風格" 1280 736 121 || OK=0
if [ "$OK" = 1 ]; then echo "CHAIN_P4H_DONE $(date)"; else echo "P4H_INCOMPLETE pass $(date) (re-entrant: relaunch keeps finished mp4s)"; fi
} >> "$LOG" 2>&1
