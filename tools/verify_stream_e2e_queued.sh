#!/bin/bash
# End-to-end pixel-equivalence verification for the streaming decode path:
# run the accepted AC engine recipe three times with an identical seed/env:
#   oldbuf    = pre-streaming binary (worktree at HEAD~1), buffered mux
#   newbuf    = streaming-capable binary, buffered mux (H3_STREAM_RGB unset)
#   newstream = streaming-capable binary, H3_STREAM_RGB=1 windowed decode
# All three mp4s are decoded to rawvideo and sha256-compared. Equal hashes
# prove the windowed decode + incremental pipe mux is pixel-identical to the
# proven buffered path. Also records per-run whole-machine memory sampling
# (swap + RSS + peak) so the budget claims use the FULL program footprint.
# Governor-serialized: waits for ALLOW and for any other queued h3_* job to
# finish before starting. Never touches Strata.
set -u
cd "$(dirname "$0")/.."
TOK=$(grep -o '"token": "[^"]*"' /Users/cyliu99/AI/workbench/governor/rgov.json | head -1 | cut -d'"' -f4)
JOB=h3_r11_e2e_pixel
EV_DIR=docs/evidence/h3_r11_stream
mkdir -p "$EV_DIR"
LOG="$EV_DIR/e2e_pixel_$(date +%Y%m%d_%H%M%S).log"
BASE=c77fd90f9fc7a7b77d4b5a7a95b55c97b106656c  # frozen pre-streaming baseline (do NOT use HEAD~1: HEAD moves)
DEADLINE=$(( $(date +%s) + 8 * 3600 ))

say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

peer_busy() {
  curl -s -m 10 -H "Authorization: Bearer $TOK" \
    http://127.0.0.1:8095/queue | python3 - "$JOB" <<'EOF'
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
  while :; do
    PB=$(peer_busy); PEER=${PB%% *}; PBUSY=${PB#* }
    RESP=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
      -H 'content-type: application/json' \
      -d "{\"job\":\"$JOB\",\"peak_ram_gb\":60,\"peak_metal_gb\":110,\"priority\":\"low\"}" \
      http://127.0.0.1:8095/admit)
    VERDICT=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
    if [ "$PEER" = BUSY ]; then VERDICT="QUEUE($PBUSY)"; fi
    say "admit=$VERDICT"
    [ "$VERDICT" = ALLOW ] && return 0
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED_RESOURCE: 8h window expired"; return 2; }
    sleep 240
  done
}

hash_mp4() {
  ffmpeg -v error -i "$1" -f rawvideo -pix_fmt rgb24 - 2>>"$LOG" | shasum -a 256 | cut -d' ' -f1
}

run_variant() {
  local name=$1 binary=$2 extra_env=$3 out="scratch/r11_e2e_$1.mp4"
  local memlog="$EV_DIR/mem_$1.csv"
  rm -f "$out"
  say "run $name start"
  ( while :; do
      TS=$(date +%s)
      SWAP=$(sysctl -n vm.swapusage)
      HP=$(pgrep -n -f 'image-to-video' 2>/dev/null || true)
      RSS=$(ps -o rss= -p "${HP:-1}" 2>/dev/null | tr -d ' ')
      FREE=$(vm_stat | awk '/Pages free/{print $3*4096/2^30}')
      echo "$TS rss_kb=${RSS:-0} free_gb=${FREE%.*} $SWAP" >> "$memlog"
      sleep 15
    done > "$memlog.running" 2>&1 ) &
  local WATCHID=$!
  ( cd "$(dirname "$binary")" && env TMPDIR=/Volumes/SSD2T/tmp \
      H3_DIT_STEPS=20 H3_VIDEO_TIMESPAN=8 H3_VIDEO_HEIGHT=288 H3_VIDEO_WIDTH=512 \
      H3_VIDEO_FRAMERATE=24 H3_VIDEO_ENCODE_FPS=24 H3_SAMPLE_SEED=42 \
      H3_TEXT_MAX_TOKENS=256 H3_COND_FRAMES=8 H3_TEXT_AUGMENT_FRAMES=4 \
      H3_COND_STEPS=15 H3_SIGMA_MIN=0.001 H3_SIGMA_MAX=39.0 H3_TIMESHIFT=7.0 \
      H3_SHIFT_TERMINAL=0.5 H3_SIGMA_SHEET=cond15 H3_COND_MODE=1 \
      H3_COND_FRAME_MAP='0=28*18,3=33*18|60=28*18' \
      H3_DISABLE_FUSED_FINAL_SLICE=1 H3_DISABLE_TOKEN_REDUCTION=1 \
      H3_DISABLE_MUPP=1 H3_DISABLE_QKV_ROPE_FUSION=1 \
      H3_DISABLE_COND_AUGMENT_FUSION=1 \
      H3_PROMPT="a golden sunset over a quiet lake" \
      H3_AUDIO_INJECT_PATH=/Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/accepted/r02_audio_16k_mono.wav \
      H3_AUDIO_INJECT_START_S=0.0 H3_AUDIO_INJECT_GAIN=1.0 \
      H3_VIDEO_OUTPUT_PATH="/Users/cyliu99/AI/h3c_mac_20261125/h3c/$out" \
      $extra_env "$(basename "$binary")" image-to-video \
        -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
        --ref-image /Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/accepted/r02_first_frame_512x288.png \
        --prompt "a golden sunset over a quiet lake" --steps 2 --euler-cpu \
        --width 512 --height 288 --duration 8.0 --frame-batch 2 --seed 42 \
        --denoise-strength 1.0 > "/Users/cyliu99/AI/h3c_mac_20261125/h3c/$LOG.$name.run" 2>&1 ) &
  local RUNID=$!
  echo "$RUNID" > "$EV_DIR/.runpid_$1"
  wait "$RUNID"; local RC=$?
  kill "$WATCHID" 2>/dev/null || true
  pkill -P "$WATCHID" 2>/dev/null || true
  mv "$memlog.running" "$EV_DIR/.watchstopped_$1" 2>/dev/null || true
  sort -t= -k2 -n "$memlog" 2>/dev/null | tail -1 > "$EV_DIR/peak_$1.txt"
  say "run $name rc=$RC out=$out"
  VARIANTS="$VARIANTS $1:$RC:$out"
}

say "base binary commit=$BASE"
if [ ! -x scratch/oldtree/h3 ]; then
  git worktree add --detach scratch/oldtree "$BASE" >>"$LOG" 2>&1 || { say "worktree fail"; exit 3; }
  ( cd scratch/oldtree && make h3 >>"$LOG" 2>&1 ) || { say "old build fail"; exit 3; }
fi
WT_BASE=$(git -C scratch/oldtree rev-parse HEAD)
[ "$WT_BASE" = "$BASE" ] || { say "BASELINE_MISMATCH worktree=$WT_BASE want=$BASE"; exit 3; }
say "baseline verified worktree=$WT_BASE sha=$(shasum -a 256 scratch/oldtree/h3 | cut -c1-16)"
wait_admit || exit 2
VARIANTS=""
run_variant oldbuf  scratch/oldtree/h3 ""
run_variant newbuf  ./h3 ""
run_variant newstream ./h3 "H3_STREAM_RGB=1"
for spec in $VARIANTS; do
  name=${spec%%:*}; rest=${spec#*:}; rc=${rest%%:*}; out=${rest#*:}
  H=$(hash_mp4 "$out")
  say "hash $name rc=$rc $H"
  eval "HASH_$name=\$H"
done
PASS=YES
[ "${HASH_oldbuf:-}" = "${HASH_newbuf:-}" ] || PASS=NO
[ "${HASH_newbuf:-}" = "${HASH_newstream:-}" ] || PASS=NO
say "VERDICT: pixel-equivalence $PASS (oldbuf=$HASH_oldbuf newbuf=$HASH_newbuf newstream=$HASH_newstream)"
curl -s -m 10 -H "Authorization: Bearer $TOK" http://127.0.0.1:8095/status >> "$LOG"
[ "$PASS" = YES ]
