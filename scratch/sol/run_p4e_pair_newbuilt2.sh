#!/bin/bash
# run_p4e_pair_newbuilt2.sh — P4E-style two-arm pair gate vs golden, round "newbuilt2".
# Arm 1 (engine control): ./h3 -d model_native_v2 (現值, same as chain_p4f.sh post-patch convention).
# Arm 2 (candidate):      same contract, model dir swapped to h3c-built single-file layout:
#                         /Volumes/SSD2T/models/MiniMax-H3-h3c-built  (loader detects convrot DiT + nvfp4 TE, mode=1; verified via --info).
# Contract (chain_p4f.sh convention): 640x352x25f steps20 seed1 golden cat prompt; taps H3_DUMP_STEPS=0,1,10,19 H3_DUMP_TAPS="b0_s*,b49_s*,e*,step0_*".
# Governor: re-/admit before EACH arm start (skill rule: fresh verdict required; QUEUE/DENY => wait). ComfyX :8390 queue-idle guard, never touched otherwise.
# NOTE: scratch/sol/run_gate_pair.py did not exist in repo (searched repo+git+evidence); this runner implements its documented role per chain_p4f.sh/run_chain.py conventions.
set -u
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
EV=/Volumes/SSD2T/h3c_evidence_20261126
LOG=$REPO/scratch/sol/newbuilt_gate_round.log
PROMPT="一只橘色小貓在草地上歡快地追逐蝴蝶，陽光明媚，卡通風格"
BUILT=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
ARM_TIMEOUT=2700        # 45 min per arm cap
ADMIT_WAIT=7200         # 2 h admit polling cap per arm
IDLE_WAIT=7200          # 2 h ComfyX-idle cap per arm
cd "$REPO" || exit 9

governor () {
  local TOK
  TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])" 2>/dev/null) || { echo "GOVERNOR_NO_TOKEN"; return 1; }
  curl -s -m8 -X POST -H "authorization: Bearer $TOK" -H "content-type: application/json" \
    -d "{\"job\":\"p4e_pair_gate_newbuilt2 arm=$1\",\"peak_ram_gb\":48,\"metal_gb\":34,\"disk_write_gb\":10,\"class\":\"heavy\",\"priority\":\"normal\",\"checkpoint_support\":true}" \
    http://100.82.174.58:8095/admit
}

admit_wait () {
  local tag=$1 waited=0 v
  while :; do
    v=$(governor "$tag" 2>/dev/null)
    echo "ADMIT tag=$tag $v"
    case "$v" in
      *\"verdict\":\"GO\"*|*\"verdict\":\"WARN\"*) return 0 ;;
    esac
    [ "$waited" -ge "$ADMIT_WAIT" ] && { echo "ADMIT_TIMEOUT tag=$tag"; return 6; }
    sleep 120; waited=$((waited+120))
  done
}

idle () {
  local q
  q=$(curl -s -m3 http://127.0.0.1:8390/queue 2>/dev/null) || return 0
  [ -z "$q" ] && return 0
  echo "$q" | python3 -c 'import json,sys
d=json.load(sys.stdin)
sys.exit(0 if not d.get("queue_running") and not d.get("queue_pending") else 1)' 2>/dev/null
}

wait_gpu () {
  local waited=0
  while :; do
    pgrep -f "./h3 -d" >/dev/null && { sleep 30; waited=$((waited+30)); [ "$waited" -ge "$IDLE_WAIT" ] && return 8; continue; }
    idle && return 0
    sleep 30; waited=$((waited+30))
    [ "$waited" -ge "$IDLE_WAIT" ] && return 8
  done
}

run_arm () {
  local tag=$1 dmodel=$2
  local D=$EV/$tag; mkdir -p "$D"
  admit_wait "$tag" || return $?
  wait_gpu || return $?
  echo "ARM_START tag=$tag model=$dmodel $(date)"
  df -m /Volumes/SSD2T | tail -1
  env H3_DUMP_DIR="$D" H3_DUMP_STEPS=0,1,10,19 H3_DUMP_TAPS="b0_s*,b49_s*,e*,step0_*" \
    /usr/bin/timeout $ARM_TIMEOUT /usr/bin/time -l ./h3 -d "$dmodel" \
    -p "$PROMPT" --width 640 --height 352 --frames 25 --steps 20 --seed 1 \
    -o "$D/out.mp4" > "$D/run_log.txt" 2>&1
  local RC=$?
  echo "ARM_DONE tag=$tag rc=$RC raw=$(ls "$D"/*.raw 2>/dev/null | wc -l | tr -d ' ') mp4_bytes=$([ -s "$D/out.mp4" ] && stat -f%z "$D/out.mp4" || echo 0) mp4_sha=$([ -s "$D/out.mp4" ] && shasum -a 256 "$D/out.mp4" | cut -d' ' -f1 || echo none)"
}

{
echo "=== NEWBUILT2 PAIR GATE start $(date) ==="
echo "git_head=$(git rev-parse HEAD)"
echo "binary_sha256=$(shasum -a 256 ./h3 | cut -d' ' -f1)"
echo "built_sha256=$(cat scratch/sol/newbuilt2_sha.txt | head -1)"
echo "engine_model=model_native_v2 (convrot_engine_patched symlink, mode=0)  candidate_model=$BUILT (mode=1 single-file, sha verified 0a52549c*)"
echo "--- ARM 1: engine control (model_native_v2) ---"
run_arm p4f_newbuilt2 /Users/cyliu99/AI/h3c_mac_20261125/model_native_v2
RC1=$?
echo "ENGINE_ARM_EXIT rc=$RC1"
echo "--- ARM 2: candidate (h3c-built newbuilt) ---"
run_arm p4g_newbuilt2 "$BUILT"
RC2=$?
echo "CANDIDATE_ARM_EXIT rc=$RC2"
echo "CHAIN_P4E_PAIR_NEWBUILT2_DONE rc_engine=$RC1 rc_cand=$RC2 $(date)"
} >> "$LOG" 2>&1
