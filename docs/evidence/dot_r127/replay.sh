#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
D=.local-r127-motion
mkdir "$D"
SOURCE=docs/evidence/h3_lead_r52_20261207/delivery_6step_lora/r52_1344x768_124f_6step_lora.mp4
test "$(shasum -a 256 "$SOURCE"|cut -d' ' -f1)" = 62167d16ff97811c22898821df757d4df3a3e23b924c810f16249ddc32249b71
python3 docs/evidence/dot_r127/prepare.py "$D" "$SOURCE"
export H3_VAE_LOW_MEM=1 H3_VAE_TILE_PIXELS=256
unset H3_VAE_BF16
VAE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source
H=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 1 http://127.0.0.1:8080/health; }
freepct(){ memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
health > "$D/health.before.json"
sysctl vm.swapusage > "$D/swap.before.txt"
trap 'health > "$D/health.after.json" || true; sysctl vm.swapusage > "$D/swap.after.txt"' EXIT
test "$(shasum -a 256 "$D/health.before.json"|cut -d' ' -f1)" = "$H"
test "$(freepct)" -ge 75
if pgrep -x h3 || pgrep -f '^./h3_dot_r12[17]_'; then exit 2; fi
run_guarded(){
   local phase="$1"; shift
   /usr/bin/time -l "$@" > "$D/$phase.log" 2>&1 &
   local timer=$! start
   start=$(date +%s)
   while kill -0 "$timer" 2>/dev/null; do
       local p rss=0 free age ok=0
       p=$(pgrep -P "$timer" -f 'h3_dot_r12[17]_' || true)
       if [[ "$p" =~ ^[0-9]+$ ]]; then rss=$(ps -p "$p" -o rss= | tr -d ' '); fi
       age=$(( $(date +%s) - start )); free=$(freepct)
       health > "$D/health.latest.json" && [[ "$(shasum -a 256 "$D/health.latest.json"|cut -d' ' -f1)" = "$H" ]] && ok=1
       echo "phase=$phase age=$age free=$free rss_kib=${rss:-0} health=$ok" >> "$D/resource.log"
       if [[ "$ok" != 1 || ${free:-0} -lt 68 || ${rss:-0} -gt 26214400 || "$age" -gt 120 ]]; then
           if [[ "$p" =~ ^[0-9]+$ ]]; then kill -TERM "$p" || true; else kill -TERM "$timer" || true; fi
           wait "$timer" || true; echo ABORTED > "$D/status"; return 2
       fi
       sleep 2
   done
   wait "$timer"
}
echo RUNNING > "$D/status"
run_guarded encode ./h3_dot_r127_video_encode "$VAE" "$D/observed.mp4" "$D"
run_guarded decode ./h3_dot_r121_vae "$VAE" "$D/first.png" "$D" "$D/tail-padded.f32" "$D/head-padded.f32" "$D/tail-padded.f32" "$D/head-padded.f32"
echo PRODUCED > "$D/status"
