#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="$PWD/.local-r121-clean-decode"
test ! -e "$E"
expected=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 1 http://127.0.0.1:8080/health; }
freepct(){ memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
test "$(health | shasum -a 256 | cut -d ' ' -f1)" = "$expected"
test "$(freepct)" -ge 75
if pgrep -x h3 || pgrep -f '^./h3_dot_r121_vae '; then exit 2; fi
mkdir "$E"
health > "$E/health.before.json"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
REF="$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
VAE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source
PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r121/prepare.py .local-r117-smoke-sampler-v4 "$E" > "$E/input.json"
export H3_VAE_LOW_MEM=1 H3_VAE_TILE_PIXELS=256
unset H3_VAE_BF16
echo RUNNING > "$E/status"
/usr/bin/time -l ./h3_dot_r121_vae "$VAE" "$REF" "$E" "$E"/{noise,clean0,clean2,terminal}.f32 > "$E/engine.log" 2>&1 &
timer=$!
start=$(date +%s)
while kill -0 "$timer" 2>/dev/null; do
  child=$(pgrep -P "$timer" -f 'h3_dot_r121_vae' || true)
  rss=0; if [[ "$child" =~ ^[0-9]+$ ]]; then rss=$(ps -p "$child" -o rss= | tr -d ' ') || true; fi
  age=$(( $(date +%s)-start ))
  free=$(freepct)
  h=0; health > "$E/health.latest.json" && [[ "$(shasum -a 256 "$E/health.latest.json" | cut -d ' ' -f1)" = "$expected" ]] && h=1
  echo "elapsed=$age free=$free rss_kib=${rss:-0} health=$h" >> "$E/resource.log"
  if [[ "$h" != 1 || ${free:-0} -lt 68 || ${rss:-0} -gt 26214400 || "$age" -gt 200 ]]; then
    if [[ "$child" =~ ^[0-9]+$ ]]; then kill -TERM "$child" || true; else kill -TERM "$timer" || true; fi
    echo ABORTED > "$E/status"; wait "$timer" || true; exit 2
  fi
  sleep 2
done
rc=0; wait "$timer" || rc=$?
echo "$rc" > "$E/exit"
if [[ "$rc" != 0 ]]; then echo FAILED > "$E/status"; exit 1; fi
echo PRODUCED > "$E/status"
(cd "$E"; shasum -a 256 *.f32 *.ppm) > "$E/checksums.txt"
