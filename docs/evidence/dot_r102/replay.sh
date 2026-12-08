#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="${1:-$PWD/.local-r102-vae-target}"
d="$(dirname "$E")"; test "$d" = "$PWD"
mkdir "$E"
freepct(){ memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
test "$(freepct)" -ge 65 && ! pgrep -x h3 && ! pgrep -f '^./h3_dot_r102_vae '
curl -fsS --max-time 3 http://127.0.0.1:8080/health > "$E/health.before.json"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'curl -fsS --max-time 3 http://127.0.0.1:8080/health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
make -j2 h3_dot_r102_vae > "$E/build.log" 2>&1
REF="$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
VAE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source
shasum -a 256 "$REF" ./h3_dot_r102_vae > "$E/inputs.SHA256"
export H3_VAE_LOW_MEM=1 H3_VAE_TILE_PIXELS=256
unset H3_VAE_BF16
echo RUNNING > "$E/status"
/usr/bin/time -l ./h3_dot_r102_vae "$VAE" "$REF" "$E/vae_component.mp4" > "$E/run.log" 2>&1 &
timer=$!
start=$(date +%s)
base=$(shasum -a 256 "$E/health.before.json" | cut -d ' ' -f1)
while kill -0 "$timer" 2>/dev/null; do
  child=$(ps -ax -o pid= -o ppid= -o comm= | awk -v p="$timer" '$2==p && $3 ~ /h3_dot_r102_vae$/ {if (!seen++) print $1}')
  rss=0; if [ -n "$child" ]; then rss=$(ps -p "$child" -o rss= | tr -d ' ') || true; fi
  age=$(( $(date +%s)-start ))
  free=$(freepct)
  health=0
  if curl -fsS --max-time 3 http://127.0.0.1:8080/health > "$E/health.latest.json" && [ "$(shasum -a 256 "$E/health.latest.json" | cut -d ' ' -f1)" = "$base" ]; then health=1; fi
  echo "elapsed=$age free=$free rss_kib=${rss:-0} health=$health" >> "$E/guard.log"
  if [[ "$health" != 1 || ${free:-0} -lt 55 || ${rss:-0} -gt 26214400 || "$age" -gt 960 ]]; then
    if [ -n "$child" ]; then kill -TERM "$child" || true; fi
    echo 'GUARD ABORT' > "$E/status"; wait "$timer" || true; exit 2
  fi
  sleep 2
done
rc=0; wait "$timer" || rc=$?
echo "$rc" > "$E/exit"
if [[ "$rc" != 0 || ! -s "$E/vae_component.mp4" ]]; then echo 'FAILED' > "$E/status"; exit 1; fi
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,sample_rate,channels,avg_frame_rate,nb_read_frames -of json "$E/vae_component.mp4" > "$E/stream.json"
ffmpeg -v error -i "$E/vae_component.mp4" -vf "select='eq(n,0)+eq(n,17)+eq(n,62)+eq(n,119)+eq(n,123)',scale=448:256,tile=2x3" -frames:v 1 "$E/strip.jpg"
(cd "$E"; shasum -a 256 vae_component.mp4 strip.jpg) > "$E/outputs.SHA256"
echo 'PRODUCED: VAE ONLY; VISUAL INSPECTION PENDING' > "$E/status"
