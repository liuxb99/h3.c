#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="${1:-$PWD/.local-r73-vae/exact}"
mkdir "$E"
if pgrep -x h3 >/dev/null || [ "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -lt 65 ]; then echo 'BUSY' > "$E/status"; exit 2; fi
curl -fsS --max-time 4 http://127.0.0.1:8080/health > "$E/health.before"
trap 'curl -fsS --max-time 4 http://127.0.0.1:8080/health > "$E/health.after" || true' EXIT
make -j2 h3_dot_video_roundtrip > "$E/build.log" 2>&1
export H3_VAE_LOW_MEM=1
VAE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source
declare -r REF="$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
shasum -a 256 "$REF" ./h3_dot_video_roundtrip > "$E/inputs.SHA256"
echo RUNNING > "$E/status"
/usr/bin/time -l ./h3_dot_video_roundtrip "$VAE" "$REF" "$E/real5.mp4" "$E/anchor.mp4" > "$E/roundtrip.log" 2>&1 &
p=$!
started=$(date +%s)
while kill -0 "$p" 2>/dev/null; do
  free=$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')
  child=$(ps -ax -o pid= -o ppid= -o comm= | awk -v p="$p" '$2==p && $3 ~ /h3_dot_video_roundtrip$/ {if (!seen++) print $1}')
  rss=0; if [ -n "$child" ]; then rss=$(ps -p "$child" -o rss= | tr -d ' '); fi
  elapsed=$(( $(date +%s) - started ))
  echo "free=$free rss_kib=${rss:-0} elapsed=$elapsed" >> "$E/resource.log"
  if ! curl -fsS --max-time 3 http://127.0.0.1:8080/health >/dev/null || [ "${free:-0}" -lt 55 ] || [ "${rss:-0}" -gt 31457280 ] || [ "$elapsed" -gt 180 ]; then
     if [ -n "$child" ]; then kill -TERM "$child" || true; fi
     echo "GUARD" > "$E/status"; wait "$p" || true; exit 2
  fi
  sleep 2
done
rc=0; wait "$p" || rc=$?
if [ "$rc" -ne 0 ]; then echo "FAILED $rc" > "$E/status"; exit "$rc"; fi
ffmpeg -v error -i "$REF" -vf scale=256:256 -frames:v 1 "$E/ref.png"
for f in real5 anchor; do
  ffmpeg -v error -i "$E/$f.mp4" -vf "select='eq(n,0)+eq(n,2)+eq(n,4)',tile=3x1" -frames:v 1 "$E/$f.png"
  ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json "$E/$f.mp4" > "$E/$f.json"
done
(cd "$E"; shasum -a 256 real5.mp4 anchor.mp4 real5.png anchor.png ref.png) > "$E/outputs.SHA256"
echo PRODUCED > "$E/status"
