#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
E="$PWD/.local-r62-all-adapter"
mkdir "$E"
P='A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light'
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
COND="$PWD/.local-r59/te_q4.cond"
LORA='/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors'
test -f "$LORA";test -f "$COND";test -s "$GGUF"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 40
ps -A -o pcpu,comm | awk '$2 ~ /(^|\/)h3$/ && $1>15 {bad=1} END {exit(bad?1:0)}'
curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.before.json"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
unset H3_NATIVE_INT8 H3_LORA H3_PACKED_LORA_FC2_PROBE
export H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 H3_COND_MANIFEST_HASH=off
export H3_SIGMA_VIDEO_CSV='1,0.972972973,0.923076923,0.8,0.571428571,0.333333333'
export H3_PACKED_LORA_ALL="$LORA" H3_LORA_STRENGTH=1
/usr/bin/time -l ./h3 -d "$MODEL" -p "$P" --gguf "$GGUF" --cond-file "$COND" --width 448 --height 256 --frames 22 --steps 6 --seed 7 -o "$E/all-pika-pilot.mp4" > "$E/engine.log" 2>&1 &
timer=$!
bad=0
while kill -0 "$timer" 2>/dev/null; do
  free=$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')
  health=0
  curl -fsS --max-time 4 http://127.0.0.1:8080/health > "$E/health.latest.json" && health=1
  printf '%s free=%s health=%s wrapper=%s\n' "$(date -u +%FT%TZ)" "$free" "$health" "$timer" >> "$E/resource.log"
  if [[ "$health" = 0 || ${free:-0} -lt 28 ]]; then bad=$((bad+1)); else bad=0; fi
  if ((bad>=2)); then
    child=$(pgrep -P "$timer" -x h3 || true)
    if [[ -n "$child" ]]; then kill -TERM "$child"; else kill -TERM "$timer" || true; fi
    echo 'ABORTED: resource/health guard' > "$E/status"; wait "$timer" || true; exit 1
  fi
  sleep 6
done
rc=0; wait "$timer" || rc=$?
echo "$rc" > "$E/engine.exit"
test "$rc" = 0 && test -s "$E/all-pika-pilot.mp4"
grep -aF '[h3-packed-lora-probe]' "$E/engine.log" > "$E/adapter-trace.txt"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json "$E/all-pika-pilot.mp4" > "$E/ffprobe.json"
ffmpeg -v error -i "$E/all-pika-pilot.mp4" -map 0:v:0 -f framemd5 "$E/all-pika.framemd5"
ffmpeg -v error -i "$E/all-pika-pilot.mp4" -vf "select='eq(n,0)+eq(n,11)+eq(n,21)',tile=3x1" -frames:v 1 "$E/strip.png"
shasum -a 256 "$E/all-pika-pilot.mp4" "$E/strip.png" > "$E/outputs.SHA256"
echo 'PRODUCED; visual review pending' > "$E/status"
