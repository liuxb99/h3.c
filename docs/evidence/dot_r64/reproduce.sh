#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="$PWD/.local-r64-pinned-small"
mkdir "$E"
echo 'QUEUED: waiting for any other H3 and for healthy memory' > "$E/status"
end=$(( $(date +%s)+600 ))
while pgrep -x h3 >/dev/null || ! curl -fsS --max-time 3 http://127.0.0.1:8080/health >/dev/null || [ "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -lt 60 ]; do
  if [ "$(date +%s)" -ge "$end" ]; then echo 'BLOCKED: device busy or memory guard' > "$E/status"; exit 1; fi
  sleep 12
done
make -j4 h3 > "$E/build.log" 2>&1 || { echo 'BUILD_FAILED' > "$E/status"; exit 1; }
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
REF="$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
LORA='/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors'
SRC=af23425f5c0db0f0560e46a035a29fe1ac027909
prefix=docs/evidence/h3_lead_r52_20261207/production
git show "$SRC:$prefix/cond.cond" > "$E/ref.cond"
git show "$SRC:$prefix/prompt_oneline.txt" > "$E/prompt.txt"
P="$(cat "$E/prompt.txt")"
test -s "$REF" && test -s "$GGUF" && test -s "$LORA"
test "$(wc -c < "$E/ref.cond" | tr -d ' ')" = 15774288
shasum -a 256 "$E/ref.cond" "$E/prompt.txt" "$REF" ./h3 > "$E/inputs.SHA256"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 65
if pgrep -x h3 >/dev/null; then echo 'BLOCKED: another h3 process is live' > "$E/status"; exit 1; fi
curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.before.json"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
unset H3_NATIVE_INT8 H3_LORA H3_PACKED_LORA_FC2_PROBE H3_TE_GGUF_MODEL
export H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 H3_COND_MANIFEST_HASH=off
export H3_SIGMA_VIDEO_CSV='1,0.972972973,0.923076923,0.8,0.571428571,0.333333333'
export H3_PACKED_LORA_ALL="$LORA" H3_LORA_STRENGTH=1
echo 'RUNNING: pinned 896x1152 reference, 448x256 packed render' > "$E/status"
args=(-d "$MODEL" -p "$P" --gguf "$GGUF" --cond-file "$E/ref.cond" --ref-image "$REF" --width 448 --height 256 --frames 22 --steps 6 --seed 20261207 -o "$E/pinned-ref-pilot.mp4")
printf '%q ' ./h3 "${args[@]}" > "$E/args.sh"; printf '\n' >> "$E/args.sh"
for pin in 32x32 896x1152x1; do
  rc=0; H3_REF_REPLAY_CANVAS="$pin" ./h3 "${args[@]}" > "$E/negative-$pin.log" 2>&1 || rc=$?
  echo "$rc" > "$E/negative-$pin.exit"
  if [ "$rc" = 0 ] || test -e "$E/pinned-ref-pilot.mp4"; then echo 'FAIL_BAD_PIN' > "$E/status"; exit 1; fi
done
grep -q 'reference replay canvas 32x32 needs 96 video elements, file has 96768' "$E/negative-32x32.log" || { echo 'FAIL_NEGATIVE_SHAPE' > "$E/status"; exit 1; }
grep -q 'H3_REF_REPLAY_CANVAS requires one replayed image' "$E/negative-896x1152x1.log" || { echo 'FAIL_NEGATIVE_PARSE' > "$E/status"; exit 1; }
if pgrep -x h3 >/dev/null; then echo 'BLOCKED: a different H3 process started' > "$E/status"; exit 1; fi
export H3_REF_REPLAY_CANVAS=896x1152
/usr/bin/time -l ./h3 "${args[@]}" > "$E/engine.log" 2>&1 &
timer=$!
begin=$(date +%s); bad=0
while kill -0 "$timer" 2>/dev/null; do
  free=$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')
  child=$(pgrep -P "$timer" -x h3 || true)
  rss=0; if [[ "$child" =~ ^[0-9]+$ ]]; then rss=$(ps -p "$child" -o rss= | tr -d ' '); fi
  health=0; curl -fsS --max-time 3 http://127.0.0.1:8080/health > "$E/health.latest.json" && health=1
  age=$(( $(date +%s) - begin ))
  printf '%s free=%s health=%s rss_kib=%s elapsed=%s\n' "$(date -u +%FT%TZ)" "$free" "$health" "${rss:-0}" "$age" >> "$E/resource.log"
  if [[ "$health" = 0 || ${free:-0} -lt 42 || ${rss:-0} -gt 33554432 ]]; then bad=$((bad+1)); else bad=0; fi
  if ((bad>=2 || age>1050)); then
    if [[ "$child" =~ ^[0-9]+$ ]]; then kill -TERM "$child" || true; else kill -TERM "$timer" || true; fi
    echo 'ABORTED: resource/health/time guard' > "$E/status"; wait "$timer" || true; exit 1
  fi
  sleep 6
done
rc=0; wait "$timer" || rc=$?
echo "$rc" > "$E/engine.exit"
if [[ "$rc" != 0 ]] || ! test -s "$E/pinned-ref-pilot.mp4"; then echo 'FAILED: see engine.log' > "$E/status"; exit 1; fi
grep -aF '[h3-packed-lora-probe]' "$E/engine.log" > "$E/adapter-trace.txt"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json "$E/pinned-ref-pilot.mp4" > "$E/ffprobe.json"
ffmpeg -v error -i "$E/pinned-ref-pilot.mp4" -map 0:v:0 -f framemd5 "$E/packed-reference.framemd5"
ffmpeg -v error -i "$E/pinned-ref-pilot.mp4" -vf "select='eq(n,0)+eq(n,11)+eq(n,21)',tile=3x1" -frames:v 1 "$E/strip.png"
shasum -a 256 "$E/pinned-ref-pilot.mp4" "$E/strip.png" > "$E/outputs.SHA256"
echo 'PRODUCED; visual review pending' > "$E/status"
