#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="${H3_R83_OUT:-$PWD/.local-r83-token-tile}"
W="${H3_R83_WIDTH:-256}"
H="${H3_R83_HEIGHT:-256}"
case "$W"x"$H" in 256x256|448x256|480x480) ;; *) echo 'unsupported guarded canvas' >&2; exit 2;; esac
FRAMES="${H3_R83_FRAMES:-22}"
case "$FRAMES" in
  22) SAMPLE=(0 5 11 16 21);;
  39) [[ "$H" == 256 ]]; SAMPLE=(0 9 19 28 38);;
  *) echo "frame count not in the guarded replay grid: $FRAMES" >&2; exit 2;;
esac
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
LORA='/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors'
TE=/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/minimax_h3_te_qwen3vl-q4_k_m.gguf
P='A pilot in a black flight helmet with a glowing orange visor slowly turns their head in a dim aircraft hangar. Keep the helmet, visor and suit consistent. A continuous photorealistic shot, no cuts and no overlays.'
test -s "$REF" && test -s "$GGUF" && test -s "$LORA" && test -s "$TE"
shasum -a 256 "$REF" ./h3 > "$E/inputs.SHA256"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 65
if pgrep -x h3 >/dev/null; then echo 'BLOCKED: another h3 process is live' > "$E/status"; exit 1; fi
curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.before.json"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'curl -fsS --max-time 5 http://127.0.0.1:8080/health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
unset H3_NATIVE_INT8 H3_LORA H3_PACKED_LORA_FC2_PROBE H3_TE_GGUF_MODEL H3_REF_REPLAY_CANVAS
export H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 H3_COND_MANIFEST_HASH=off
export H3_PIKA_RENOISE=1
export H3_FL2VA_SAMPLE_KEYFRAME=1
export H3_FL2VA_BF16_CONDITION=1
export H3_PIKA_FL2VA_RNG_ORDER=1
mkdir "$E/rows"
export H3_PACKED_ROW_AUDIT_DIR="$E/rows"
export H3_PACKED_BF16_HOST_VIEW=1
export H3_PACKED_F32_UPLOAD_VIEW=1
export H3_PACKED_TOKEN_TILE=192
export H3_SIGMA_VIDEO_CSV='1,0.972972973,0.923076923,0.8,0.571428571,0.333333333'
export H3_PACKED_LORA_ALL="$LORA" H3_LORA_STRENGTH=1 H3_TE_GGUF_DIR="$TE"
printf '%s\n' "$TE" "$LORA" "$H3_SIGMA_VIDEO_CSV" > "$E/asset-and-schedule.txt"
echo 'RUNNING: matched FL2VA+FL2VA adapter, first frame with Q4 TE' > "$E/status"
args=(-d "$MODEL" -p "$P" --gguf "$GGUF" --unload-te-after-encode --profile --first-frame "$REF" --width "$W" --height "$H" --frames "$FRAMES" --steps 6 --seed 20261207 -o "$E/matched.mp4")
printf '%q ' ./h3 "${args[@]}" > "$E/args.sh"; printf '\n' >> "$E/args.sh"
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
  if [[ "$health" = 0 || ${free:-0} -lt 50 || ${rss:-0} -gt 31457280 ]]; then bad=$((bad+1)); else bad=0; fi
  if ((bad>=2 || age>980)); then
    if [[ "$child" =~ ^[0-9]+$ ]]; then kill -TERM "$child" || true; else kill -TERM "$timer" || true; fi
    echo 'ABORTED: resource/health/time guard' > "$E/status"; wait "$timer" || true; exit 1
  fi
  sleep 6
done
rc=0; wait "$timer" || rc=$?
echo "$rc" > "$E/engine.exit"
if [[ "$rc" != 0 ]] || ! test -s "$E/matched.mp4"; then echo 'FAILED: see engine.log' > "$E/status"; exit 1; fi
grep -aF '[h3-packed-lora-probe]' "$E/engine.log" > "$E/adapter-trace.txt"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,avg_frame_rate,nb_read_frames -of json "$E/matched.mp4" > "$E/ffprobe.json"
ffmpeg -v error -i "$E/matched.mp4" -map 0:v:0 -f framemd5 "$E/packed-reference.framemd5"
ffmpeg -v error -i "$E/matched.mp4" -vf "select='eq(n,${SAMPLE[0]})+eq(n,${SAMPLE[1]})+eq(n,${SAMPLE[2]})+eq(n,${SAMPLE[3]})+eq(n,${SAMPLE[4]})',tile=5x1" -frames:v 1 "$E/strip.png"
shasum -a 256 "$E/matched.mp4" "$E/strip.png" > "$E/outputs.SHA256"
echo 'PRODUCED; visual review pending' > "$E/status"
