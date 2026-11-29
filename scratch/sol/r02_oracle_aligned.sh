#!/bin/bash
# R02 oracle: sd.cpp source-built sd-cli on the SAME IQ1_S GGUF, matched params.
# Spec mapping (recorded, per docs/minimax_h3.md + examples/common/common.cpp flags):
#   h3.c --width/--height 256      -> -W 256 -H 256 (H3 aligns to 32px; 256 already legal)
#   h3.c --frames 25               -> --video-frames 25 (H3 aligns to 17k+5 grid -> 39)
#   h3.c --steps 2                 -> --steps 2
#   h3.c (no CFG; single cond pass)-> --cfg-scale 1.0
#   h3.c --seed 42                 -> --seed 42 (RNG streams differ between engines; mapped best-effort)
#   fps 24 fixed by H3 itself in both engines; h3.c audio track -> --audio-vae omitted (video-only).
set -u
cd "$(dirname "$0")/../.." || exit 1
EV=docs/evidence/h3_r02_20261129
mkdir -p "$EV"
SD=/Users/cyliu99/tools/stable-diffusion.cpp/build/bin/sd-cli
G=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
VAE=/Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/vae/minimax_h3_video_vae_fp16.safetensors
LLM=/Volumes/SSD2T/models/Comfy-Org-MiniMax-H3-bf16/text_encoders/qwen3vl_32b_minimax_h3_bf16.safetensors
PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"
MP4="$EV/r02_oracle_aligned.mp4"
LOG="$EV/run_oracle.log"
SAMP="$EV/sampling_oracle.log"
{
  echo "=== R02 oracle sd-cli ==="
  date '+start %F %H:%M:%S %Z'
  echo "sd-cli sha256: $(shasum -a 256 "$SD" | cut -d' ' -f1)"
  echo "sd.cpp git HEAD: $(cd "$HOME/tools/stable-diffusion.cpp" && git rev-parse HEAD)"
  echo "asset shas:"; cat /Volumes/SSD2T/tmp/h3_r02_dumps/assets_sha.txt 2>/dev/null
  echo "gguf sha256: $(cut -d' ' -f1 /Volumes/SSD2T/tmp/h3_r02_dumps/gguf_sha.txt 2>/dev/null)"
  echo "cli: sd-cli -M vid_gen --diffusion-model <IQ1_S gguf> --vae <video_vae_fp16> --llm <qwen3vl bf16 safetensors> -p \"$PROMPT\" --cfg-scale 1.0 --steps 2 --seed 42 --rng cpu -W 256 -H 256 --video-frames 25 --fps 24 -v -o $MP4"
  echo "swap at start: $(sysctl -n vm.swapusage)"
  echo "mem_free at start: $(memory_pressure -Q | grep -o 'percentage: [0-9]*')"
} > "$LOG" 2>&1

( while :; do
    ts=$(date '+%F %H:%M:%S')
    sw=$(sysctl -n vm.swapusage)
    mp=$(memory_pressure -Q | grep -o 'percentage: [0-9]*')
    rss=$(ps -axo rss,comm | awk '/sd-cli/{print $1; exit}')
    echo "$ts | swap: $sw | mem_free $mp | sdcli_rss_kb=${rss:-0}" >> "$SAMP"
    sleep 10
  done ) &
SAMP_PID=$!
trap 'kill $SAMP_PID 2>/dev/null' EXIT

# R02 alignment: env-guarded per-stage tensor dumps from instrumented sd-cli (no math change)
export SD_TENSOR_DUMP_DIR=/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2
export SD_INIT_LATENT_FILE=/Volumes/SSD2T/tmp/h3_r02_dumps/inject/sd_full26.raw
rm -rf "$SD_TENSOR_DUMP_DIR"; mkdir -p "$SD_TENSOR_DUMP_DIR"

"$SD" -M vid_gen \
  --diffusion-model "$G" \
  --vae "$VAE" \
  --llm "$LLM" \
  -p "$PROMPT" --cfg-scale 1.0 --steps 2 --seed 42 --rng cpu \
  -W 256 -H 256 --video-frames 25 --fps 24 \
  -v -o "$MP4" 2>&1 | tee -a "$LOG"
rc=${PIPESTATUS[0]}
{ echo "exit=$rc"; date '+end %F %H:%M:%S'
  echo "swap at end: $(sysctl -n vm.swapusage)"
} >> "$LOG"
exit $rc
