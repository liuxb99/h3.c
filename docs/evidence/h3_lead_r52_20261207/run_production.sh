#!/bin/zsh
# R59 production driver: Pika H3 Flex 6-step, 1344x768x124, resident batch.
#
#   ./run_production.sh [CLIPS] [PROMPT_FILE] [OUT_DIR]
#
# Flow
#   1. If the conditioning file for this prompt does not exist yet, dump it
#      once (one 62 GiB Qwen3-VL load, ~260 s; --steps 2 only because the
#      conditioning does not depend on the step count).
#   2. Run CLIPS generations inside ONE process: the DiT stays resident, the
#      conditioning is replayed from the file, and the VAE decoder is cached
#      after the first clip.  Per-clip cost after the first is denoise+decode.
#
# Measured 2026-12-07 (M5 Max, Strata 8080 untouched):
#   first clip after a fresh process  ~406 s (cond replay + 34 GB load)
#   subsequent clips                  ~216 s (45 blocks) / ~200 s (40 blocks)
set -u
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

CLIPS=${1:-2}
PROMPT_FILE=${2:-docs/evidence/h3_lead_r52_20261207/delivery_6step/prompt.txt}
OUT_DIR=${3:-docs/evidence/h3_lead_r52_20261207/production}
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
LORA="/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors"
REF=/Users/cyliu99/ComfyUI-Shared/input/ref_pilot_profile.png
WIDTH=1344; HEIGHT=768; FRAMES=124; STEPS=6; SEED=20261207; LAYERS=${LAYERS:-45}

mkdir -p "$OUT_DIR"
# The CLI reads one line per generation, and the .cond identity check compares
# the prompt text verbatim: flatten the prompt to a single line first.
ONE_LINE="$OUT_DIR/prompt_oneline.txt"
# Flatten to ONE line and drop trailing whitespace: the CLI trims the line it
# reads from stdin, and the .cond identity check compares the prompt verbatim.
tr '\n' ' ' < "$PROMPT_FILE" | tr -s ' ' | sed -e 's/[[:space:]]*$//' > "$ONE_LINE"
PROMPT="$(cat "$ONE_LINE")"
COND="$OUT_DIR/cond.cond"

export H3_TOKEN_REDUCTION_BLOCKS=${H3_TOKEN_REDUCTION_BLOCKS:-2:48}
export H3_VAE_BF16=1
export H3_R17_IDENTITY=off
export H3_NATIVE_INT8=1
export H3_LORA="$LORA"
export H3_SIGMA_VIDEO_CSV="1,0.972972973,0.923076923,0.8,0.571428571,0.333333333"

if [ ! -f "$COND" ]; then
  echo "[prod] dumping conditioning once (one TE load)..."
  ./h3 -d "$MODEL" --ref-image "$REF" --dump-cond "$COND" \
    -p "$PROMPT" --width $WIDTH --height $HEIGHT --frames $FRAMES \
    --steps 2 --seed $SEED > "$OUT_DIR/dump_cond.log" 2>&1 || {
      echo "[prod] conditioning dump failed, see $OUT_DIR/dump_cond.log"; exit 1; }
fi

echo "[prod] generating $CLIPS clip(s) in one resident process..."
{
  print -r -- "$PROMPT"
  for _ in $(seq 2 "$CLIPS"); do print -r -- "!again"; done
  print -r -- "!quit"
} | ./h3 -d "$MODEL" --unload-te-after-encode \
      --cond-file "$COND" --ref-image "$REF" \
      --width $WIDTH --height $HEIGHT --frames $FRAMES --steps $STEPS \
      --seed $SEED --token-reduction --layers $LAYERS \
      -o "$OUT_DIR/clip.mp4" > "$OUT_DIR/batch.log" 2>&1

echo "[prod] clips:"
grep -a "Done ->" "$OUT_DIR/batch.log" || tail -5 "$OUT_DIR/batch.log"
echo "[prod] artifacts under $(ls -d /tmp/h3-* 2>/dev/null | tail -1)"
