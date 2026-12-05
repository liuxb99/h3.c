#!/bin/sh
# quantize_te_ladder.sh — reproducible TE-side GGUF ladder build for h3-unified R06.
#   1) HF (bf16 safetensors, arch Qwen3VLForConditionalGeneration) -> F16 GGUF (text side)
#   2) F16 GGUF -> Q5_K_M -> Q4_K_M  (llama-quantize from a llama.cpp prebuilt release)
#   3) optional: --mmproj pass -> vision tower F16 companion (mmproj-*.gguf)
# Naming convention (house, aligned with DiT-side minimax_h3_fl2va_pruned-<tier>.gguf):
#   minimax_h3_te_qwen3vl-<tier>.gguf   (tier = f16 | q5_k_m | q4_k_m)
#   mmproj-minimax_h3_te_qwen3vl-f16.gguf (vision companion)
# Heavy steps run under nice(10); the governor admission gate (scripts/admit.py)
# must be requested by the CALLER before invoking this script.
#
# Env:
#   TE_SRC   HF dir (default official: /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder)
#   OUT_DIR  default /Volumes/SSD2T/models/MiniMax-H3-gguf/TE
#   LLAMA_DIR  dir containing llama-quantize (prebuilt release bin)
#   CONVERT_PY python with torch+numpy, PYTHONPATH set to matching llama.cpp gguf-py
#   TIERS  space list, default "Q5_K_M Q4_K_M"
set -eu
TE_SRC=${TE_SRC:-/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder}
OUT_DIR=${OUT_DIR:-/Volumes/SSD2T/models/MiniMax-H3-gguf/TE}
LLAMA_DIR=${LLAMA_DIR:?set LLAMA_DIR to dir containing llama-quantize}
CONVERT_PY=${CONVERT_PY:?set CONVERT_PY (python + torch, PYTHONPATH=llama.cpp/gguf-py)}
CONVERT_SCRIPT=${CONVERT_SCRIPT:?set CONVERT_SCRIPT path to convert_hf_to_gguf.py}
TIERS=${TIERS:-"Q5_K_M Q4_K_M"}
BASE=minimax_h3_te_qwen3vl
mkdir -p "$OUT_DIR"
command -v nice >/dev/null && NICE="nice -n 10" || NICE=""

if [ ! -f "$OUT_DIR/$BASE-f16.gguf" ]; then
  echo "[1/3] convert HF -> F16 GGUF (text side)"
  $NICE "$CONVERT_PY" "$CONVERT_SCRIPT" "$TE_SRC" \
      --outfile "$OUT_DIR/$BASE-f16.gguf" --outtype f16
else
  echo "[1/3] F16 exists, skipping convert"
fi

echo "[2/3] mmproj (vision tower) F16 companion"
if [ ! -f "$OUT_DIR/mmproj-$BASE-f16.gguf" ]; then
  $NICE "$CONVERT_PY" "$CONVERT_SCRIPT" "$TE_SRC" \
      --outfile "$OUT_DIR/mmproj-$BASE-f16.gguf" --outtype f16 --mmproj
else
  echo "  exists, skip"
fi

for T in $TIERS; do
  L=$(echo "$T" | tr 'A-Z' 'a-z')
  if [ -f "$OUT_DIR/$BASE-$L.gguf" ]; then echo "[3/3] $T exists, skip"; continue; fi
  echo "[3/3] quantize $T"
  # positional form: llama-quantize in.gguf out.gguf TIER [nthreads]
  $NICE "$LLAMA_DIR/llama-quantize" "$OUT_DIR/$BASE-f16.gguf" \
      "$OUT_DIR/$BASE-$L.gguf" "$T" 8
done

echo "[4/4] sha256 manifest"
( cd "$OUT_DIR" && shasum -a 256 "$BASE"*.gguf mmproj-"$BASE"*.gguf > te_gguf_sha256.txt )
cat "$OUT_DIR/te_gguf_sha256.txt"
