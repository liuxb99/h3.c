#!/bin/sh
# farm_te_hf.sh — present the MiniMax-H3 TE weights in plain HF layout via
# symlinks only (no data copy). Provenance: the official bf16 TE shards live
# at $SRC (MiniMaxAI/MiniMax-H3 FL2VA text_encoder, 14/14 sha-collided with
# upstream oids per docs/research/production_assets_audit_20261205.md §2).
# The Comfy FL2VA/text_encoder dir is a hardlink farm of the same inodes.
#
# Output: $DST (default /Volumes/SSD2T/models/MiniMax-H3-gguf/TE/farm)
#   config.json chat_template.json tokenizer* vocab.json merges.txt
#   preprocessor_config.json video_preprocessor_config.json
#   model.safetensors.index.json model-000NN-of-00014.safetensors (symlinks)
set -eu
SRC=${1:-/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder}
DST=${2:-/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/farm}
[ -f "$SRC/config.json" ] || { echo "SRC missing config.json: $SRC"; exit 1; }
grep -q '"architectures": \[' "$SRC/config.json" && grep -qi qwen3_vl "$SRC/config.json" \
  || { echo "SRC is not qwen3_vl HF layout"; exit 1; }
mkdir -p "$DST"
for f in config.json chat_template.json tokenizer.json tokenizer_config.json \
         vocab.json merges.txt preprocessor_config.json \
         video_preprocessor_config.json model.safetensors.index.json \
         model-*.safetensors model.safetensors-*; do
    [ -e "$SRC/$f" ] || continue
    ln -sf "$SRC/$f" "$DST/$f"
done
echo "farm ready: $DST ($(ls "$DST" | wc -l | tr -d ' ') entries, symlinks only)"
