#!/bin/bash
# One isolated Q4_K run only, with the user's scoped approval. The measured
# matching IQ1_S normal control is R99; this script does not rerun it.
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test "${H3_R100_ONE_Q4K_APPROVED:-0}" = 1
test "$(cat .local-r99-normal/engine.exit)" -eq 0
case "${H3_GGUF_QKV_LAYOUT:-identity}" in identity) ;; *) exit 2 ;; esac
export H3_DIT_NATIVE_Q4K_DIAG=1 H3_GGUF_QKV_LAYOUT=identity
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22
export H3_R83_OUT="$PWD/.local-r100-q4k-once"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1 H3_PIKA_TIME_SILU_FP32=1 H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_PIKA_RAW_HEAD_AUDIT=1
export H3_FL2VA_NEUTRAL_VISION_DIAG=0 H3_DISPATCH_TRACE=1
unset H3_GGUF_MODEL H3_GGUF_IQ1S_SHADERS H3_VISION_AUDIT_DIR
export H3_DUMP_STEPS=0 H3_DUMP_BLOCKS=0 H3_DUMP_ALL=0
export H3_DUMP_TAPS='step0*,e*' H3_DUMP_QUOTA_GB=.30 H3_DUMP_MIN_FREE_GB=50
export H3_DUMP_DIR="$H3_R83_OUT-taps"
# Enforce same model input/recipe and keep scope under the verified R83
# guard. Change only the pinned quantized DiT pathname and poll faster.
test ! -e "$H3_R83_OUT"
mkdir "$H3_DUMP_DIR"
fixture="$H3_DUMP_DIR/guarded-replay.sh"
sed -e 's|minimax_h3_fl2va_pruned-IQ1_S.gguf|minimax_h3_fl2va_pruned-Q4_K.gguf|' \
    -e 's/^  sleep 6$/  sleep 2/' -e 's/bad>=2/bad>=1/' \
    docs/evidence/dot_r83/replay.sh > "$fixture"
test "$(grep -c '^GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-Q4_K.gguf$' "$fixture")" -eq 1
bash "$fixture"
