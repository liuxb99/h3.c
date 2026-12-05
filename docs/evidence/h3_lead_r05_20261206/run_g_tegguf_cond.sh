#!/bin/bash
# Run G: TE-GGUF-loader cond dump for the SAME English prompt as run_f_native,
# so the two TE paths (native fp16 safetensors vs GGUF q5_k_m loader) can be
# cross-validated with tools/cond_diff.py. No video, cond dump only.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/ab_tegguf_cond
mkdir -p "$EV"

PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"

H3_R17_IDENTITY=off H3_COND_MANIFEST_HASH=off \
H3_TE_GGUF_DIR=/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/minimax_h3_te_qwen3vl-q5_k_m.gguf \
H3_GGUF_MODEL=1 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "$PROMPT" \
  --width 256 --height 256 --frames 22 --steps 2 --seed 42 \
  --dump-cond "$EV/tegguf_q5_cond.cond" \
  > "$EV/dump_stdout.log" 2> "$EV/dump_stderr.log"
echo "DUMP_EXIT=$?" | tee "$EV/dump_exit.txt"
echo "G_DONE"
