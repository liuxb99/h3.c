#!/bin/bash
# R41-A1: f16-TE cond dump (English bridge prompt, layer-50 raw contract).
# The f16 GGUF holds bf16-source weights losslessly (bf16->f16 is exact;
# f32 upcast tensors exact) — the closest the engine can get to the oracle's
# own bf16-TE cond for the controlled velocity comparison.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/r41
mkdir -p "$EV"
date +%s > "$EV/t_a1_start.txt"
sysctl vm.swapusage > "$EV/swap_a1_before.txt"
H3_R17_IDENTITY=off H3_COND_MANIFEST_HASH=off \
H3_TE_GGUF_DIR=/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/minimax_h3_te_qwen3vl-f16.gguf \
H3_GGUF_MODEL=1 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light" \
  --width 256 --height 256 --frames 25 --steps 2 --seed 42 \
  --dump-cond "$EV/f16_l50_cond.cond" \
  > "$EV/a1_stdout.log" 2> "$EV/a1_stderr.log"
echo "A1_EXIT=$?" | tee "$EV/a1_exit.txt"
date +%s > "$EV/t_a1_end.txt"
sysctl vm.swapusage > "$EV/swap_a1_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_a1_after.json"
echo "A1_DONE"
