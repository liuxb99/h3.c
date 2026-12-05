#!/bin/bash
# Timeshared low-memory chain runner for R08b (2026-12-04 directive).
# Per block: ask /admit -> GO -> run only that block -> checkpoint persists -> re-ask next block.
# Never runs two blocks on one verdict. Never touches Strata. Resumable from marker files.
set -uo pipefail
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c
set -a; . .env; set +a
TOK=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
G="${G:-http://100.82.174.58:8095}"  # governor admit endpoint (engine arm same host)
OUT=docs/evidence/h3_r08_emu_block0_20261203
mkdir -p "$OUT"  # patrol fix 2026-12-04: redirect targets must exist
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
MODEL=/Volumes/SSD2T/models/qwen3-vl-8b-instruct-q4_0.gguf
DUMP=/Volumes/SSD2T/tmp/h3_r08_emu_ACref
PYTORCH_T=/Users/cyliu99/.venvs/h3c-emu/lib/python3.12/site-packages/torch/lib/libtorch_cpu.dylib
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export OTEL_SDK_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHBLAS_NUM_THREADS=8 TORCH_NUM_INTEROP_THREADS=1 TOKENIZERS_PARALLELISM=false
export OMP_WAIT_POLICY=passive
NEED_FOLD(){ grep -q 'folded_block=[^0]' "$1/logs_emu.txt" 2>/dev/null && return 1 || true; }
for B in 1 2 3 4 5 6 7 8; do
  # fold?
  if ! grep -q "^folded_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null; then
    GO=0
    for i in $(seq 1 30); do
      V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer $TOK" -H content-type:application/json \
          -d "{\"job\":\"r08b_emu_fold_block$B\",\"peak_ram_gb\":3,\"concurrency_class\":\"light\",\"priority\":\"normal\"}" | jq -r '.verdict')
      if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then GO=1; break; fi
      sleep 120
    done
    [ "$GO" = 1 ] || { echo "BLOCKED_RESOURCE fold b$B (honest; Strata keeps resources)"; continue; }
    "$MODEL" --embed-file "$PYTORCH_T" -p scratch/sol/fold_block.txt --temp 0 --seed 1234 --predict 4096 --jinja --grammar-file scratch/sol/fold_block_grammar.txt -cf "$DUMP/block$B.safetensors" > "$OUT/fold_b$B.log" 2>&1
  fi
  # emu?
  if ! grep -q "^emu_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null; then
    GO=0
    for i in $(seq 1 30); do
      V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer $TOK" -H content-type:application/json \
          -d "{\"job\":\"r08b_emu_step_block$B\",\"peak_ram_gb\":6,\"concurrency_class\":\"medium\",\"priority\":\"normal\"}" | jq -r '.verdict')
      if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then GO=1; break; fi
      sleep 120
    done
    [ "$GO" = 1 ] || { echo "BLOCKED_RESOURCE emu b$B (honest; Strata keeps resources)"; continue; }
    timeout 14400 "$PY" scripts/chain_r08_03.py "$B" --steps fold --steps emu --dump-dir "$DUMP" --outdir "$OUT" --model "$MODEL" --embed-dir scratch/sol/torch_embed \
      > "$OUT/timeshare_block$B.log" 2>&1
  fi
done
DONE=1
for B in 1 2 3 4 5 6 7 8; do
  grep -q "^folded_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null || { echo "INCOMPLETE b$B fold"; DONE=0; }
  grep -q "^emu_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null || { echo "INCOMPLETE b$B emu"; DONE=0; }
done
if [ "$DONE" = 1 ]; then echo "ALL_BLOCKS_DONE timeshare"; else echo "BLOCKED_RESOURCE timeshare incomplete (Strata resident, honest)"; exit 1; fi
