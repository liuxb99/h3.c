#!/bin/bash
# R08b timeshared CPU emulation arm v2 (patrol 2026-12-04 06:2x).
# Why v2: v1 (chain_timeshare_r08b.sh) carried phantom deps from another context —
#   MODEL=/Volumes/SSD2T/models/qwen3-vl-8b-instruct-q4_0.gguf (missing), fold prompt
#   scratch/sol/fold_block.txt + fold_block_grammar.txt (never existed in repo),
#   scripts/chain_r08_03.py + scratch/sol/torch_embed (never existed), and used $MODEL
#   as the executable. Even on GO, v1's fold/emu payloads could not produce markers.
# v2 wires the CERTIFIED toolchain instead: scratch/sol/r08b_refrope_chain.sh (per-block
#   IQ1_S fold-then-release + scripts/emu_blocks_r09.py NumPy ladder vs AC step0 taps,
#   oracle --emu-tables, resume-safe via refchain/b{i}.npy). One block per admit verdict,
#   marker honesty: folded/emu markers written ONLY after the payload's chain-complete
#   line AND >=13 csv rows for that block with zero DIVERGE. Never touches Strata.
# Pilot scope: blocks 0..8 (block0-evidence phase). CPU-only, ~6GB peak per block.
set -uo pipefail
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c || exit 1
TOK=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
G="${G:-http://100.82.174.58:8095}"
OUT=docs/evidence/h3_r08_emu_block0_20261203
mkdir -p "$OUT"
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
CSV=/Volumes/SSD2T/tmp/h3_r09_wcheck/r09_refrope_chain.csv
REF=/Volumes/SSD2T/tmp/h3_r08_emu/refchain
mkdir -p "$REF"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OMP_WAIT_POLICY=passive
export OTEL_SDK_DISABLED=true HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TORCHBLAS_NUM_THREADS=8 TORCH_NUM_INTEROP_THREADS=1 TOKENIZERS_PARALLELISM=false
DONE=1
for B in 0 1 2 3 4 5 6 7 8; do
  grep -q "^chain_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null && { echo "SKIP b$B (marker)"; continue; }
  GO=0
  for i in $(seq 1 30); do
    V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer $TOKEN" -H content-type:application/json \
        -d "{\"job\":\"r08b_chain_block$B\",\"peak_ram_gb\":6,\"concurrency_class\":\"medium\",\"priority\":\"normal\"}" | jq -r '.verdict')
    if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then GO=1; break; fi
    sleep 120
  done
  if [ "$GO" != 1 ]; then echo "BLOCKED_RESOURCE chain b$B (honest; Strata keeps resources)"; DONE=0; continue; fi
  nice scratch/sol/r08b_refrope_chain.sh "$B" "$B" > "$OUT/timeshare_b$B.log" 2>&1
  NROW=$(grep -c "^$B," "$CSV" 2>/dev/null || echo 0)
  NDIV=$(awk -F, -v b="$B" '$1==b && $NF=="DIVERGE"' "$CSV" 2>/dev/null | wc -l | tr -d ' ')
  if grep -q "R08B_CHAIN_DONE" "$OUT/timeshare_b$B.log" && [ -f "$REF/b$B.npy" ] && [ "$NROW" -ge 13 ] && [ "$NDIV" = "0" ]; then
    echo "folded_block=$B" >> "$OUT/logs_emu.txt"
    echo "emu_block=$B" >> "$OUT/logs_emu.txt"
    echo "chain_block=$B" >> "$OUT/logs_emu.txt"
    echo "CHAIN_OK b$B rows=$NROW $(date '+%F %T')"
  else
    echo "CHAIN_INCOMPLETE b$B rows=$NROW diverge=$NDIV (no marker written)"
    DONE=0
  fi
done
if [ "$DONE" = 1 ]; then
  cp -f "$CSV" "$OUT/r09_refrope_chain_pilot.csv" 2>/dev/null
  # velocity closure only makes sense with the FINAL block output (b49); pilot
  # closure is the per-stage csv vs AC taps (13 stages x blocks 0..8, zero DIVERGE).
  if [ -f "$REF/b49.npy" ]; then
    nice "$PY" scripts/r08b_head_emu.py --b49 "$REF/b49.npy" --out-json "$OUT/head_emu_refrope.json" >> "$OUT/head_emu_closure.log" 2>&1 || true
  fi
  echo "ALL_BLOCKS_DONE timeshare-v2"
else
  echo "BLOCKED_RESOURCE timeshare-v2 incomplete (Strata resident, honest)"; exit 1
fi
