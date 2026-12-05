#!/bin/bash
# R08b ref-rope chained full-50 emu: AC step0 inputs, ORACLE rope tables
# (--emu-tables), engine mod/row_map taps, per-block GGUF IQ1_S fold then
# release (rule 4). Chain handoff via --prev-out/--save-final npys.
# Resume-safe: existing refchain/b{i}.npy are skipped (prev must exist).
#   usage: r08b_refrope_chain.sh [block_from block_to]
set -u
H3C=/Users/cyliu99/AI/h3c_mac_20261125/h3c
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
DUMP=/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu
WROOT=/Volumes/SSD2T/tmp/h3_r08b_w
OUT=/Volumes/SSD2T/tmp/h3_r08_emu/refchain
CSV=/Volumes/SSD2T/tmp/h3_r09_wcheck/r09_refrope_chain.csv
mkdir -p "$WROOT" "$OUT"
LO=${1:-0}; HI=${4:-49}
for i in $(seq "$LO" "${2:-49}"); do
  if [ -f "$OUT/b$i.npy" ]; then echo "CHAIN_SKIP b$i exists"; continue; fi
  if [ $i -gt 0 ] && [ ! -f "$OUT/b$((i-1)).npy" ]; then echo "R08B_FAIL missing_prev b$((i-1))"; exit 1; fi
  W=$WROOT/b$i; mkdir -p "$W"
  nice "$H3C/tools/h3_gguf_dump" "$GGUF" --dump "$W" "blocks.$i." >/dev/null 2>&1 || { echo "R08B_FAIL fold b$i"; exit 1; }
  PREV=""
  if [ $i -gt 0 ]; then PREV="--prev-out $OUT/b$((i-1)).npy"; fi
  nice "$PY" "$H3C/scripts/emu_blocks_r09.py" --block "$i" --w-dir "$W" --dump-dir "$DUMP" --emu-tables $PREV --save-final "$OUT/b$i.npy" --csv "$CSV" || { echo "R08B_FAIL emu b$i"; exit 1; }
  rm -rf "$W"
  echo "CHAIN_B$i done $(date +%H:%M:%S)"
done
cp -f "$OUT/b49.npy" /Volumes/SSD2T/tmp/h3_r08_emu/refrope_b49_out.npy 2>/dev/null
echo "R08B_CHAIN_DONE blocks=$LO..${2:-49} csv=$CSV"
