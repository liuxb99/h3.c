#!/bin/bash
# R09 driver: for each DiT block, stream-dequant its GGUF weights (certified
# CPU tool, bit-identical to R08 W per blocks_0 cmp), run the NumPy oracle
# ladder vs engine step0 taps, then free the block weights (per-layer release,
# rule 4). CPU-only; run with the r09 dump dir once R08b GO passes the gate.
#   usage: r09_blocks.sh <dump_dir> <csv> [block_from block_to]
set -u
H3C=/Users/cyliu99/AI/h3c_mac_20261125/h3c
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
WROOT=/Volumes/SSD2T/tmp/h3_r09_w
DUMP=${1:?dump_dir}
CSV=${2:?csv}
LO=${3:-0}; HI=${4:-49}
EMU_TABLES=""
# oracle tables apply only to reference-rope runs (dir names contain 'refrope')
case "$DUMP" in *refrope*) EMU_TABLES="--emu-tables";; esac
for i in $(seq "$LO" "$HI"); do
  W=$WROOT/b$i; mkdir -p "$W"
  # shared tables (rope cos/sin tables come from dump dir; weights only)
  nice "$H3C/tools/h3_gguf_dump" "$GGUF" --dump "$W" "blocks.$i." 2>&1 | grep -c dumped
  nice "$PY" "$H3C/scripts/emu_blocks_r09.py" --block "$i" --w-dir "$W" --dump-dir "$DUMP" $EMU_TABLES --csv "$CSV" || { echo "R09_FAIL block=$i"; exit 1; }
  rm -rf "$W"
done
echo "R09_BLOCKS_DONE blocks=$LO..$HI csv=$CSV"
