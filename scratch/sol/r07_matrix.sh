#!/bin/bash
# R07 2x2 velocity/sigma matrix + oracle step-dump rerun. Sequential GPU-token chain.
# A: P0 T0 (native) | B: P1 T0 | C: P0 T1 (sigma-axis cond = sd.cpp composite candidate) | D: P1 T1
# All arms pin H3_GGUF_QKV_LAYOUT=identity (R06-verified binding, redline 1).
set -u
cd "$(dirname "$0")/../.." || exit 1
M=docs/evidence/h3_r07_2x2_20261130
D=/Volumes/SSD2T/tmp/h3_r07_dumps
mkdir -p "$M" "$D"
LOG="$M/matrix.log"
echo "=== R07 matrix start $(date '+%F %H:%M:%S') ===" > "$LOG"
echo "swap: $(sysctl -n vm.swapusage) | $(df -m /Volumes/SSD2T | awk 'NR==2{print "SSD free MB: "$4}')" >> "$LOG"

# --- oracle rerun with per-step align dumps ---
rm -rf "$D/oracle"; mkdir -p "$D/oracle"
export SD_TENSOR_DUMP_DIR="$D/oracle"
bash scratch/sol/r02_oracle_sdcli.sh >> "$LOG" 2>&1
echo "oracle_rc=$? $(date '+%F %H:%M:%S')" >> "$LOG"
mv docs/evidence/h3_r02_20261129/r02_oracle_sdcli.mp4 "$M/oracle_dump.mp4" 2>/dev/null
mv docs/evidence/h3_r02_20261129/run_oracle.log "$M/run_oracle_dump.log" 2>/dev/null

# --- our four arms (binding = R06 rowmap fix default; layout not pinned) ---
declare -a ARMS=("AA 0 0" "AB 1 0" "AC 0 1" "AD 1 1")
for spec in "${ARMS[@]}"; do
  set -- $spec
  arm=$1; pm=$2; tm=$3
  echo "--- arm$arm PRED=$pm T_SIGMA=$tm start $(date '+%F %H:%M:%S')" >> "$LOG"
  bash scratch/sol/r06_rowmap.sh "$arm" >> "$M/arm${arm}_stdout.log" 2>&1
  rc=$?
  echo "arm${arm}_rc=$rc $(date '+%F %H:%M:%S')" >> "$LOG"
  for f in docs/evidence/h3_r06_qkv_rowmap_20261130/*${arm}*; do
    [ -e "$f" ] || continue
    base=$(basename "$f"); mv "$f" "$M/$base"
  done
  echo "taps: /Volumes/SSD2T/tmp/h3_r02_dumps/taps_r06_cell_${arm}_cpu" >> "$LOG"
done
echo "matrix_done $(date '+%F %H:%M:%S')" >> "$LOG"
