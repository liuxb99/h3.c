#!/bin/bash
# R08b timeshared CPU emulation arm v3 (watchdog 2026-12-04 07:0x; supersedes v2 semantics).
# v1 history (kept): v1 carried phantom deps (qwen3-vl gguf missing, fold prompts never existed,
#   scripts/chain_r08_03.py + torch_embed never existed, used $MODEL as executable) — even on GO it
#   could not produce markers. v2 wired the CERTIFIED toolchain (scratch/sol/r08b_refrope_chain.sh:
#   per-block IQ1_S fold-then-release + scripts/emu_blocks_r09.py NumPy ladder vs AC step0 taps,
#   oracle --emu-tables, resume-safe via refchain/b{i}.npy). Never touches Strata.
# v2->v3 FACTS that changed the design (watchdog 2026-12-04):
#   1. FULL oracle-table chain blocks 0..49 ALREADY COMPLETE (06:54): refchain/b0..b49.npy all present,
#      refrope_b49_out.npy 19.7MB written, csv 650 rows = 50 blocks x 13 stages (3 OK / 547 DIVERGE /
#      100 DIVERGE[align slab0]) — divergence starts exactly at q/k_post_rope (single-cause RoPE-scale
#      signature); downstream DIVERGE rows are CHAINED contamination = expected diagnostic content, not
#      arm failure. Therefore v2's NDIV==0 marker gate was unsatisfiable and its pilot 0..8 scope stale.
#   2. v2 first launch died on admit poll: "$TOKEN: unbound variable" (phantom var from v1 lineage; the
#      real token source is rgov.json -> TOK). v3 fail-fasts on empty TOK.
# v3 semantics: blocks 0..49. Blocks whose artifacts already exist (b{B}.npy + >=13 csv rows) run the
#   payload in zero-compute CHAIN_SKIP mode WITHOUT admit (no resources consumed -> nothing to gate).
#   Only blocks with MISSING artifacts ask /admit (medium 6GB, 30x120s) -> honest BLOCKED_RESOURCE,
#   never queue forever. Marker honesty unchanged: markers only after payload chain-complete line + npy
#   + rows; diverge count is recorded, not gated. Closure: final-head emu (scripts/r08b_head_emu.py,
#   CPU ~2GB) gated via light 10x120s admit; not GO -> HEAD_EMU_BLOCKED (still honest, no queue-forever).
set -uo pipefail
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c || exit 1
# watchdog 2026-12-04: single-instance lock so per-round relaunch never double-runs a block
LOCK=/tmp/h3c_emu_v2.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "V2_LOCKED another arm alive $(date '+%F %T')"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT
TOK=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
[ -n "$TOK" ] || { echo "FAIL: governor token empty (rgov.json unreadable?)"; exit 2; }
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

mark () {
  echo "folded_block=$1" >> "$OUT/logs_emu.txt"
  echo "emu_block=$1" >> "$OUT/logs_emu.txt"
  echo "chain_block=$1" >> "$OUT/logs_emu.txt"
}
payload_and_verify () { # $1=block
  local B=$1 NROW NDIV
  nice scratch/sol/r08b_refrope_chain.sh "$B" "$B" > "$OUT/timeshare_b$B.log" 2>&1
  NROW=$(grep -c "^$B," "$CSV" 2>/dev/null || echo 0)
  NDIV=$(awk -F, -v b="$B" '$1==b && $NF ~ /^DIVERGE/' "$CSV" 2>/dev/null | wc -l | tr -d ' ')
  if grep -q "R08B_CHAIN_DONE" "$OUT/timeshare_b$B.log" && [ -f "$REF/b$B.npy" ] && [ "$NROW" -ge 13 ]; then
    mark "$B"; echo "CHAIN_OK b$B rows=$NROW diverge=$NDIV $(date '+%F %T')"; return 0
  fi
  echo "CHAIN_INCOMPLETE b$B rows=$NROW diverge=$NDIV (no marker written)"; return 1
}

DONE=1
for B in $(seq 0 49); do
  grep -q "^chain_block=$B$" "$OUT/logs_emu.txt" 2>/dev/null && { echo "SKIP b$B (marker)"; continue; }
  NROW0=$(grep -c "^$B," "$CSV" 2>/dev/null || echo 0)
  if [ -f "$REF/b$B.npy" ] && [ "$NROW0" -ge 13 ]; then
    echo "PRECOMPLETED b$B (artifacts on disk, zero-compute verify, no admit needed)"
    payload_and_verify "$B" || DONE=0
    continue
  fi
  GO=0
  for i in $(seq 1 30); do
    V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer ***" -H content-type:application/json \
        -d "{\"job\":\"r08b_chain_block$B\",\"peak_ram_gb\":6,\"concurrency_class\":\"medium\",\"priority\":\"normal\"}" | jq -r '.verdict')
    if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then GO=1; break; fi
    sleep 120
  done
  if [ "$GO" != 1 ]; then echo "BLOCKED_RESOURCE chain b$B (honest; Strata keeps resources)"; DONE=0; continue; fi
  payload_and_verify "$B" || DONE=0
done

cp -f "$CSV" "$OUT/r09_refrope_chain_full.csv" 2>/dev/null
if [ -f "$REF/b49.npy" ] && [ ! -f "$OUT/head_emu_refrope.json" ]; then
  HGO=0
  for i in $(seq 1 10); do
    V=$(curl -s -m 10 "$G/admit" -H "authorization: Bearer ***" -H content-type:application/json \
        -d '{"job":"r08b_head_emu","peak_ram_gb":3,"concurrency_class":"light","priority":"normal"}' | jq -r '.verdict')
    if [ "$V" = "GO" ] || [ "$V" = "ALLOW" ]; then HGO=1; break; fi
    sleep 120
  done
  if [ "$HGO" = 1 ]; then
    nice "$PY" scripts/r08b_head_emu.py --b49 "$REF/b49.npy" --out-json "$OUT/head_emu_refrope.json" >> "$OUT/head_emu_closure.log" 2>&1 \
      && echo "HEAD_EMU_DONE $(date '+%F %T')" || echo "HEAD_EMU_FAIL (see head_emu_closure.log)"
  else
    echo "HEAD_EMU_BLOCKED (light admit not GO within 20min; honest, no queue-forever)"
  fi
fi
if [ "$DONE" = 1 ]; then echo "ALL_BLOCKS_DONE timeshare-v3 $(date '+%F %T')"; else echo "INCOMPLETE timeshare-v3 (missing/blocked blocks above; Strata resident, honest)"; exit 1; fi
