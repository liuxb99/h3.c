#!/bin/bash
# Chain dispatcher for R08b ref-rope CPU emulation (no Metal; RAM-gated only).
# Polls the same HTTP governor as the engine dispatcher; medium priority so the
# GPU verification run gets first passage. Runs scratch/sol/r08b_refrope_chain.sh
# (resume-safe, per-block checkpoints) on GO, then releases the token.
cd "$(dirname "$0")/../.." || exit 1
EV=docs/evidence/h3_r08_emu_block0_20261201
TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
for i in $(seq 1 400); do
  OUT=$(curl -s -m 20 -X POST -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
      -d '{"job":"h3c_r08b_refrope_chain","peak_ram_gb":6,"disk_write_gb":1.5,"class":"medium","priority":"medium","checkpoint_support":true}' \
      http://100.82.174.58:8095/admit)
  echo "$(date '+%F %H:%M:%S') chain-admit[$i]: $OUT" >> "$EV/gate_dispatch.log"
  if echo "$OUT" | grep -q '"GO"'; then
    echo "$(date '+%F %H:%M:%S') chain GO -> launching r08b_refrope_chain.sh" >> "$EV/gate_dispatch.log"
    bash scratch/sol/r08b_refrope_chain.sh >> "$EV/chain_run.log" 2>&1
    rc=$?
    echo "$(date '+%F %H:%M:%S') chain run rc=$rc" >> "$EV/gate_dispatch.log"
    exit $rc
  fi
  sleep 300
done
echo GATE_TIMEOUT >> "$EV/gate_dispatch.log"
