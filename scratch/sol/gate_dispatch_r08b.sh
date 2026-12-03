#!/bin/bash
# Gated dispatcher for R08b refrope verification run.
# Polls the memory governor every 300s; launches r08b_refrope.sh only on GO.
# Never forces past the gate (panic doctrine + user rule8: no forced dispatch).
cd "$(dirname "$0")/../.." || exit 1
EV=docs/evidence/h3_r08_emu_block0_20261201
TOKEN=$(python3 -c "import json;print(json.load(open('$HOME/AI/workbench/governor/rgov.json'))['token'])")
POLLS="${POLLS:-36}"  # 3h cap -> honest BLOCKED_RESOURCE (2026-12-04: no infinite queue; patrol re-arms)
for i in $(seq 1 $POLLS); do
  V=$(curl -s -m 20 -X POST -H "authorization: Bearer $TOKEN" -H 'content-type: application/json' \
      -d '{"job":"h3c_r08b_refrope_verify","peak_ram_gb":30,"peak_metal_gb":45,"disk_write_gb":0.2,"concurrency_class":"heavy","priority":"high","checkpoint_support":true}' \
      http://100.82.174.58:8095/admit)
  echo "$(date '+%F %H:%M:%S') admit[$i]: $V"
  echo "$(date '+%F %H:%M:%S') admit[$i]: $V" >> "$EV/gate_dispatch.log"
  if echo "$V" | grep -q '"GO"'; then
    echo "$(date '+%F %H:%M:%S') GO -> launching r08b_refrope.sh"
    bash scratch/sol/r08b_refrope.sh
    rc=$?
    echo "run rc=$rc at $(date '+%F %H:%M:%S')"
    exit $rc
  fi
  sleep 300
done
echo "BLOCKED_RESOURCE: engine arm no GO in ${POLLS} polls — Strata resident is legitimate; research adapts, Strata never yields"
