#!/bin/sh
# Governor-admitted sequential runner for R10 preparation:
#  1) chained emu tail (b0..b45 reuse + block 49 fresh forward, saves
#     chained block_out/block_in bf16 + maps)
#  2) engine final-head evidence dump (cell AC + final taps)
# Each launch re-requests /admit; QUEUE waits 300s (no hard push).
set -u
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
EVID=$REPO/docs/evidence/h3_r10_finalhead_20261202
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
DUMPDIR=/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu
mkdir -p "$EVID"
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
admit() {
  curl -s -m 20 -X POST http://100.82.174.58:8095/admit \
    -H "authorization: Bearer $TOK" -H 'content-type: application/json' \
    -d "{\"job\":\"$1\",\"peak_ram_gb\":$2,\"metal_gb\":$3,\"disk_write_gb\":$4,\"class\":\"heavy\",\"priority\":\"normal\",\"checkpoint_support\":true}" \
  | python3 -c 'import json,sys
try: d=json.load(sys.stdin); print(d.get("verdict","?"))
except Exception: print("ERR")'
}
wait_go() {
  while :; do
    V=$(admit "$1" "$2" "$3" "$4")
    echo "$(date '+%F %T') admit $1 -> $V" >> "$EVID/admission.log"
    [ "$V" = "GO" ] && return 0
    [ "$V" = "DENY" ] && sleep 900 || sleep 300
  done
}
cd "$REPO"
echo "$(date '+%F %T') dispatcher up" >> "$EVID/admission.log"
if [ -f /Volumes/SSD2T/tmp/h3_r09_w/block_49_chained_block_out.bf16.raw ]; then
  echo "$(date '+%F %T') chained tail already done" >> "$EVID/admission.log"
else
  wait_go h3c_r10_chain_tail 63 0 3
  nice "$PY" scripts/emu_blocks_r09.py --blocks 0-45 --tail-last-block 49 \
    --dump-dir "$DUMPDIR" --weights-dir /Volumes/SSD2T/tmp/h3_r08_emu \
    --evidence-dir "$EVID" > "$EVID/chain_tail_run.log" 2>&1
  echo "$(date '+%F %T') TAIL_CHAIN_DONE rc=$?" >> "$EVID/admission.log"
fi
if [ -f /Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu_finalr10/done.txt ]; then
  echo "$(date '+%F %T') final dump already done" >> "$EVID/admission.log"
else
  wait_go h3c_r10_final_dump 65 0 26
  nice sh scripts/r10_finaldump.sh > "$EVID/final_dump_run.log" 2>&1
  echo "$(date '+%F %T') R10_DUMP_DONE rc=$?" >> "$EVID/admission.log"
fi
echo "$(date '+%F %T') DISPATCHER_EXIT" >> "$EVID/admission.log"
