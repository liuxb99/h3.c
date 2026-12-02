#!/bin/sh
# R10 final-head evidence dump runner (governor-gated).
# Chain stats already complete (r09_ac_stats_chained.csv 50/50); this run only
# adds engine-internal final-head taps (norm/mod/map/weights) on the same
# cell-AC input. Re-admits before launch; QUEUE waits 300s.
set -u
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
EVID=$REPO/docs/evidence/h3_r10_finalhead_20261202
DONE=/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu_finalr10/done.txt
mkdir -p "$EVID"
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
echo "$(date '+%F %T') dispatcher up" >> "$EVID/admission.log"
if [ -f "$DONE" ]; then
  echo "$(date '+%F %T') dump already done" >> "$EVID/admission.log"
  echo "$(date '+%F %T') DISPATCHER_EXIT" >> "$EVID/admission.log"
  exit 0
fi
cd "$REPO"
while :; do
  V=$(curl -s -m 20 -X POST http://100.82.174.58:8095/admit \
    -H "authorization: Bearer $TOK" -H 'content-type: application/json' \
    -d '{"job":"h3c_r10_final_dump","peak_ram_gb":10,"metal_gb":65,"disk_write_gb":26,"class":"heavy","priority":"normal","checkpoint_support":true}' \
    | python3 -c 'import json,sys
try: print(json.load(sys.stdin).get("verdict","?"))
except Exception: print("ERR")')
  echo "$(date '+%F %T') admit r10_final_dump -> $V" >> "$EVID/admission.log"
  [ "$V" = "GO" ] && break
  [ "$V" = "DENY" ] && sleep 900 || sleep 300
done
nice sh scripts/r10_finaldump.sh > "$EVID/final_dump_run.log" 2>&1
echo "$(date '+%F %T') R10_DUMP_DONE rc=$?" >> "$EVID/admission.log"
echo "$(date '+%F %T') DISPATCHER_EXIT" >> "$EVID/admission.log"
