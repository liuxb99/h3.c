#!/bin/bash
# Queue the R23 low-memory decode equivalence runs until the Governor says
# ALLOW: default (full-frame retained) decode, then H3_VAE_LOW_MEM=1 tiled/
# streamed decode on the same model, same frames — outputs must be identical.
# Never touches Strata.
set -u
cd "$(dirname "$0")/.."
TOK=$(python3 -c 'import json;print(json.load(open("/Users/cyliu99/AI/workbench/governor/rgov.json"))["token"])')
MODEL_ROOT=/Users/cyliu99/AI/h3c_mac_20261125/model_native
JOB=h3_r23_solvae_lowmem
EV_DIR=docs/evidence/h3_r23_solvae
mkdir -p "$EV_DIR"
LOG="$EV_DIR/stream_lowmem_$(date +%Y%m%d_%H%M%S).log"
DEADLINE=$(( $(date +%s) + 3 * 3600 ))
while :; do
  RESP=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
    -H 'content-type: application/json' \
    -d "{\"job\":\"$JOB\",\"peak_ram_gb\":10,\"peak_metal_gb\":11,\"priority\":\"low\"}" \
    http://127.0.0.1:8095/admit)
  VERDICT=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
  echo "$(date '+%F %T') admit=$VERDICT $RESP" >> "$LOG"
  [ "$VERDICT" = "ALLOW" ] && break
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "BLOCKED_RESOURCE: governor kept queueing for 3h" >> "$LOG"; exit 2; }
  sleep 240
done
echo "=== default decode ===" >> "$LOG"
/usr/bin/time -p ./h3_stream_video_vae_test "$MODEL_ROOT" full >> "$LOG" 2>&1
RC1=$?
echo "default exit=$RC1" >> "$LOG"
echo "=== H3_VAE_LOW_MEM=1 streamed decode ===" >> "$LOG"
H3_VAE_LOW_MEM=1 /usr/bin/time -p ./h3_stream_video_vae_test "$MODEL_ROOT" full >> "$LOG" 2>&1
RC2=$?
echo "lowmem exit=$RC2" >> "$LOG"
curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
  -H 'content-type: application/json' -d "{\"id\":\"$JOB\"}" \
  http://127.0.0.1:8095/unregister >> "$LOG"
exit $(( RC1 | RC2 ))
