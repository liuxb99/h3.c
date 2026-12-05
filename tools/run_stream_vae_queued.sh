#!/bin/bash
# Queue the Metal decode-equivalence test until the Governor says ALLOW,
# run it once, record evidence, then exit. Never touches Strata.
set -u
cd "$(dirname "$0")/.."
TOK=$(grep -o '"token": "[^"]*"' /Users/cyliu99/AI/workbench/governor/rgov.json | head -1 | cut -d'"' -f4)
JOB=h3_stream_video_vae_test
EV_DIR=docs/evidence/h3_r11_stream
mkdir -p "$EV_DIR"
LOG="$EV_DIR/stream_vae_test_$(date +%Y%m%d_%H%M%S).log"
DEADLINE=$(( $(date +%s) + 3 * 3600 ))
while :; do
  RESP=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
    -H 'content-type: application/json' \
    -d "{\"job\":\"$JOB\",\"peak_ram_gb\":2,\"peak_metal_gb\":11,\"priority\":\"low\"}" \
    http://127.0.0.1:8095/admit)
  VERDICT=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
  echo "$(date '+%F %T') admit=$VERDICT $RESP" >> "$LOG"
  [ "$VERDICT" = "ALLOW" ] && break
  [ "$(date +%s)" -ge "$DEADLINE" ] && { echo "BLOCKED_RESOURCE: governor kept queueing for 3h" >> "$LOG"; exit 2; }
  sleep 240
done
/usr/bin/time -p ./h3_stream_video_vae_test /Volumes/SSD2T/models/AI-h3-metal-MiniMax-H3 full >> "$LOG" 2>&1
RC=$?
echo "test exit=$RC" >> "$LOG"
curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
  -H 'content-type: application/json' -d "{\"id\":\"$JOB\"}" \
  http://127.0.0.1:8095/unregister >> "$LOG"
curl -s -m 10 -H "Authorization: Bearer $TOK" http://127.0.0.1:8095/status >> "$LOG"
exit $RC
