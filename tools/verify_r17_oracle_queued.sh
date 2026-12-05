#!/bin/bash
# R17 oracle+e2e governor-queued validation (follows docs/research/h3_r17_te_lifecycle_20261205.md §4).
# Governor contract mirrors wt-h3c-unif/tools/verify_stream_e2e_queued.sh: POST /admit with bearer token.
# Never touches Strata.
set -u
cd "$(dirname "$0")/.."
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")  # NOTE: grep '"token": ' also matches board_token — JSON read is mandatory
OUT=/Users/cyliu99/AI/evidence/r17_oracle_$(date +%Y%m%d_%H%M)
mkdir -p "$OUT"; LOG="$OUT/queue.log"
TEORACLE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA
PRUNED=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
P="一位身穿青色古裝的女子在小橋流水邊起舞"
DEADLINE=$(( $(date +%s) + 16 * 3600 ))
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

wait_admit() { # $1=job $2=ram_gb $3=metal_gb
  while :; do
    RESP=$(curl -s -m 10 -X POST      -H "Authorization: Bearer $TOK" \
      -H 'content-type: application/json' \
      -d "{\"job\":\"$1\",\"peak_ram_gb\":$2,\"peak_metal_gb\":$3,\"priority\":\"low\"}" \
      http://127.0.0.1:8095/admit)
    VERDICT=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
    say "admit $1=$VERDICT"
    [ "$VERDICT" = ALLOW ] && return 0
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED_RESOURCE: 16h window expired"; return 2; }
    sleep 240
  done
}

say "=== R17 oracle waiter start ==="
wait_admit h3_r17_oracle_dump 12 66 || exit 2
{ /usr/bin/time -l ./h3 -d "$TEORACLE" --preview-only -p "$P" --dump-cond "$OUT/C_oracle.cond"; } >> "$OUT/oracle_dump.log" 2>&1
RC=$?
if [ $RC -ne 0 ] || [ ! -s "$OUT/C_oracle.cond" ]; then say "oracle dump FAILED rc=$RC (see oracle_dump.log)"; exit 3; fi
say "C_oracle written: $(ls -la "$OUT/C_oracle.cond" | awk '{print $5}') bytes"
python3 tools/cond_diff.py "$OUT/C_oracle.cond" "$OUT/C_oracle.cond" > "$OUT/selfdiff.txt" 2>&1
say "selfdiff rc=$? (expect bit-identical)"

wait_admit h3_r17_e2e_condfile 8 8 || exit 2
{ /usr/bin/time -l ./h3 -d "$TEORACLE" --cond-file "$OUT/C_oracle.cond" --gguf "$PRUNED" --width 640 --height 352 --frames 4 --steps 2 --seed 42 -o "$OUT/e2e_condfile.mp4"; } >> "$OUT/e2e_condfile.log" 2>&1
say "e2e_condfile rc=$?"
wait_admit h3_r17_e2e_baseline 8 8 || exit 2
{ /usr/bin/time -l ./h3 -d "$TEORACLE" --gguf "$PRUNED" --width 640 --height 352 --frames 4 --steps 2 --seed 42 -o "$OUT/e2e_baseline.mp4"; } >> "$OUT/e2e_baseline.log" 2>&1
say "e2e_baseline rc=$?"
grep -h 'TE lifecycle' "$OUT"/*.log > "$OUT/rss_lines.txt" 2>/dev/null
say "=== DONE (evidence: $OUT) ==="
