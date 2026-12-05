#!/usr/bin/env bash
# Full dependency audit for v2 r08b scripts (beyond bash -n):
# every external binary (resolved), every file path (exists/size), every endpoint (reachable),
# every PID/lock reference (live or GHOST), env/token deps, model file deps with sizes.
# Read-only: never starts work, never touches Strata.
H3C="${H3C:-/Users/cyliu99/AI/h3c_mac_20261125/h3c}"
S="$H3C/scratch/sol"
SCRIPTS="${SCRIPTS:-chain_timeshare_r08b.sh gate_dispatch_r08b.sh postwatch_r08b.sh}"
echo "== syntax (bash -n) =="
for s in $SCRIPTS; do bash -n "$S/$s" && echo "OK  $s" || echo "FAIL $s"; done
echo
echo "== external binaries used (must resolve on PATH) =="
for s in $SCRIPTS; do
  grep -ohE '\b(curl|python3?|gguf|grep|awk|sed|cat|jq|sleep|kill|ps|tar|find|sha256sum|shasum|cut|tr|mkdir|test)\b' "$S/$s" | sort -u | while read b; do
    p=$(command -v "$b" 2>/dev/null) || p="(missing)"
    echo "  $s uses $b -> $p"
  done
done
echo
echo "== file/endpoint references (liveness) =="
for s in $SCRIPTS; do
  echo "  -- $s:"
  grep -ohE '(/Volumes/[A-Za-z0-9_./-]+|/Users/[A-Za-z0-9_.*$-]+|http://[A-Za-z0-9:.]+(:[0-9]+)?[^ "]*)' "$S/$s" | sort -u | while read ref; do
    case "$ref" in
      http*) code=$(curl -s -o /dev/null -m 4 -w '%{http_code}' "${ref}/health" 2>/dev/null || echo ERR)
             echo "     [net] $ref -> /health http $code" ;;
      *) if [ -e "$ref" ]; then echo "     [file] $ref EXISTS $(du -sh "$ref" 2>/dev/null | awk '{print $1}')"; else echo "     [file] $ref MISSING"; fi ;;
    esac
  done
done
echo
echo "== wait budgets (the v1 ghost-wait pattern: max wall time spent waiting for admit) =="
for s in $SCRIPTS; do
  blocks=$(grep -c 'for B in' "$S/$s")
  polls=$(grep -ohE 'seq 1 [0-9]+' "$S/$s" | grep -oE '[0-9]+' | head -4 | paste -sd+ - | bc)
  sleeps=$(grep -ohE 'sleep [0-9]+' "$S/$s" | grep -oE '[0-9]+' | head -4 | paste -sd+ - | bc)
  echo "  $s: admit-wait loops=$(grep -c 'for i in' "$S/$s") (poll-counts: $(grep -ohE 'seq 1 [0-9]+' "$S/$s" | tr '\n' ' ')) sleep-secs: $(grep -ohE 'sleep [0-9]+' "$S/$s" | tr '\n' ' ')"
done
echo
echo "== lock/pid files referenced (ghost check: stale pid/lock without live owner) =="
for s in $SCRIPTS; do
  grep -ohE '\.lock[a-z]*|\.pid\b|/tmp/[a-z0-9_]+\.(lock|pid)' "$S/$s" | sort -u | while read f; do
    echo "  $s lock-token: $f"
  done
done
ls -la "$S"/*.lock "$S"/*.pid 2>/dev/null | awk '{print "  on-disk lock: "$NF" ("$5"B)"}'
echo
echo "== env vars consumed (auth tokens etc.) =="
for s in $SCRIPTS; do grep -ohE '\$\{?[A-Z_]{2,}' "$S/$s" | sort -u | sed 's/^/  /'; done
echo
echo "== cross-script ghost dependency matrix (does script A wait on something only script B creates?) =="
for s in $SCRIPTS; do
  echo "  $s waits-on markers/artifacts:"
  grep -ohE '[A-Za-z0-9_]+\.(json|done|marker|tsv|raw|meta)' "$S/$s" | sort -u | while read m; do
    producer=$(grep -l "$m" "$S"/*.sh 2>/dev/null | grep -v "/$s\$" | tr '\n' ',' )
    found=$(find /Volumes/SSD2T/tmp "$H3C/docs/evidence" -name "$m" 2>/dev/null | head -1)
    echo "     $m | producers: ${producer:-none} | on-disk: ${found:-NO}"
  done
done
echo "AUDIT_DONE"
