#!/usr/bin/env bash
# R08b one-shot rgov-gated engine dispatch (GO -> launch, else re-queue; 90 tries).
set -u
EV=docs/evidence/h3_r08_emu; mkdir -p "$EV"
LOG="$EV/gate_dispatch.log"; PAY=/Volumes/SSD2T/tmp/h3_r08b_engine.payload
for i in $(seq 1 90); do
  OUT=$(/Users/cyliu99/AI/workbench/governor/rgov.sh admit h3_r08b_engine 30 24 45 2 high 2>&1)
  V=$(printf '%s\n' "$OUT" | tail -1)
  echo "$(date '+%F %T') engine-admit[$i]: $V" >> "$LOG"
  case "$V" in
    GO:*)
      TOK=$(grep -o '"token":[[:space:]]*"[^"]*"' /Users/cyliu99/AI/workbench/governor/rgov.json | sed 's/.*"[^"]*"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/')
      printf '%s\n' "$TOK" > /Volumes/SSD2T/tmp/h3_r08b_token.txt
      nohup bash "$PAY" >/dev/null 2>&1 & echo "$(date '+%F %T') engine launched pid=$!" >> "$LOG"; break;;
    BUSY|QUEUE|WARN) sleep 300;;
    DENY*) sleep 900;;
    *) sleep 600;;
  esac
done
