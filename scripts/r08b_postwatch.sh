#!/bin/bash
# R08b post-run closed loop (user directive: auto evidence+commit after round).
# Waits for the gated r08b refrope dump to complete, then:
#   verdict -> velocity spectrum (Appendix A) -> evidence append -> commit+push.
# CPU-only, ~200MB RSS; never touches GPU/Strata. Exits after one cycle (24h cap).
cd "$(dirname "$0")/../.." || exit 1
DUMP=/Volumes/SSD2T/tmp/h3_r08b_fixrope_ACref
EV=docs/evidence/h3_r08_emu_block0_20261201
PY=/Users/cyliu99/.venvs/h3c-emu/bin/python3
LOG="$EV/r08b_postwatch.log"
echo "$(date '+%F %T') postwatch start (pid $$)" >> "$LOG"
for i in $(seq 1 2880); do  # 30s x 2880 = 24h
  if [ -f "$DUMP/s0_pred_f32_73728x1_f32.raw" ] && [ -f "$DUMP/meta.txt" ] \
     && ! pgrep -f "r08b_refrope.sh" >/dev/null 2>&1; then
    break
  fi
  sleep 30
done
if [ ! -f "$DUMP/s0_pred_f32_73728x1_f32.raw" ]; then
  echo "$(date '+%F %T') postwatch timeout (no dump in 24h)" >> "$LOG"; exit 1
fi
echo "$(date '+%F %T') dump ready -> verdict+velocity" >> "$LOG"
sleep 5  # let the writer flush
nice "$PY" scripts/r08b_verdict.py >> "$LOG" 2>&1
if ls "$DUMP"/b49_s0_block_out_* >/dev/null 2>&1; then
  B49=$(ls "$DUMP"/b49_s0_block_out_* | head -1)
  nice "$PY" scripts/r08b_head_emu.py --b49 "$B49" --b49-raw-kind bf16 \
    --out-json /Volumes/SSD2T/tmp/h3_r08b_head_emu_new.json >> "$LOG" 2>&1
  cp -f /Volumes/SSD2T/tmp/h3_r08b_head_emu_new.json docs/evidence/h3_r08b_head_emu_new_20261203.json 2>/dev/null
fi
R08B_NEW_DUMPDIR="$DUMP" R08B_VELOCITY_OUT=/Volumes/SSD2T/tmp/h3_r08b_velocity_spectrum_new.json \
  nice "$PY" scratch/sol/r08b_velocity_final.py >> "$LOG" 2>&1
cp /Volumes/SSD2T/tmp/h3_r08b_velocity_spectrum_new.json docs/evidence/h3_r08b_velocity_spectrum_new_20261202.json 2>/dev/null
{
  echo ""
  echo "## R08b 閉環結果（postwatch 自動，$(date '+%F %T')）"
  echo '```json'
  head -c 1400 /Volumes/SSD2T/tmp/h3_r08b_verdict.json 2>/dev/null
  echo ""
  head -c 700 /Volumes/SSD2T/tmp/h3_r08b_velocity_spectrum_new.json 2>/dev/null
  echo '```'
} >> docs/evidence/h3_r08b_preaudit_20261202.md
git add docs/evidence/h3_r08b_preaudit_20261202.md \
        docs/evidence/h3_r08b_velocity_spectrum_new_20261202.json \
        docs/evidence/h3_r08_emu_block0_20261201/r08b_postwatch.log 2>/dev/null
git commit -q -m "R08b closed loop: verdict + ref-rope velocity spectrum auto-appended" 2>>"$LOG"
FORK_URL=$(git config remote.fork.url)
git push -q fork HEAD:docs/evidence/h3_r08_emu 2>>"$LOG"
echo "$(date '+%F %T') postwatch done (commit+push attempted)" >> "$LOG"
