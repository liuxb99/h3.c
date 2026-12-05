#!/bin/bash
# MI-02 driver: wait for the R18 acceptance runner to finish (avoid engine/gate
# races), then fire the 6-step knot-recipe run (448x256x22f, steps=6,
# H3_SIGMA_VIDEO_CSV pre-shifted knots) with honest 10/6 admit declaration.
# Falls back to a 2-step default-grid run if the 6-step engine attempt fails.
# Full instrumentation per round: /usr/bin/time -l, governor verdicts,
# strata pre/mid/post probes, ffprobe + frame + blackdetect QA.
set -u
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
cd "$REPO"
EV=/Users/cyliu99/AI/evidence/mi02_$(date +%H%M)
mkdir -p "$EV/frames"
LOG="$EV/driver.log"
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
COND=/Users/cyliu99/AI/evidence/r18_first_mp4_0059/r18_cond24_seed7.cond
P="A pair of human hands in white chef gloves holds up a fluffy round cake sprinkled with powdered sugar against a bright bakery kitchen background"
# knots t=[1000,750,500,250,100,40] shifted through sigma=12b/(1+11b) (UT-pinned contract)
CSV_KNOTS="1,0.972972973,0.923076923,0.8,0.571428571,0.333333333"
DEADLINE=$(( $(date +%s) + 3 * 3600 ))
R18EV=/Users/cyliu99/AI/evidence/r18_first_mp4_0059
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
[ -n "$TOK" ] || { echo "no governor token" >&2; exit 1; }
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
git rev-parse HEAD > "$EV/git_head.txt"
cp "$COND" "$EV/" 2>/dev/null
[ -s "$GGUF" ] || { say "FATAL GGUF missing"; echo "FINAL_STATUS BLOCKED_ASSET" | tee -a "$LOG"; exit 1; }
[ -s "$COND" ] || { say "FATAL COND missing"; echo "FINAL_STATUS BLOCKED_ASSET" | tee -a "$LOG"; exit 1; }

say "driver start EV=$EV deadline=$(date -r $DEADLINE '+%F %T')"

admit_poll(){ # $1=jobtag $2=ram $3=metal; returns 0 on ALLOW
  local j=$1 r=$2 m=$3 v
  while [ $(date +%s) -lt $DEADLINE ]; do
    v=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" -H 'content-type: application/json' \
        -d "{\"job\":\"$j\",\"peak_ram_gb\":$r,\"peak_metal_gb\":$m,\"priority\":\"low\"}" \
        http://127.0.0.1:8095/admit | tee -a "$EV/admit_responses.jsonl" >/dev/null; \
        tail -1 "$EV/admit_responses.jsonl" | python3 -c 'import json,sys;print(json.load(sys.stdin).get("verdict","ERR"))' 2>/dev/null || echo ERR)
    say "admit $j (${r}/${m}) -> $v"
    [ "$v" = "ALLOW" ] && return 0
    sleep $(( 170 + RANDOM % 30 ))
  done
  return 1
}

wait_no_engine(){
  while pgrep -f "\./h3 " >/dev/null 2>&1; do say "engine busy (other run), waiting"; sleep 60; done
}

stage_check(){ # engine still alive + swap snapshot every 120s
  local ENG=$1 RUNLOG=$2
  while kill -0 "$ENG" 2>/dev/null; do
    echo "$(date '+%F %T') swap=$(sysctl -n vm.swapusage) rss=$(ps -o rss= -p "$ENG" 2>/dev/null | tr -d ' ')KB" >> "$RUNLOG.stage"
    sleep 120
  done
}

run_engine(){ # $1=tag $2=steps $3=csv(empty=default) $4=width $5=height
  local TAG=$1 STEPS=$2 CSV=$3 W=$4 H=$5
  local OUT="$EV/${TAG}_${W}x${H}.mp4" RUNLOG="$EV/run_${TAG}_${W}x${H}.log"
  say "pre-run swap: $(sysctl -n vm.swapusage)"
  python3 tools/strata_probe.py pre >> "$EV/strata_probes.jsonl" 2>&1; say "strata pre rc=$?"
  ( while :; do
      grep -qE 'denoise begin|sigma schedule steps=' "$RUNLOG" 2>/dev/null && { python3 tools/strata_probe.py mid >> "$EV/strata_probes.jsonl" 2>&1; echo "$(date '+%F %T') mid probe rc=$?" >> "$LOG"; break; }
      sleep 10
    done ) &
  local MIDPID=$!
  if [ -n "$CSV" ]; then
    env H3_GGUF_MODEL="$GGUF" H3_MEM_LOG=1 H3_STREAM_RGB=1 H3_SIGMA_VIDEO_CSV="$CSV" \
      /usr/bin/time -l -o "$EV/peak_${TAG}.txt" ./h3 \
        -d "$MODEL" --cond-file "$COND" --prompt "$P" \
        --width "$W" --height "$H" --frames 22 --steps "$STEPS" --seed 7 \
        -o "$OUT" > "$RUNLOG" 2>&1 &
  else
    env H3_GGUF_MODEL="$GGUF" H3_MEM_LOG=1 H3_STREAM_RGB=1 \
      /usr/bin/time -l -o "$EV/peak_${TAG}.txt" ./h3 \
        -d "$MODEL" --cond-file "$COND" --prompt "$P" \
        --width "$W" --height "$H" --frames 22 --steps "$STEPS" --seed 7 \
        -o "$OUT" > "$RUNLOG" 2>&1 &
  fi
  local ENG=$! T0=$(date +%s) rc
  say "engine pid=$ENG tag=$TAG rung=${W}x${H} steps=$STEPS csv=$([ -n "$CSV" ] && echo knots || echo default) (45min watchdog)"
  stage_check "$ENG" "$RUNLOG" &
  local STPID=$!
  ( sleep 2700; kill -TERM "$ENG" 2>/dev/null && say "watchdog killed engine pid=$ENG" ) &
  local WDPID=$!
  wait "$ENG"; rc=$?
  kill "$MIDPID" "$STPID" "$WDPID" 2>/dev/null; pkill -P "$ENG" 2>/dev/null
  say "engine rc=$rc post-run swap=$(sysctl -n vm.swapusage)"
  say "peak: $(grep -i 'maximum resident' "$EV/peak_${TAG}.txt" 2>/dev/null || echo 'peak RSS unrecorded')"
  grep -hE 'memlog|resident|gpu|cond-file:|gguf|sigma' "$RUNLOG" | tail -40 > "$EV/engine_lines_${TAG}.txt" 2>/dev/null
  python3 tools/strata_probe.py post >> "$EV/strata_probes.jsonl" 2>&1; say "strata post rc=$?"
  if [ -s "$OUT" ]; then
    ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,nb_read_frames -of csv=p=0 "$OUT" > "$EV/ffprobe_${TAG}.txt" 2>&1
    say "ffprobe: $(cat "$EV/ffprobe_${TAG}.txt")"
    ffmpeg -y -v error -i "$OUT" -vf "select='eq(n\,0)+eq(n\,10)+eq(n\,21)'" -vsync 0 "$EV/frames/${TAG}_%d.png" 2>>"$LOG"
    local bd; bd=$(ffmpeg -y -v error -i "$OUT" -vf "blackdetect=d=0.1:pix_th=0.10" -an -f null - 2>&1)
    if [ -n "$bd" ]; then say "QA ${TAG}: blackdetect -> $bd"; return 2; fi
    if [ -n "$(find "$EV/frames" -name "${TAG}_*.png" -size +50k 2>/dev/null | head -1)" ]; then
      say "QA ${TAG}: PASS mp4=$(ls -la "$OUT" | awk '{print $5}') frames=$(ls "$EV/frames" | grep -c ${TAG})"
      echo "$OUT" > "$EV/LAST_GOOD_MP4"; return 0
    fi
    say "QA ${TAG}: frames too small (possible black run)"; return 2
  fi
  say "no mp4 produced (rc=$rc); failure tail:"; tail -8 "$RUNLOG" | tee -a "$LOG"
  return 1
}

# ---- Phase A: let the R18 runner finish its job (or its deadline) ----
while pgrep -f "verify_r18_first_mp4_queued" >/dev/null 2>&1 && [ $(date +%s) -lt $DEADLINE ]; do
  if ls "$R18EV"/r18_iq1s_*_22f_s2.mp4 >/dev/null 2>&1; then
    F=$(ls -t "$R18EV"/r18_iq1s_*_22f_s2.mp4 | head -1)
    if [ -s "$F" ]; then
      { echo "R18 first MP4: $F"; ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,nb_read_frames -of csv=p=0 "$F"; grep -i "maximum resident" "$R18EV"/peak_*.txt 2>/dev/null | head -1; tail -2 "$R18EV"/strata_probes.jsonl 2>/dev/null; } > "$EV/r18_first_mp4_summary.txt" 2>&1
      say "R18 MP4 present: $(cat "$EV/r18_first_mp4_summary.txt" | head -2 | tail -1)"; break
    fi
  fi
  sleep 120
done
say "phase A done: r18 waiter alive=$(pgrep -f verify_r18_first_mp4_queued | wc -l | tr -d ' ')"

# ---- Phase B: 6-step knot-recipe run (goal #1+#2 in one) ----
if admit_poll "h3_mi_02_6step" 10 6; then
  wait_no_engine
  run_engine 6step 6 "$CSV_KNOTS" 448 256; RC6=$?
  [ $RC6 -eq 0 ] && say "MILESTONE: 6-step knot MP4 QA PASS $(cat "$EV/LAST_GOOD_MP4")"
  # ---- Phase C: fallback 2-step default grid if 6-step failed ----
  if [ $RC6 -ne 0 ] && admit_poll "h3_mi_02_fallback" 10 6; then
    wait_no_engine
    run_engine 2step 2 "" 448 256; RCF=$?
    [ $RCF -eq 0 ] && say "MILESTONE: 2-step fallback MP4 QA PASS $(cat "$EV/LAST_GOOD_MP4")"
  fi
else
  say "admit deadline reached without ALLOW for 6step"
fi

if [ -f "$EV/LAST_GOOD_MP4" ]; then echo "FINAL_STATUS MP4_OK $(cat "$EV/LAST_GOOD_MP4")"; else echo "FINAL_STATUS BLOCKED_OR_FAILED"; fi | tee -a "$LOG"
