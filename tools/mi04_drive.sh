#!/bin/bash
# MI-04 queued driver: first real MP4 ladder rung 384x224x22f.
# Phase 1: --steps 1 pipeline probe (sigma lines printed line-by-line, fail-close).
# Phase 2: six-step run, knots 1000,750,500,250,100,40.
# Governor-serialized (gate /admit + process-level peer detect); never touches Strata.
# Evidence: /Users/cyliu99/AI/evidence/mi04_<ts>/ (driver.log, admit_responses.jsonl,
# mem csv, time -l logs, mp4, QC).
set -u
cd "$(dirname "$0")/.."
WT=$(pwd)
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
TS=$(date +%H%M)
JOB=h3_mi04_384_$TS
EV=/Users/cyliu99/AI/evidence/mi04_$(date +%Y%m%d_%H%M)
mkdir -p "$EV" /Volumes/SSD2T/tmp
LOG="$EV/driver.log"; ADM="$EV/admit_responses.jsonl"
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
COND=docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond
# cond 內嵌 prompt 鍵 FACT（h3_cond_io.c:677 strcmp）：r06_te_q5_k_m_full64.cond
# dump 時 prompt='小橋流水人家'（python 直接讀 cond meta 實證；lead A/B 腳本默認
# AB_PROMPT 同值）。任務書「a serene mountain landscape」出自 mi02_drive.sh，與此
# cond 檔不符——以 cond 內嵌值為準，不得 synthetic 換 cond。
PROMPT='小橋流水人家'
DEADLINE=$(( $(date +%s) + 3*3600 ))
GGUF_GB=$(du -g "$GGUF" | cut -f1)
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

say "MI-04 driver start JOB=$JOB EV=$EV gguf=${GGUF_GB}GB rung=384x224x22f"

peak_hint_gb() { # small-class gate: peak_ram+peak_metal must be <= 8 (small_job_max_gb).
  # Honest split: metal 4 = IQ1_S packed 3.64GB measured-resident + 0.4GB scratch margin;
  # host rss 4 = DiT activations @384x224 + staged VAE strips (cherry-pick 966a3cc/7fcca1f),
  # to be validated by the steps-1 measurement below; if measured working set > 8,
  # shrink (smaller tile / per-tensor mmap / disk spill) per #8/#11, never widen the gate.
  echo 4
}

strata_check() { # read-only health: models identity + tiny completion latency
  local M=$(curl -s -m 8 http://127.0.0.1:8080/v1/models)
  local MID=$(echo "$M" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])' 2>/dev/null)
  local SHA=$(echo "$M" | shasum -a 256 | cut -c1-12)
  local T=$(curl -s -m 30 -o /dev/null -w '%{time_total}' -X POST -H 'content-type: application/json' \
    -d "{\"model\":\"${MID:-x}\",\"prompt\":\"health\",\"max_tokens\":8}" http://127.0.0.1:8080/v1/completions)
  echo "strata mid=$MID models_sha=$SHA ttft_total_s=$T" | tee -a "$LOG"
}

peer_busy() { # fresh registry rows OR any live h3 process (lead line is unregistered)
  local rows=$(curl -s -m 10 -H "Authorization: Bearer ***" http://127.0.0.1:8095/queue | \
    python3 -c "import json,sys,time
q=json.load(sys.stdin).get('queue',[])
now=time.time()
busy=[r for r in q if str(r.get('id','')).startswith('h3_') and r.get('id')!='$JOB'
      and r.get('state') in ('queued','running') and now-int(r.get('ts',0))<2700]
print('BUSY' if busy else 'CLEAR', ','.join(r.get('id','?') for r in busy))" 2>/dev/null || echo "CLEAR")
  local procs=$(pgrep -x h3 | head -3 | tr '\n' ' ')
  if [ -n "$procs" ]; then echo "BUSY live-h3-pids:$procs"; else echo "$rows"; fi
}

wait_admit() { # small-class admission (gate deadlock fixed 2026-12-06, small layer deployed pid 9747)
  local RAM=$(peak_hint_gb) METAL=4
  while :; do
    local PB=$(peer_busy); PEER=${PB%% *}; PBUSY=${PB#* }
    local AUTH=$(printf 'Authorization: Bearer %s' "$TOK")
    local RESP=$(curl -s -m 10 -X POST -H "$AUTH" \
      -H 'content-type: application/json' \
      -d "{\"job\":\"$JOB\",\"peak_ram_gb\":$RAM,\"peak_metal_gb\":$METAL,\"concurrency_class\":\"small\",\"priority\":\"low\",\"note\":\"MI-04 384x224x22f IQ1_S direct-bind rung; Strata untouched\"}" \
      http://127.0.0.1:8095/admit)
    echo "$RESP" >> "$ADM"
    local V=$(echo "$RESP" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
    [ "$PEER" = BUSY ] && V="QUEUE(peer:$PBUSY)"
    say "admit=$V declare=${RAM}/${METAL}GB class=small"
    [ "$V" = ALLOW ] && return 0
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED_RESOURCE: window expired (gate never opened)"; return 2; }
    sleep 45
  done
}

run_phase() { # name steps out [knots-csv]
  local name=$1 steps=$2 out=$3 knots=${4:-}
  strata_check
  wait_admit || return 2
  say "phase $name start (steps=$steps)"
  ( while :; do
      HP=$(pgrep -x h3 | tail -1)
      RSS=$(ps -o rss= -p "${HP:-1}" 2>/dev/null | tr -d ' ')
      FP=$(footprint -p "${HP:-1}" 2>/dev/null | grep -m1 "footprint:" | awk '{print $3,$4}')
      SWAP=$(sysctl -n vm.swapusage)
      WIRED=$(vm_stat | awk '/wired/{print $4*16384/2^30}')
      FREE=$(vm_stat | awk '/free:/{print $3*16384/2^30}')
      echo "$(date +%s) rss_kb=${RSS:-0} footprint=${FP:-NA} wired_gb=${WIRED%.*} free_gb=${FREE%.*} $SWAP"
      sleep 15
    done > "$EV/mem_$name.csv" 2>&1 ) &
  local WATCH=$!
  /usr/bin/time -l env TMPDIR=/Volumes/SSD2T/tmp H3_RUNS=1 H3_VAE_LOW_MEM=1 \
    H3_R17_IDENTITY=off H3_STREAM_RGB=1 ${knots:+H3_DIT_KNOTS_VIDEO=$knots} \
    ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built -p "$PROMPT" \
    --gguf "$GGUF" --cond-file "$COND" \
    --width 384 --height 224 --frames 22 --steps "$steps" --seed 7 \
    -o "$EV/$name.mp4" > "$EV/run_$name.log" 2> "$EV/run_${name}_time.log"
  local RC=$?
  kill $WATCH 2>/dev/null; pkill -P $WATCH 2>/dev/null
  say "phase $name rc=$RC peak=$(grep -i 'maximum resident' "$EV/run_${name}_time.log" | awk '{print $NF}') bytes rss"
  strata_check
  # pipeline evidence: sigma lines must appear step-by-step
  local NS=$(grep -ci "sigma" "$EV/run_$name.log" "$EV/run_${name}_time.log" 2>/dev/null | awk -F: '{s+=$2}END{print s}')
  say "phase $name sigma_lines=$NS"
  # QC: decodable + 3 sampled frames luminance mean (black frame = mean<2)
  if command -v ffprobe >/dev/null && ffprobe -v error -select_streams v -show_entries stream=nb_frames,width,height -of csv=p=0 "$EV/$name.mp4" >/dev/null 2>&1; then
    ffmpeg -v error -i "$EV/$name.mp4" -vf "select='not(mod(n\,10))'" -vsync vfr "$EV/frames_${name}_%02d.png" 2>/dev/null
    ffmpeg -v error -i "$EV/$name.mp4" -vf "select='not(mod(n\,10))',signalstats" -f metadata - 2>/dev/null | grep -o "lavfi.signalstats.YAVG=[0-9.]*" | cut -d= -f2 > "$EV/qc_$name.txt"
    local M=$(sort -g "$EV/qc_$name.txt" | awk '{a[NR]=$1}END{print a[1], (a[1]+a[int(NR/2)]+a[NR])/3, a[NR]}')
    local B=$(python3 -c "
vals=open('$EV/qc_$name.txt').read().split()
vals=[float(v) for v in vals]
if not vals: print('QC_FAIL no frames'); raise SystemExit
import statistics
print('frames=%d min=%.2f mean=%.2f max=%.2f nonblack=%s' % (len(vals),min(vals),statistics.mean(vals),max(vals), all(v>2 for v in vals)))" 2>/dev/null || echo "QC_FAIL")
    say "QC $name: $B"
    echo "$B" > "$EV/qc_summary_$name.txt"
    [ "$RC" = 0 ] && echo "$B" | grep -q "nonblack=True" && return 0
  fi
  return 1
}

cd "$WT"
RC1=1
for try in 1 2; do
  say "== attempt $try"
  # engine floor is 2 steps (h3.c:622 [2,1000]) -> pipeline probe uses 2
  run_phase p1_probe 2 "$EV/p1_probe.mp4" && { RC1=0; break; }
  say "attempt $try pipeline fail (see run_p1_probe.log tail)"; tail -12 "$EV/run_p1_probe.log" 2>/dev/null | tee -a "$LOG"; tail -6 "$EV/run_p1_probe_time.log" 2>/dev/null | tee -a "$LOG"
  [ "$(date +%s)" -ge "$DEADLINE" ] && break
done
if [ $RC1 = 0 ]; then
  for try in 1 2; do
    run_phase six_step 6 "$EV/six_step.mp4" "1000,750,500,250,100,40" && { say "MI-04 FIRST REAL MP4: $EV/six_step.mp4"; break; }
    say "six-step attempt $try fail"; tail -12 "$EV/run_six_step.log" 2>/dev/null | tee -a "$LOG"
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED: window expired mid-phase2"; break; }
  done
fi
cp "$EV/p1_probe.mp4" "$EV/six_step.mp4" "$EV/driver.log" /Users/cyliu99/AI/evidence/ 2>/dev/null || true
say "driver done RC1=$RC1"
