#!/usr/bin/env bash
# h3-unified R18 acceptance runner: first IQ1_S DiT-GGUF MP4 on the hub engine
# through the memory governor, smallest-legal ladder, honest evidence.
#
# - Governor contract mirrors tools/verify_r17_oracle_queued.sh: POST /admit
#   with bearer token read from .../governor/rgov.json via JSON (grep would
#   also match board_token).  ALLOW -> run; 3 consecutive DENYs -> drop one
#   ladder rung; 4h window cap; poll sleep 180s +/- 30s (user rule #a).
# - Ladder (user rule #b): 640x352 -> 512x288 -> 384x224.  Frame count stays
#   at the model's smallest legal trained chunk: engine h3.c:1052 rejects
#   aligned frame counts < 22 ("at least one trained 22-frame decoder
#   chunk"), so 4f is not executable without an engine edit (logged as an
#   observation, not worked around here); steps stays at the legal minimum 2.
# - Conditioning: --cond-file with the deterministic synthetic stand-in from
#   cond_synth (no 62GB TE admit; plumbing-quality by design, stated so).
# - Strata 8080: read-only only.  /v1/models sha watched every admit round;
#   streamed /v1/completions probes (TTFT + tokens/s) before, during and
#   after the video pass (user instruction #3).
# - Never edits engine sources (acceptance role); commits evidence only.
set -u
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
EV="${R18_EV:-/Users/cyliu99/AI/evidence/r18_first_mp4_$(date +%H%M)}"
mkdir -p "$EV/frames"
LOG="$EV/queue.log"
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
GGUF=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
COND="$EV/r18_cond24_seed7.cond"
P="A pair of human hands in white chef gloves holds up a fluffy round cake sprinkled with powdered sugar against a bright bakery kitchen background"
DEADLINE=$(( $(date +%s) + 4 * 3600 ))
TOK=$(python3 -c "import json;print(json.load(open('/Users/cyliu99/AI/workbench/governor/rgov.json'))['token'])")
[ -n "$TOK" ] || { echo "no governor token" >&2; exit 1; }
say(){ echo "$(date '+%F %T') $*" | tee -a "$LOG"; }

git rev-parse HEAD > "$EV/git_head.txt"
git status --porcelain > "$EV/git_status.txt"
shasum -a 256 ./h3 ./cond_synth > "$EV/binary_sha256.txt" 2>/dev/null
./h3 --help > "$EV/help.txt" 2>&1
say "=== R18 waiter start === head=$(cat "$EV/git_head.txt" | cut -c1-10) h3_sha=$(cut -c1-16 "$EV/binary_sha256.txt" | head -1) dirty_engine_files=$(grep -cE '\.(c|h)$' "$EV/git_status.txt" || true) (pre-existing MI-agent edits; R18 does not modify them)"
say "engine legality note: requested 4f is rejected by h3.c:1052 (min legal = 22-frame trained chunk, latent_t 7); ladder runs 22f x 2 steps at each rung"

if [ ! -s "$COND" ]; then
  say "cond_synth start (manifest hashes the TE dir once)"
  ./cond_synth --model-dir "$MODEL" --out "$COND" --prompt "$P" --tokens 24 --seed 7 >> "$EV/cond_synth.log" 2>&1
  RC=$?
  say "cond_synth rc=$RC size=$(stat -f%z "$COND" 2>/dev/null || echo 0)"
  [ $RC -ne 0 ] && { say "R18_BLOCKED: cond_synth failed (see cond_synth.log)"; exit 0; }
else
  say "cond file present, skipping synth"
fi

models_watch(){ # zero-change witness for Strata every admit round
  local f="$EV/models_watch.jsonl" ts line
  ts=$(date '+%F %T')
  line=$(curl -s -m 8 http://127.0.0.1:8080/v1/models | shasum -a 256 | cut -c1-12)
  echo "{\"ts\":\"$ts\",\"models_sha\":\"$line\"}" >> "$f"
  say "strata models sha=$line"
}

wait_admit(){ # $1=job $2=peak_ram_gb $3=peak_metal_gb ; 0=ALLOW 2=deadline 3=DENY streak
  local denies=0 resp verdict
  while :; do
    models_watch
    resp=$(curl -s -m 10 -X POST -H "Authorization: Bearer $TOK" \
      -H 'content-type: application/json' \
      -d "{\"job\":\"$1\",\"peak_ram_gb\":$2,\"peak_metal_gb\":$3,\"priority\":\"low\"}" \
      http://127.0.0.1:8095/admit)
    verdict=$(echo "$resp" | python3 -c 'import json,sys;print(json.load(sys.stdin)["verdict"])' 2>/dev/null || echo ERROR)
    echo "{\"ts\":\"$(date '+%F %T')\",\"job\":\"$1\",\"ram\":$2,\"metal\":$3,\"resp\":$resp}" >> "$EV/admit_responses.jsonl" 2>/dev/null
    say "admit $1 (ram $2 metal $3) -> $verdict"
    [ "$verdict" = ALLOW ] && return 0
    case "$verdict" in
      DENY|ERROR) denies=$((denies + 1)); [ $denies -ge 3 ] && { say "DENY streak 3 on $1 -> drop rung"; return 3; } ;;
    esac
    [ "$(date +%s)" -ge "$DEADLINE" ] && { say "BLOCKED_RESOURCE: 4h window expired"; return 2; }
    sleep $(( 150 + RANDOM % 60 ))
  done
}

stage_vmmaps(){ # vmmap -summary at each engine lifecycle transition (load/unload evidence) + watchdog
  local ENG=$1 RUNLOG=$2 T0=$3 STAGES="" stage
  while kill -0 "$ENG" 2>/dev/null; do
    say "eng $ENG rss=$(ps -o rss= -p "$ENG" 2>/dev/null | tr -d ' ')KB free=$(vm_stat | awk '/Pages free/{printf "%.2fG", $3*16384/1073741824}') swap=$(sysctl -n vm.swapusage)"
    if [ $(( $(date +%s) - T0 )) -gt 3600 ]; then
      kill -TERM "$ENG" 2>/dev/null; sleep 5; kill -KILL "$ENG" 2>/dev/null
      say "engine TIMEOUT >1h, killed"; break
    fi
    for stage in "after cond-file load" "after DiT load" "denoise begin" "after denoise" "free DiT after denoise" "after audio VAE decode" "video VAE begin" "after video decode"; do
      if grep -q "$stage" "$RUNLOG" 2>/dev/null && ! printf '%s' "$STAGES" | grep -qF "|$stage"; then
        STAGES="$STAGES|$stage"
        vmmap -summary "$ENG" > "$EV/vmmap_at_${stage// /_}.txt" 2>&1
        say "vmmap sample @ $stage (footprint=$(grep -i 'Physical footprint' "$EV/vmmap_at_${stage// /_}.txt" | head -1))"
      fi
    done
    sleep 10
  done
}

run_rung(){ # $1=W $2=H
  local W=$1 H=$2 OUT="$EV/r18_iq1s_${W}x${H}_22f_s2.mp4" RUNLOG="$EV/run_${W}x${H}.log"
  say "pre-run swap: $(sysctl -n vm.swapusage)"
  python3 tools/strata_probe.py pre >> "$EV/strata_probes.jsonl" 2>&1; say "strata pre probe rc=$?"
  ( while :; do
      grep -q "denoise begin" "$RUNLOG" 2>/dev/null && { python3 tools/strata_probe.py mid >> "$EV/strata_probes.jsonl" 2>&1; echo "$(date '+%F %T') mid probe rc=$?" >> "$LOG"; break; }
      sleep 10
    done ) &
  local MIDPID=$!
  env H3_GGUF_MODEL="$GGUF" H3_MEM_LOG=1 H3_STREAM_RGB=1 \
    /usr/bin/time -l -o "$EV/peak_${W}x${H}.txt" ./h3 \
      -d "$MODEL" --cond-file "$COND" --prompt "$P" \
      --width "$W" --height "$H" --frames 22 --steps 2 --seed 42 \
      -o "$OUT" > "$RUNLOG" 2>&1 &
  local ENG=$! T0=$(date +%s) rc
  say "engine pid=$ENG rung=${W}x${H} (1h watchdog)"
  stage_vmmaps "$ENG" "$RUNLOG" "$T0"
  wait "$ENG"; rc=$?
  kill "$MIDPID" 2>/dev/null
  say "engine rc=$rc post-run swap=$(sysctl -n vm.swapusage)"
  say "peak: $(grep -i 'maximum resident' "$EV/peak_${W}x${H}.txt" 2>/dev/null || echo 'peak RSS unrecorded')"
  grep -hE 'memlog|TE lifecycle|cond-file:|gguf' "$RUNLOG" > "$EV/engine_lifecycle_lines_${W}x${H}.txt" 2>/dev/null
  python3 tools/strata_probe.py post >> "$EV/strata_probes.jsonl" 2>&1; say "strata post probe rc=$?"
  if [ -s "$OUT" ]; then
    ffprobe -v error -show_format -show_streams "$OUT" > "$EV/ffprobe_${W}x${H}.txt" 2>&1
    say "ffprobe: $(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=codec_name,width,height,nb_read_frames -of csv=p=0 "$OUT" 2>/dev/null)"
    local t
    for t in 0.04 0.45 0.85; do
      ffmpeg -v error -ss "$t" -i "$OUT" -frames:v 1 "$EV/frames/${W}x${H}_t${t}.png" 2>>"$EV/frames/extract.log"
    done
    ls -la "$EV/frames" >> "$EV/frames/extract.log" 2>&1
    ffmpeg -v error -i "$OUT" -vf blackdetect=d=0.05 -an -f null - > "$EV/blackdetect_${W}x${H}.txt" 2>&1
    ffmpeg -v error -i "$OUT" -f rawvideo -pix_fmt gray - > "$EV/gray_${W}x${H}.raw" 2>/dev/null
    python3 - "$EV/gray_${W}x${H}.raw" "$W" "$H" "$EV/lapvar_${W}x${H}.txt" <<'PYEOF'
import sys
raw, w, h, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
data = open(raw, "rb").read()
frame = w * h
lines = []
for i in range(0, len(data) - frame * 2, frame):
    g = data[i:i + frame]
    s = ss = 0
    n = (h - 2) * (w - 2)
    for y in range(1, h - 1):
        base = y * w
        up, dn = base - w, base + w
        for x in range(1, w - 1):
            L = -4 * g[base + x] + g[up + x] + g[dn + x] + g[base + x - 1] + g[base + x + 1]
            s += L
            ss += L * L
    if n:
        mean = s / n
        var = ss / n - mean * mean
        lines.append("%.3f" % var)
        lines[-1] = "%.1f" % var
open(out, "w").write("per-frame laplacian variance (anti-flat sharpness):\n" + "\n".join(lines) + "\n")
PYEOF
    say "lapvar: $(head -2 "$EV/lapvar_${W}x${H}.txt" | tail -1) (first frames: $(tail -n +2 "$EV/lapvar_${W}x${H}.txt" | head -3 | tr '\n' ' '))"
    say "frames png sizes: $(ls -s "$EV/frames"/*.png 2>/dev/null | tr '\n' ' ')"
    if [ "$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$OUT" 2>/dev/null)" -gt 0 ] && \
       [ "$(ls -s "$EV/frames"/*.png 2>/dev/null | awk '{print $1}' | sort -n | head -1)" -gt 100 ]; then
      say "R18_DONE mp4=$OUT spec=${W}x${H}x22f@24fps steps2 IQ1_S-GGUF cond-file; content verdict deferred to parent review (synthetic conditioning)"
      return 0
    fi
    say "run produced $OUT but frame QA failed (see ffprobe/frames)"
    return 1
  fi
  say "no mp4 produced at ${W}x${H} (engine rc=$rc)"
  return 1
}

RC=1
# honest peak declarations for the IQ1_S DiT GGUF ladder (measured model
# sizes: DiT IQ1_S 1.4GB + FL2VA VAE fp16 + activations at each raster):
for RUNG in "640 352 8 5" "512 288 7 4.5" "384 224 6 4"; do
  set -- $RUNG
  say "--- rung ${1}x${2} (declare ram $3GB metal $4GB) ---"
  wait_admit "h3_r18_iq1s_${1}x${2}_22f" "$3" "$4"; ARC=$?
  if [ $ARC -eq 0 ]; then
    run_rung "$1" "$2"; RC=$?
    [ $RC -eq 0 ] && break
  elif [ $ARC -eq 2 ]; then
    say "R18_BLOCKED: governor window expired before ALLOW"
    break
  else
    say "rung ${1}x${2} denied 3x consecutive; descending"
  fi
done
if [ $RC -ne 0 ] && ! grep -q R18_DONE "$LOG"; then
  say "R18_BLOCKED: no accepted rung produced a QA-passing MP4; governor verdicts in admit_responses.jsonl"
fi
say "evidence dir: $EV"
exit 0
