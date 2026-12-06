#!/bin/bash
# A/B discriminator runs for the mush-quality first MP4.
# Usage: run_ab.sh <TAG> <EXTRA_ENV...>  (VAE/CSV knobs passed via env of caller)
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
TAG="$1"; shift
# VAR=VAL pairs become exported shell vars (visible to the parameter
# expansions below AND the engine env). The earlier env-only form never
# reached the script shell — the ab_cellA_geom_* runs silently fell back to
# defaults (caught by byte-identical outputs vs ab_nocsv).
for kv in "$@"; do export "$kv"; done
EV=docs/evidence/h3_lead_r05_20261206/ab_$TAG
mkdir -p "$EV"
date +%s > "$EV/t_start.txt"
sysctl vm.swapusage > "$EV/swap_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_before.json"
env "$@" \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "${AB_PROMPT:-小橋流水人家}" \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --cond-file "${AB_COND:-docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond}" \
  --width "${AB_W:-448}" --height "${AB_H:-256}" --frames 22 --steps "${AB_STEPS:-6}" --seed "${AB_SEED:-7}" \
  ${AB_FLAGS:-} \
  -o "$EV/out.mp4" \
  > "$EV/run_stdout.log" 2> "$EV/run_stderr.log"
RC=$?
echo "EXIT=$RC" > "$EV/engine_exit.txt"
date +%s > "$EV/t_end.txt"
sysctl vm.swapusage > "$EV/swap_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_after.json"
if [ -s "$EV/out.mp4" ]; then
  ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames -of default=noprint_wrappers=1 "$EV/out.mp4" > "$EV/ffprobe.txt" 2>&1
  ffmpeg -y -v error -i "$EV/out.mp4" -f rawvideo -pix_fmt gray "$EV/allframes.gray" 2>/dev/null
fi
echo "AB_DONE $TAG rc=$RC"
