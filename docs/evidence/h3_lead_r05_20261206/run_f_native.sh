#!/bin/bash
# Run F: native TE encode path (cell-A reproduction on this branch).
# No --cond-file: the engine loads its native fp16 TE from -d and encodes the
# English bridge prompt — the exact path that produced the 351-lapvar
# r02/r06 cells. Also dumps the native cond for TE-path cross-validation.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206/ab_cellA_native
mkdir -p "$EV"
date +%s > "$EV/t_start.txt"
sysctl vm.swapusage > "$EV/swap_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_before.json"

PROMPT="A small wooden bridge over a clear stream, white houses beside it, watercolor painting style, soft morning light"

# F1: dump the native-TE conditioning (exits before denoise)
H3_R17_IDENTITY=off H3_COND_MANIFEST_HASH=off \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  -p "$PROMPT" \
  --width 256 --height 256 --frames 22 --steps 2 --seed 42 \
  --dump-cond "$EV/native_cond.cond" \
  > "$EV/dump_stdout.log" 2> "$EV/dump_stderr.log"
echo "DUMP_EXIT=$?" | tee "$EV/dump_exit.txt"

# F2: the full native-TE video run (cell-A contract)
H3_R17_IDENTITY=off H3_COND_MANIFEST_HASH=off \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  -p "$PROMPT" \
  --width 256 --height 256 --frames 22 --steps 2 --seed 42 \
  -o "$EV/out.mp4" \
  > "$EV/run_stdout.log" 2> "$EV/run_stderr.log"
RC=$?
echo "EXIT=$RC" | tee "$EV/engine_exit.txt"
date +%s > "$EV/t_end.txt"
sysctl vm.swapusage > "$EV/swap_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_after.json"
if [ -s "$EV/out.mp4" ]; then
  ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames -of default=noprint_wrappers=1 "$EV/out.mp4" > "$EV/ffprobe.txt" 2>&1
  ffmpeg -y -v error -i "$EV/out.mp4" -f rawvideo -pix_fmt gray "$EV/allframes.gray" 2>/dev/null
fi
echo "F_DONE rc=$RC"
