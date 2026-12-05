#!/bin/bash
# R05 first-MP4 attempt: 448x256x22f, 6-step Pika H3 knots, IQ1_S GGUF + Q5 FULL cond.
# Direct lead-engineer execution (no governor queue; R18 proved 97/97 QUEUE closure).
# H3_R17_IDENTITY=off: cond replay must NOT re-hash the 66.7GB native TE dir
# (stalled >4min in h3_cond_te_manifest fread before first attempt was killed;
# TE is never loaded on the --cond-file path, so the run-time re-hash is pure IO).
# Provenance stays closed: cond-file sha256 1c88c943… recorded in evidence +
# embedded te_manifest block in the .cond header.
set -uo pipefail
cd /Users/cyliu99/AI/wt-h3c-lead
EV=docs/evidence/h3_lead_r05_20261206
mkdir -p "$EV"

# Provenance
git rev-parse HEAD > "$EV/git_head.txt" 2>&1
shasum -a 256 h3 > "$EV/binary_sha256.txt"
# GGUF sha already captured (76f1d0bc…, matches iq1s_r1_audit.json) — skip the 4-minute re-hash.
shasum -a 256 docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond > "$EV/cond_sha256.txt"

# Baseline snapshot
date +%s > "$EV/t_start.txt"
sysctl vm.swapusage > "$EV/swap_before.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_before.json"
memory_pressure -Q > "$EV/mempressure_before.txt" 2>&1 || true

# Monitor loop (samples while the engine runs)
MON_PID=""
start_monitor() {
  (
    while :; do
      echo "$(date +%H:%M:%S) swap=$(sysctl -n vm.swapusage) | strata=$(curl -s -m 2 http://127.0.0.1:8080/health | tr -d '\n' | head -c 80) | free=$(memory_pressure -Q 2>/dev/null | tail -1)"
      sleep 60
    done
  ) >> "$EV/monitor.log" 2>&1 &
  MON_PID=$!
}
start_monitor

H3_SIGMA_VIDEO_CSV="1,0.972972973,0.923076923,0.8,0.571428571,0.333333333" \
H3_VAE_LOW_MEM=1 \
H3_R17_IDENTITY=off \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  -p "小橋流水人家" \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --cond-file docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond \
  --width 448 --height 256 --frames 22 --steps 6 --seed 7 \
  -o "$EV/r05_448x256x22f_6step.mp4" \
  > "$EV/run_stdout.log" 2> "$EV/run_stderr.log"
RC=$?
echo "ENGINE_EXIT=$RC" | tee "$EV/engine_exit.txt"
[ -n "$MON_PID" ] && kill "$MON_PID" 2>/dev/null

date +%s > "$EV/t_end.txt"
sysctl vm.swapusage > "$EV/swap_after.txt"
curl -s -m 3 http://127.0.0.1:8080/health > "$EV/strata_after.json"
memory_pressure -Q > "$EV/mempressure_after.txt" 2>&1 || true

if [ -s "$EV/r05_448x256x22f_6step.mp4" ]; then
  ffprobe -v error -show_entries format=duration,size:stream=codec_type,codec_name,width,height,nb_frames,r_frame_rate \
    -of default=noprint_wrappers=1 "$EV/r05_448x256x22f_6step.mp4" > "$EV/ffprobe.txt" 2>&1
fi
echo "R05_RUN_DONE rc=$RC"
