#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E="$PWD/.local-r76-posterior-check"
mkdir "$E"
if pgrep -x h3 >/dev/null || [ "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -lt 65 ]; then
  echo 'BUSY: do not run this test alongside an H3 render' >&2; exit 2
fi
curl -fsS --max-time 4 http://127.0.0.1:8080/health > "$E/health.before"
trap 'curl -fsS --max-time 4 http://127.0.0.1:8080/health > "$E/health.after" || true' EXIT
make -j2 h3_dot_video_roundtrip > "$E/build.log" 2>&1
export H3_VAE_LOW_MEM=1
/usr/bin/time -l ./h3_dot_video_roundtrip /Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png" posterior > "$E/check.log" 2>&1
grep -F 'posterior PASS' "$E/check.log"
