#!/bin/bash
# R02 h3 aligned-input arm: video init = shared inject file, audio init = zero
# (mirrors sd-cli silent-video run). Everything else identical to r02_arm.sh gguf.
set -u
cd "$(dirname "$0")/../.." || exit 1
D=/Volumes/SSD2T/tmp/h3_r02_dumps
[ -d "$D/taps_gguf" ] && mv "$D/taps_gguf" "$D/taps_gguf_selfnoise_$(date +%H%M%S)"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
./scratch/sol/r02_arm.sh gguf
rc=$?
EV=docs/evidence/h3_r02_20261129
[ -f "$EV/r02_gguf_seed42.mp4" ] && mv "$EV/r02_gguf_seed42.mp4" "$EV/r02_gguf_aligned.mp4"
[ -f "$EV/run_gguf.log" ] && mv "$EV/run_gguf.log" "$EV/run_gguf_aligned.log"
[ -f "$EV/sampling_gguf.log" ] && mv "$EV/sampling_gguf.log" "$EV/sampling_gguf_aligned.log"
exit $rc
