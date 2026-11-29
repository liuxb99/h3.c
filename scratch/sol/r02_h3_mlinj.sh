#!/bin/bash
# R02 h3 aligned-input arm: video init = shared inject file, audio init = zero
# (mirrors sd-cli silent-video run). Everything else identical to r02_arm.sh mainline.
set -u
cd "$(dirname "$0")/../.." || exit 1
D=/Volumes/SSD2T/tmp/h3_r02_dumps
[ -d "$D/taps_mainline" ] && mv "$D/taps_mainline" "$D/taps_mainline_selfnoise_$(date +%H%M%S)"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
EV=docs/evidence/h3_r02_20261129
[ -f "$EV/r02_mainline_seed42.mp4" ] && mv "$EV/r02_mainline_seed42.mp4" "$EV/r02_mainline_selfnoise.mp4"
[ -f "$EV/run_mainline.log" ] && mv "$EV/run_mainline.log" "$EV/run_mainline_selfnoise.log"
[ -f "$EV/sampling_mainline.log" ] && mv "$EV/sampling_mainline.log" "$EV/sampling_mainline_selfnoise.log"
./scratch/sol/r02_arm.sh mainline
rc=$?
EV=docs/evidence/h3_r02_20261129
[ -f "$EV/r02_mainline_seed42.mp4" ] && mv "$EV/r02_mainline_seed42.mp4" "$EV/r02_mlinj.mp4"
[ -f "$EV/run_mainline.log" ] && mv "$EV/run_mainline.log" "$EV/run_mlinj.log"
[ -f "$EV/sampling_mainline.log" ] && mv "$EV/sampling_mainline.log" "$EV/sampling_mlinj.log"
exit $rc
