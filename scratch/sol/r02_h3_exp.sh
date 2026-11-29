#!/bin/bash
# R02 experiment: aligned GGUF arm + reference-parity solver semantics.
#   H3_T_SIGMA_MODE=1        -> t=sigma conditioning + eps-convention solver
#   H3_SIGMA_VIDEO_CSV       -> oracle discrete sigma sequence {1, .0118694, 0}
set -u
cd "$(dirname "$0")/../.." || exit 1
D=/Volumes/SSD2T/tmp/h3_r02_dumps
EV=docs/evidence/h3_r02_20261129
[ -d "$D/taps_gguf" ] && mv "$D/taps_gguf" "$D/taps_gguf_prepatch_$(date +%H%M%S)"
[ -f "$EV/r02_gguf_aligned.mp4" ] && mv "$EV/r02_gguf_aligned.mp4" "$EV/r02_gguf_prepatch.mp4"
[ -f "$EV/run_gguf_aligned.log" ] && mv "$EV/run_gguf_aligned.log" "$EV/run_gguf_prepatch.log"
[ -f "$EV/sampling_gguf_aligned.log" ] && mv "$EV/sampling_gguf_aligned.log" "$EV/sampling_gguf_prepatch.log"
export H3_INIT_VIDEO_BIN="$D/inject/h3_video24.raw"
export H3_ZERO_AUDIO=1
export H3_T_SIGMA_MODE=1
export H3_SIGMA_VIDEO_CSV="1.0,0.0118694"
./scratch/sol/r02_arm.sh gguf
rc=$?
[ -f "$EV/r02_gguf_seed42.mp4" ] && mv "$EV/r02_gguf_seed42.mp4" "$EV/r02_gguf_exp.mp4"
[ -f "$EV/run_gguf.log" ] && mv "$EV/run_gguf.log" "$EV/run_gguf_exp.log"
[ -f "$EV/sampling_gguf.log" ] && mv "$EV/sampling_gguf.log" "$EV/sampling_gguf_exp.log"
exit $rc
