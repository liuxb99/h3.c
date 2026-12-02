#!/bin/sh
# R10 final-head evidence dump: same cell-AC deterministic input as the AC
# reference run, plus H3_DUMP_FINAL_HEAD=1 which enables the pre-existing
# final-head tap block (map/table/weights/norm) even when the fused kernel
# path is active. Pure instrumentation; compute semantics unchanged.
set -eu
REPO=/Users/cyliu99/AI/h3c_mac_20261125/h3c
D=/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu_finalr10
EVID=$REPO/docs/evidence/h3_r10_finalhead_20261202
mkdir -p "$D" "$EVID"
rm -f "$D"/*.raw "$D"/manifest.tsv "$D"/run_cell_AC.log "$D"/done.txt 2>/dev/null || true
cd "$REPO"
export TMPDIR=/Volumes/SSD2T/tmp
export GGML_METAL_ENABLE_IO_MBAR=1
export H3_ENABLE_DIT_TAP_DUMP=1 H3_DUMP_ALL=1
export H3_DUMP_FINAL_HEAD=1
export H3_DISABLE_FUSED_FINAL_SLICE=1 H3_DISABLE_TOKEN_REDUCTION=1 H3_DISABLE_MUPP=1 H3_DISABLE_QKV_ROPE_FUSION=1 H3_DISABLE_COND_AUGMENT_FUSION=1
export H3_DIT_STEPS=20 H3_VIDEO_TIMESPAN=8 H3_VIDEO_HEIGHT=288 H3_VIDEO_WIDTH=512
export H3_VIDEO_FRAMERATE=24 H3_VIDEO_ENCODE_FPS=24 H3_SAMPLE_SEED=42
export H3_TEXT_MAX_TOKENS=256 H3_COND_FRAMES=8 H3_TEXT_AUGMENT_FRAMES=4
export H3_COND_STEPS=15 H3_SIGMA_MIN=0.001 H3_SIGMA_MAX=39.0 H3_TIMESHIFT=7.0 H3_SHIFT_TERMINAL=0.5
export H3_SIGMA_SHEET="cond15" H3_COND_MODE=1 H3_COND_FRAME_MAP="0=28*18,3=33*18|60=28*18"
export H3_PROMPT="a golden sunset over a quiet lake"
export H3_AUDIO_INJECT_PATH=$REPO/scratch/accepted/r02_audio_16k_mono.wav
export H3_AUDIO_INJECT_START_S=0.0 H3_AUDIO_INJECT_GAIN=1.0
export H3_VIDEO_OUTPUT_PATH=$D/cell_AC_finalr10.mp4
( while :; do echo "$(date '+%H:%M:%S') $(sysctl vm.swapusage | awk -F'= ' '{print $2}')"; sleep 120; done > $D/swaplog.txt ) &
SWAPPID=$!
time ./h3 image-to-video \
  -d /Volumes/SSD2T/models/h3c_native/MiniMax-H3-DiT-flux2va-bf16.gguf \
  -t /Volumes/SSD2T/models/h3c_native/MiniMax-H3-Text-Encoder-Gemma2-bf16.gguf \
  --vae /Volumes/SSD2T/models/h3c_native/MiniMax-H3-Video-VAE-FLUX2-vae-bf16.gguf \
  --audio-vae /Volumes/SSD2T/models/h3c_native/MiniMax-H3-Audio-VAE-bf16.gguf \
  --ref-image scratch/accepted/r02_first_frame_512x288.png \
  --prompt "$H3_PROMPT" --steps 2 --euler-cpu --width 512 --height 288 --duration 8.0 \
  --frame-batch 2 --seed 42 --denoise-strength 1.0 \
  --dump "$D" > "$D"/run_cell_AC.log 2>&1
kill $SWAPPID 2>/dev/null || true
touch "$D/done.txt"
cp -p "$D"/manifest.tsv "$D"/run_cell_AC.log "$D"/swaplog.txt "$EVID"/ 2>/dev/null || true
echo FINALDUMP_DONE
