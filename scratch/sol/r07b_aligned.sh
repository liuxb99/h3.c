#!/bin/bash
# R07b: the 2x2 P/T matrix re-run on the ORACLE sigma grid [1, 0.0118694, ->0]
# (H3_SIGMA_VIDEO_CSV parity knob). Binding = R06 rowmap default. CPU sampler.
set -u
cd "$(dirname "$0")/../.." || exit 1
M=docs/evidence/h3_r07_2x2_20261130
export H3_SIGMA_VIDEO_CSV="1,0.0118694"
export H3_DUMP_ALL=1
export H3_DUMP_STEPS="0-1"
export H3_DUMP_TAPS="s0_model_raw_f32,s1_model_raw_f32,s0_pred_f32,s1_pred_f32,s0_latent_after_euler_f32,s1_latent_after_euler_f32,video_latent_final_f32,step0_denoise_input_latents,step1_denoise_input_latents"
echo "=== R07b aligned-grid matrix start $(date '+%F %H:%M:%S') CSV=$H3_SIGMA_VIDEO_CSV ===" >> "$M/matrix.log"
for cell in AA AB AC AD; do
  echo "--- aligned cell=$cell start $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
  bash scratch/sol/r06_rowmap.sh "$cell" >> "$M/algn_${cell}_stdout.log" 2>&1
  rc=$?
  echo "algn_${cell}_rc=$rc $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
  for f in docs/evidence/h3_r06_qkv_rowmap_20261130/*_${cell}.* docs/evidence/h3_r06_qkv_rowmap_20261130/run_${cell}.log; do
    [ -e "$f" ] || continue
    b=$(basename "$f"); mv "$f" "$M/algn_$b"
  done
  rm -rf "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_taps_${cell}" 2>/dev/null
  mv "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_r06_cell_${cell}_cpu" "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_taps_${cell}_cpu" 2>/dev/null
done
echo "r07b_done $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
