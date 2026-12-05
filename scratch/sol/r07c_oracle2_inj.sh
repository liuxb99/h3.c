#!/bin/bash
# R07c-2: rerun the r07c oracle injection flow with the NEW DiT mid-step tap
# instrumentation (minimax_h3.hpp h3_align_capture + runner sd_align_dump_host).
# Same inj79872.raw injection file, same seed/sigmas/params via r02_oracle_sdcli.sh.
# Only difference: SD_TENSOR_DUMP_DIR -> h3_r07c_oracle2 (new dir, old dir untouched).
set -u
cd "$(dirname "$0")/../.." || exit 1
D=/Volumes/SSD2T/tmp/h3_r02_dumps
M=docs/evidence/h3_r07_2x2_20261130
INJ="$D/inj79872.raw"
export SD_TENSOR_DUMP_DIR="/Volumes/SSD2T/tmp/h3_r07c_oracle2"
export SD_INIT_LATENT_FILE="$INJ"
rm -rf "$SD_TENSOR_DUMP_DIR"; mkdir -p "$SD_TENSOR_DUMP_DIR"
# injection file must be bit-identical to the r07c run: sha256 recorded, not regenerated.
echo "inj sha before run: $(shasum -a 256 "$INJ")" > "$M/r07c2_pre.log"
# r02_oracle_sdcli.sh appends to EV/run_oracle.log + sampling_oracle.log; preserve prior files
mv docs/evidence/h3_r02_20261129/run_oracle.log docs/evidence/h3_r02_20261129/run_oracle.pre_r07c2.log 2>/dev/null
mv docs/evidence/h3_r02_20261129/sampling_oracle.log docs/evidence/h3_r02_20261129/sampling_oracle.pre_r07c2.log 2>/dev/null
echo "r07c2 oracle2-injected start $(date '+%F %H:%M:%S')" > "$M/r07c2_oracle2_stdout.log"
bash scratch/sol/r02_oracle_sdcli.sh >> "$M/r07c2_oracle2_stdout.log" 2>&1
rc=$?
echo "r07c2_oracle_rc=$rc $(date '+%F %H:%M:%S')" >> "$M/r07c2_oracle2_stdout.log"
# move the rerun's evidence artifacts to the r07 dir under distinct names (never clobber r07c files)
mv docs/evidence/h3_r02_20261129/r02_oracle_sdcli.mp4 "$M/oracle2_inj.mp4.avi" 2>/dev/null
mv docs/evidence/h3_r02_20261129/run_oracle.log "$M/run_oracle2_inj.log" 2>/dev/null
mv docs/evidence/h3_r02_20261129/sampling_oracle.log "$M/sampling_oracle2.log" 2>/dev/null
echo "inj sha after run: $(shasum -a 256 "$INJ")" >> "$M/r07c2_pre.log"
python3 scratch/sol/verify_r07c2.py > "$M/r07c2_verify.json" 2>&1
echo "verify_rc=$?" >> "$M/r07c2_oracle2_stdout.log"
echo "r07c2_done rc=$rc $(date '+%F %H:%M:%S')" >> "$M/r07c2_oracle2_stdout.log"
