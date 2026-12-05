#!/bin/bash
# R07c: oracle rerun with OUR init latent injected (SD_INIT_LATENT_FILE =
# our injected h3_video24.raw for channels 0..23 + zeros for audio rows 24..25
# => 79872 floats), so oracle and h3.c traces share the identical x_0 and every
# cross-engine comparison is elementwise valid.
set -u
cd "$(dirname "$0")/../.." || exit 1
D=/Volumes/SSD2T/tmp/h3_r02_dumps
M=docs/evidence/h3_r07_2x2_20261130
INJ="$D/inj79872.raw"
export SD_TENSOR_DUMP_DIR="/Volumes/SSD2T/tmp/h3_r07c_oracle"
rm -rf "$SD_TENSOR_DUMP_DIR"; mkdir -p "$SD_TENSOR_DUMP_DIR"
python3 - "$INJ" <<'PY'
import struct, sys
src = "/Volumes/SSD2T/tmp/h3_r02_dumps/inject/h3_video24.raw"
data = open(src, "rb").read()
assert len(data) == 73728 * 4, len(data)
out = data + b"\x00" * (6144 * 4)   # 79872 total: 24 video channels (73728) + 2 audio-row channels zeroed (6144)
open(sys.argv[1], "wb").write(out)
print("inj79872 floats:", len(out)//4, "bytes:", len(out))
PY
# NOTE: 79872-73728 = 6144 floats.
export SD_INIT_LATENT_FILE="$INJ"
echo "r07c oracle-injected start $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
bash scratch/sol/r02_oracle_sdcli.sh >> "$M/r07c_oracle_inj_stdout.log" 2>&1
rc=$?
echo "r07c_oracle_rc=$rc $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
mv docs/evidence/h3_r02_20261129/r02_oracle_sdcli.mp4 "$M/oracle_inj.mp4" 2>/dev/null
mv docs/evidence/h3_r02_20261129/run_oracle.log "$M/run_oracle_inj.log" 2>/dev/null
echo "r07c_done $(date '+%F %H:%M:%S')" >> "$M/matrix.log"
