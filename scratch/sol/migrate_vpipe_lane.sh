#!/bin/bash
# Migrate the sole 32G fp8 turbo copy off the boot disk to SSD2T (user-ordered
# migration category), sha256-verified before deleting the source. Waits for
# the evidence migration to finish so disk IO stays serialized.
set -u
S=/Users/cyliu99/AI/vpipe-bench/work/hf_lane/minimax_h3_fl2v_turbo_4step_v1.1_768p_fp8.safetensors
D=/Volumes/SSD2T/models/vpipe_lane
LOG=/Volumes/SSD2T/vpipe_lane_migration.log
ELOG=/Volumes/SSD2T/h3c_evidence_boot_migration_20261202.log
mkdir -p "$D"
echo "$(date '+%F %T') waiting for evidence migration" > "$LOG"
for i in $(seq 1 240); do
  grep -qE "source removed|MIGRATE_FAIL" "$ELOG" 2>/dev/null && break
  sleep 15
done
grep -q "MIGRATE_FAIL" "$ELOG" 2>/dev/null && { echo "VPIPE_MIGRATE_SKIP (evidence failed, not competing)"; exit 0; }
echo "$(date '+%F %T') rsync start" >> "$LOG"
rsync -a "$S" "$D/" 2>>"$LOG"; r1=$?
echo "$(date '+%F %T') rsync rc=$r1" >> "$LOG"
[ $r1 -ne 0 ] && { echo "VPIPE_MIGRATE_FAIL rsync rc=$r1"; exit 1; }
hs=$(shasum -a 256 "$S" | awk '{print $1}')
hd=$(shasum -a 256 "$D/$(basename "$S")" | awk '{print $1}')
echo "$(date '+%F %T') sha_src=$hs sha_dst=$hd" >> "$LOG"
if [ "$hs" != "$hd" ] || [ -z "$hs" ]; then echo "VPIPE_MIGRATE_FAIL sha mismatch (source kept)"; exit 1; fi
rm -f "$S"
echo "$(date '+%F %T') source removed; df=$(df -m /System/Volumes/Data | tail -1)" >> "$LOG"
echo "VPIPE_MIGRATE_OK 32G freed; sha verified $hd"
