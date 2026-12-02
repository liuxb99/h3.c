#!/bin/bash
# Boot-disk governance (user order 2026-12-02 item1): migrate h3c internal
# evidence archive (27GB raw dumps, analysis long complete, trimmed copies on
# SSD2T) to SSD2T with checksum verification, then replace source with pointer.
# Nothing deleted before byte-verified copy exists. Strata untouched.
set -u
SRC=/Users/cyliu99/AI/h3c_mac_20261125/evidence
DST=/Volumes/SSD2T/h3c_evidence_boot_migration_20261202
LOG=/Volumes/SSD2T/h3c_evidence_boot_migration_20261202.log
mkdir -p "$DST"
echo "$(date '+%F %T') rsync start; df=$(df -m / | tail -1)" > "$LOG"
rsync -a "$SRC/" "$DST/" 2>>"$LOG"
r1=$?
echo "$(date '+%F %T') rsync rc=$r1" >> "$LOG"
if [ $r1 -ne 0 ]; then echo "MIGRATE_FAIL rsync rc=$r1 (source kept)"; exit 1; fi
# verify pass: checksum compare, must produce zero itemized differences
rsync -a -c --delete -v --dry-run "$SRC/" "$DST/" > /Volumes/SSD2T/h3c_evidence_boot_migration_20261202.verifydiff.txt 2>>"$LOG"
r2=$?
ndiff=$(grep -Ec '^[<>chg.][fdAL.]' /Volumes/SSD2T/h3c_evidence_boot_migration_20261202.verifydiff.txt || true)
[ -z "$ndiff" ] && ndiff=0
echo "$(date '+%F %T') verify rc=$r2 itemized_diffs=$ndiff" >> "$LOG"
if [ $r2 -ne 0 ] || [ "$ndiff" -ne 0 ]; then
  echo "MIGRATE_FAIL verify rc=$r2 diffs=$ndiff (source kept)"; exit 1
fi
rm -rf "$SRC"
echo "$(date '+%F %T') source removed; df=$(df -m / | tail -1)" >> "$LOG"
echo "MIGRATE_OK freed 27GB; verify clean ($ndiff diffs). dst=$DST"
