#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test "$#" -eq 1
case "$1" in first|both) export H3_R109_ANCHORS="$1";; *) exit 2;; esac
export H3_PACKED_MLP_TILE=192
unset H3_PACKED_ROW_AUDIT_DIR H3_PACKED_MLP_AB
python3 - <<'PY' | bash -s -- smoke "-$1"
from pathlib import Path
import os
s=Path("docs/evidence/dot_r107/replay.sh").read_text()
d=chr(36)
s=s.replace(".local-r107-",".local-r109-")
s=s.replace("H3_DIT_MAX_PACKED_ROWS=800","H3_DIT_MAX_PACKED_ROWS=1000")
marker="for a,b in ["
keyline='--first-frame "'+d+'REF"'
insertion=[('export H3_PACKED_ROW_AUDIT_DIR=', '# disabled export H3_PACKED_ROW_AUDIT_DIR=')]
if os.environ["H3_R109_ANCHORS"]=="both":
    insertion.append((keyline,keyline+' --last-frame "'+d+'REF"'))
assert s.count(marker)==1
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in insertion)+",")
print(s)
PY
