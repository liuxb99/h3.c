#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test "$#" -eq 1
case "$1" in
192|384) mode=block;;
dual480) mode=smoke;;
*) exit 2;;
esac
export H3_R111_CASE="$1" H3_PACKED_STAGE_TIMING=1
unset H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR
export H3_PACKED_MLP_TILE=192
if [[ "$1" == 384 ]]; then export H3_PACKED_MLP_TILE=384; fi
python3 - <<'PY' | bash -s -- "$mode" "-$1"
from pathlib import Path
import os
s=Path("docs/evidence/dot_r107/replay.sh").read_text()
s=s.replace(".local-r107-",".local-r111-")
marker="for a,b in ["
insertion=[('export H3_PACKED_ROW_AUDIT_DIR=', '# disabled export H3_PACKED_ROW_AUDIT_DIR=')]
case=os.environ["H3_R111_CASE"]
if case=="384":
    insertion.append(("export H3_PACKED_TOKEN_TILE=192","export H3_PACKED_TOKEN_TILE=384"))
if case=="dual480":
    d=chr(36)
    keyline='--first-frame "'+d+'REF"'
    insertion.append((keyline,keyline+' --last-frame "'+d+'REF"'))
    s=s.replace("256x256|1344x768)","256x256|1344x768|480x480)")
    s=s.replace("H3_R83_WIDTH=256 H3_R83_HEIGHT=256","H3_R83_WIDTH=480 H3_R83_HEIGHT=480")
    s=s.replace("H3_DIT_MAX_PACKED_ROWS=800","H3_DIT_MAX_PACKED_ROWS=5000").replace("age>320","age>540")
assert s.count(marker)==1
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in insertion)+",")
print(s)
PY
