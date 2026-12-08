#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test -x .local-r114-bin/h3
test "$#" -eq 1
unset H3_GGUF_GGML_AB
case "$1" in
block|smoke) mode="$1"; suffix=ggml;;
ab) mode=block; suffix=ab; export H3_GGUF_GGML_AB=1;;
*) exit 2;;
esac
export H3_R113_MODE="$mode" H3_PACKED_STAGE_TIMING=1 H3_GGUF_GGML_MM=1 H3_GGUF_GGML_MAPPED=1 H3_PACKED_MLP_TILE=192
unset H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR
python3 - <<'PY' | bash -s -- "$mode" "-$suffix"
from pathlib import Path
import os
s=Path("docs/evidence/dot_r107/replay.sh").read_text().replace(".local-r107-",".local-r114-")
s=s.replace("H3_DIT_MAX_PACKED_ROWS=800","H3_DIT_MAX_PACKED_ROWS=1000")
changes=[("export H3_PACKED_ROW_AUDIT_DIR=","# disabled export H3_PACKED_ROW_AUDIT_DIR="),
         ("./h3 ","./.local-r114-bin/h3 "),
         ("./h3 >","./.local-r114-bin/h3 >")]
# The base runner has three ./h3 command/hash references under one spelling.
changes.pop()
marker="for a,b in ["
s=s.replace("assert s.count(a)==1,a","assert s.count(a)==(3 if a=='./h3 ' else 1),a")
if os.environ["H3_R113_MODE"]=="smoke":
 d=chr(36); key='--first-frame "'+d+'REF"'
 changes.append((key,key+' --last-frame "'+d+'REF"'))
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in changes)+",")
print(s)
PY
