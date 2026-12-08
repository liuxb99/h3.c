#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test -x .local-r135-bin/h3
test "$#" -eq 2 && [[ "$2" =~ ^[123]$ ]]
unset H3_GGUF_GGML_AB H3_PACKED_DIAG_GAINS H3_PIKA_TEXT_FIXTURE_BF16
unset H3_GGUF_GGML_INPUT_VIEW H3_GGUF_GGML_OUTPUT_VIEW
case "$1" in
 pages) mode=block; suffix="pages-$2"; export H3_GGUF_GGML_INPUT_VIEW=1 H3_GGUF_GGML_OUTPUT_VIEW=1;;
 control) mode=block; suffix="control-$2";;
 *) exit 2;;
esac
export H3_R113_MODE="$mode" H3_PACKED_STAGE_TIMING=1 H3_GGUF_GGML_MM=1 H3_GGUF_GGML_MAPPED=1 H3_PACKED_MLP_TILE=192
unset H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR
python3 - <<'PY' | bash -s -- "$mode" "-$suffix"
from pathlib import Path
import os
s=Path("docs/evidence/dot_r107/replay.sh").read_text().replace(".local-r107-",".local-r136-")
s=s.replace("H3_DIT_MAX_PACKED_ROWS=800","H3_DIT_MAX_PACKED_ROWS=1000")
# Keep the read-only full hash and stricter one-second responsiveness check:
key_health='--max-time 3 http://127.0.0.1:8080/health > "'+chr(36)+'E/health.latest.json"'

changes=[("export H3_PACKED_ROW_AUDIT_DIR=","# disabled export H3_PACKED_ROW_AUDIT_DIR="),
         ("./h3 ","./.local-r135-bin/h3 "),
         ("./h3 >","./.local-r135-bin/h3 >")]
# The base runner has three ./h3 command/hash references under one spelling.
changes.pop()
changes.append((key_health,key_health.replace("max-time 3","max-time 1")))
marker="for a,b in ["
s=s.replace("assert s.count(a)==1,a","assert s.count(a)==(3 if a=='./h3 ' else 1),a")
if os.environ["H3_R113_MODE"]=="smoke":
 d=chr(36); key='--first-frame "'+d+'REF"'
 changes.append((key,key+' --last-frame "'+d+'REF"'))
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in changes)+",")
print(s)
PY
