#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test -x .local-r114-bin/h3
unset H3_GGUF_GGML_AB H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR
export H3_PACKED_STAGE_TIMING=1 H3_GGUF_GGML_MM=1 H3_GGUF_GGML_MAPPED=1 H3_PACKED_MLP_TILE=192
python3 - <<'PY' | bash -s -- smoke -mapped480-124
from pathlib import Path
s=Path("docs/evidence/dot_r107/replay.sh").read_text().replace(".local-r107-",".local-r116-")
s=s.replace("H3_R83_FRAMES=22 H3_DIT_MAX_PACKED_ROWS=800","H3_R83_FRAMES=124 H3_DIT_MAX_PACKED_ROWS=10500")
s=s.replace('  124) [[ "$W"x"$H" == 1344x768 && "$H3_PACKED_BLOCK_PROBE" == 1 ]]; SAMPLE=();;',
            '  124) [[ "$W"x"$H" == 256x256 ]]; SAMPLE=(0 31 62 93 123);;')
s=s.replace("H3_R83_WIDTH=256 H3_R83_HEIGHT=256","H3_R83_WIDTH=480 H3_R83_HEIGHT=480")
s=s.replace("256x256|1344x768)","256x256|1344x768|480x480)")
s=s.replace('[[ "$W"x"$H" == 256x256 ]]; SAMPLE=(0 31 62 93 123);;',
            '[[ "$W"x"$H" == 480x480 ]]; SAMPLE=(0 31 62 93 123);;')
s=s.replace("age>320","age>780")
# Keep R107 health/free/RSS checks; no synthetic success marker.
d=chr(36);key='--first-frame "'+d+'REF"'
changes=[("export H3_PACKED_ROW_AUDIT_DIR=","# disabled export H3_PACKED_ROW_AUDIT_DIR="),
         ("./h3 ","./.local-r114-bin/h3 "),
         (key,key+' --last-frame "'+d+'REF"')]
marker="for a,b in ["
s=s.replace("assert s.count(a)==1,a","assert s.count(a)==(3 if a=='./h3 ' else 1),a")
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in changes)+",")
print(s)
PY
