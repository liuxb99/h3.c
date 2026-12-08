#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test -x .local-r114-bin/h3
unset H3_GGUF_GGML_AB H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR
unset H3_PIKA_MATCHED_EULER H3_PIKA_TEXT_FIXTURE_BF16 H3_DUMP_ALL H3_DUMP_SAMPLER_ONLY H3_INIT_VIDEO_BIN H3_ZERO_AUDIO
export H3_PACKED_STAGE_TIMING=1 H3_GGUF_GGML_MM=1 H3_GGUF_GGML_MAPPED=1 H3_PACKED_MLP_TILE=192
python3 - <<'PY' | bash -s -- smoke -target
from pathlib import Path
s=Path("docs/evidence/dot_r107/replay.sh").read_text().replace(".local-r107-",".local-r120-")
s=s.replace("H3_R83_FRAMES=22 H3_DIT_MAX_PACKED_ROWS=800","H3_R83_FRAMES=124 H3_DIT_MAX_PACKED_ROWS=43500")
s=s.replace("H3_R83_WIDTH=256 H3_R83_HEIGHT=256","H3_R83_WIDTH=1344 H3_R83_HEIGHT=768")
s=s.replace('  124) [[ "$W"x"$H" == 1344x768 && "$H3_PACKED_BLOCK_PROBE" == 1 ]]; SAMPLE=();;',
            '  124) [[ "$W"x"$H" == 1344x768 ]]; SAMPLE=(0 31 62 93 123);;')
s=s.replace("age>320","age>3120")
s=s.replace("free:-0} -lt 60","free:-0} -lt 68")
# Preserve exact byte match; abort this job if the read-only health endpoint
# cannot answer within one second. No service operations.
d=chr(36);key='--first-frame "'+d+'REF"'
changes=[("export H3_PACKED_ROW_AUDIT_DIR=","# disabled export H3_PACKED_ROW_AUDIT_DIR="),
         ("./h3 ","./.local-r114-bin/h3 "),
         (key,key+' --last-frame "'+d+'REF"')]
latest='--max-time 3 http://127.0.0.1:8080/health > "'+d+'E/health.latest.json"'
changes.append((latest,latest.replace("max-time 3","max-time 1")))
marker="for a,b in ["
s=s.replace("assert s.count(a)==1,a","assert s.count(a)==(3 if a=='./h3 ' else 1),a")
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in changes)+",")
print(s)
PY
