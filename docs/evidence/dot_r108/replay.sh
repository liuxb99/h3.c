#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test "$#" -eq 2
[[ "$1" == block || "$1" == smoke ]]
unset H3_PACKED_MLP_TILE H3_PACKED_ROW_AUDIT_DIR H3_PACKED_MLP_AB
case "$2" in
baseline) ;;
tiled) export H3_PACKED_MLP_TILE=192;;
compare) [[ "$1" == smoke ]]; export H3_PACKED_MLP_AB=1;;
*) exit 2;;
esac
# Use the same R107 guarded input and sampling; both A/B arms disable
# projection dumps, which would read scratch that isn't live after a tile.
python3 - <<'PY' | bash -s -- "$1" "-$2"
from pathlib import Path
s=Path("docs/evidence/dot_r107/replay.sh").read_text()
s=s.replace(".local-r107-",".local-r108-")
d=chr(36)
s=s.replace("expected=","if [[ -n \""+d+"{H3_PACKED_MLP_AB:-}\" ]]; then export H3_PACKED_BLOCK_PROBE=1; fi\nexpected=",1)
s=s.replace('[[ "$FRAMES" == 124 && "$rc" != 0 ]]','[[ -n "'+d+'{H3_PACKED_BLOCK_PROBE:-}" && "$rc" != 0 ]]')

s=s.replace("for a,b in [","for a,b in [\n ('export H3_PACKED_ROW_AUDIT_DIR=', '# disabled export H3_PACKED_ROW_AUDIT_DIR='),")
print(s)
PY
