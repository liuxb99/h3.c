#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22
export H3_R83_OUT="${1:-$PWD/.local-r104-tiled-ref}"
test "$(dirname "$H3_R83_OUT")" = "$PWD"
export H3_DIT_EXACT_SDPA_TILE=192 H3_DIT_MAX_PACKED_ROWS=850
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1 H3_PIKA_TIME_SILU_FP32=1 H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_PIKA_RAW_HEAD_AUDIT=1
export H3_FL2VA_NEUTRAL_VISION_DIAG=0 H3_GGUF_QKV_LAYOUT=identity
export H3_MEM_LOG=1 H3_STREAM_RGB=1
unset H3_DIT_NATIVE_Q4K_DIAG H3_GGUF_MODEL H3_GGUF_IQ1S_SHADERS H3_DUMP_DIR H3_VISION_AUDIT_DIR H3_VAE_BF16 H3_SOL_ATTN_TAU
expected='8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c'
test "$(curl -fsS --max-time 3 http://127.0.0.1:8080/health | shasum -a 256 | cut -d ' ' -f1)" = "$expected"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 70
! pgrep -x h3
tmp="$H3_R83_OUT-guard.sh"
python3 - "$tmp" "$expected" <<'PY'
from pathlib import Path
import sys
s=Path('docs/evidence/dot_r83/replay.sh').read_text()
for a,b in [('  sleep 6','  sleep 2'),('bad>=2','bad>=1'),
            ('free:-0} -lt 50','free:-0} -lt 55'),
            ('"$E/health.latest.json" && health=1',
             '"$E/health.latest.json" && [[ "$(shasum -a 256 "$E/health.latest.json" | cut -d\' \' -f1)" == "'+sys.argv[2]+'" ]] && health=1')]:
    assert s.count(a)==1;s=s.replace(a,b)
assert 'pruned-IQ1_S.gguf' in s and 'pruned-Q4_K' not in s
with Path(sys.argv[1]).open('x') as f: f.write(s)
PY
bash "$tmp"
