#!/bin/bash
# Full weighted temporal extent, low canvas. No use of R100 approval.
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=124
export H3_DIT_MAX_PACKED_ROWS="${H3_R103_ROW_LIMIT:-3100}"
export H3_R83_OUT="${1:-$PWD/.local-r103-iq1s-124}"
[[ "$(dirname "$H3_R83_OUT")" = "$PWD" ]]
test ! -e "$H3_R83_OUT"
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1
export H3_PACKED_METAL_TOKEN_PAIR=0 H3_PACKED_ANCHOR_AUDIT=1
export H3_FL2VA_CENTER_CROP=1 H3_PACKED_ANCHOR_ZERO_DIAG=0
export H3_PIKA_NATIVE_CLEAN_VELOCITY=1 H3_PIKA_TIME_SILU_FP32=1 H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_PIKA_RAW_HEAD_AUDIT=1
export H3_FL2VA_NEUTRAL_VISION_DIAG=0 H3_GGUF_QKV_LAYOUT=identity
export H3_MEM_LOG=1 H3_STREAM_RGB=1
unset H3_DIT_NATIVE_Q4K_DIAG H3_GGUF_MODEL H3_GGUF_IQ1S_SHADERS H3_DUMP_DIR H3_VISION_AUDIT_DIR H3_VAE_BF16
owned="$H3_R83_OUT-guard.sh"
test ! -e "$owned"
expected='8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c'
test "$(curl -fsS --max-time 3 http://127.0.0.1:8080/health | shasum -a 256 | cut -d ' ' -f1)" = "$expected"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 70
! pgrep -x h3
# Keep the verified IQ1_S path and all command/model parameters. Pin just the
# additional 124f case, require same health reply bytes each poll, and tighten
# free memory and sampling. No edit to the frozen R83 runner.
python3 - "$owned" "$expected" <<'PY'
import pathlib,sys
s=pathlib.Path('docs/evidence/dot_r83/replay.sh').read_text()
replacements=[
 ('  22) SAMPLE=(0 5 11 16 21);;', '  124) [[ "$W"x"$H" == 256x256 ]]; SAMPLE=(0 31 62 93 123);;'),
 ('  sleep 6','  sleep 2'),
 ('bad>=2','bad>=1'),
 ('age>980','age>1000'),
 ('free:-0} -lt 50','free:-0} -lt 55'),
 ('"$E/health.latest.json" && health=1',
 '"$E/health.latest.json" && [[ "$(shasum -a 256 "$E/health.latest.json" | cut -d\' \' -f1)" == "'+sys.argv[2]+'" ]] && health=1'),
]
for a,b in replacements:
 if s.count(a)!=1:raise RuntimeError(a)
 s=s.replace(a,b)
assert '/minimax_h3_fl2va_pruned-IQ1_S.gguf' in s and 'pruned-Q4_K' not in s
p=pathlib.Path(sys.argv[1])
with p.open('x') as f:f.write(s)
PY
bash "$owned"
