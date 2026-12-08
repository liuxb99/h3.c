#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
case "$1" in
block) export H3_R83_WIDTH=1344 H3_R83_HEIGHT=768 H3_R83_FRAMES=124 H3_DIT_MAX_PACKED_ROWS=40000 H3_PACKED_BLOCK_PROBE=1;;
smoke) unset H3_PACKED_BLOCK_PROBE; export H3_R83_WIDTH=256 H3_R83_HEIGHT=256 H3_R83_FRAMES=22 H3_DIT_MAX_PACKED_ROWS=800;;
*) exit 2;;
esac
export H3_R83_OUT="$PWD/.local-r107-$1${2:-}"
test ! -e "$H3_R83_OUT"
unset H3_DUMP_DIR H3_DIT_NATIVE_Q4K_DIAG H3_GGUF_MODEL H3_VISION_AUDIT_DIR H3_VAE_BF16
export H3_PACKED_LORA_STAGE_REUSE=1 H3_PACKED_F32_STAGE_REUSE=1 H3_PACKED_METAL_TOKEN_PAIR=0
export H3_FL2VA_CENTER_CROP=1 H3_PIKA_NATIVE_CLEAN_VELOCITY=1 H3_PIKA_TIME_SILU_FP32=1 H3_PIKA_GATE_BF16_PRODUCT=1
export H3_DIT_F32_FINAL=1 H3_PIKA_RAW_HEAD_F32=1 H3_GGUF_QKV_LAYOUT=identity H3_MEM_LOG=1 H3_STREAM_RGB=1
export H3_DIT_EXACT_SDPA_TILE=192
expected='8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c'
test "$(curl -fsS --max-time 3 http://127.0.0.1:8080/health | shasum -a 256 | cut -d ' ' -f1)" = "$expected"
test "$(memory_pressure -Q | awk '/free percentage/{gsub(/%/,"",$NF);print $NF}')" -ge 75
! pgrep -x h3
owned="$H3_R83_OUT-guard.sh"
python3 - "$owned" "$expected" <<'PY'
import pathlib,sys
s=pathlib.Path("docs/evidence/dot_r83/replay.sh").read_text()
for a,b in [
 ('256x256|448x256|480x480)', '256x256|1344x768)'),
 ('  22) SAMPLE=', '  124) [[ "$W"x"$H" == 1344x768 && "$H3_PACKED_BLOCK_PROBE" == 1 ]]; SAMPLE=();;\n  22) SAMPLE='),
 ('  sleep 6','  sleep 2'), ('bad>=2','bad>=1'), ('age>980','age>320'), ('free:-0} -lt 50','free:-0} -lt 60'),
 ('"$E/health.latest.json" && health=1', '''"$E/health.latest.json" && [[ "$(shasum -a 256 "$E/health.latest.json" | cut -d ' ' -f1)" == "'''+sys.argv[2]+'''" ]] && health=1'''),
 ('if [[ "$rc" != 0 ]]', '''if [[ "$FRAMES" == 124 && "$rc" != 0 ]] && ! test -s "$E/matched.mp4" && grep -qF '[h3-packed-block-probe] complete; stopped before block 1' "$E/engine.log"; then
  echo 'PRODUCED: one real DiT block only; no video' > "$E/status"; exit 0
fi
if [[ "$rc" != 0 ]]''')
]:
 assert s.count(a)==1,a
 s=s.replace(a,b)
with pathlib.Path(sys.argv[1]).open('x') as f:f.write(s)
PY
bash -n "$owned"
bash "$owned"
