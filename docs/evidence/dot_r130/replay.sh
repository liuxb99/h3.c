#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
test -x .local-r129-bin/h3
unset H3_GGUF_GGML_AB H3_PACKED_LORA_B_CACHE H3_PACKED_MLP_AB H3_PACKED_ROW_AUDIT_DIR H3_INIT_VIDEO_BIN H3_ZERO_AUDIO
test "$#" = 1 && [[ "$1" = 2 || "$1" = 4 || "$1" = 5 ]]
export H3_R119_CONTROL="$1"
if [[ "$1" = 2 ]]; then
  unset H3_PIKA_TEXT_FIXTURE_BF16
else
  dir="$PWD/.local-r130-smoke-locked-2/taps"
  set -- "$1" "$dir"/e1_text_source_*x5120_bf16.raw
  test "$#" = 2 && test -s "$2"
  export H3_PIKA_TEXT_FIXTURE_BF16="$2"
fi
case "$1" in
 2|4|5) unset H3_PIKA_MATCHED_EULER ;;
 *) exit 2 ;;
esac
export H3_PIKA_TEACHER_LAST_STEP=1 H3_PIKA_TEACHER_INDEX="$1"
export H3_INIT_VIDEO_BIN="$PWD/.local-r130-input-$1/teacher-video.f32"
export H3_PIKA_TEACHER_AUDIO_F32="$PWD/.local-r130-input-$1/teacher-audio.f32"
test -s "$H3_INIT_VIDEO_BIN" && test -s "$H3_PIKA_TEACHER_AUDIO_F32"
export H3_PIKA_ADALN_BF16_STAGES=1 H3_PIKA_ROPE_BF16_STAGES=1
export H3_PIKA_SWIGLU_BF16_STAGE=1
export H3_GGUF_GGML_MM=1 H3_GGUF_GGML_MAPPED=1
unset H3_PACKED_MLP_TILE
python3 - <<'PY' | bash -s -- smoke "-locked-$1"
from pathlib import Path
import os
s=Path("docs/evidence/dot_r107/replay.sh").read_text().replace(".local-r107-",".local-r130-")
s=s.replace("H3_DIT_MAX_PACKED_ROWS=800","H3_DIT_MAX_PACKED_ROWS=1000")
d=chr(36)
key='--first-frame "'+d+'REF"'
changes=[("export H3_PACKED_ROW_AUDIT_DIR=", "# disabled export H3_PACKED_ROW_AUDIT_DIR="),
         ("./h3 ", "./.local-r129-bin/h3 "),
         (key,key+' --last-frame "'+d+'LAST_REF"'),
         ('REF="'+d+'HOME/ComfyUI-Shared/input/ref_pilot_profile.png"',
          'REF="'+d+'PWD/.local-r130-motion/first.png"\nLAST_REF="'+d+'PWD/.local-r130-motion/last.png"'),
         ("P='A pilot in a black flight helmet with a glowing orange visor slowly turns their head in a dim aircraft hangar. Keep the helmet, visor and suit consistent. A continuous photorealistic shot, no cuts and no overlays.'",
          "P='In a continuous photorealistic camera push, a single black-suited pilot with a bright orange visor approaches the camera inside a dim blue-lit hangar. Maintain the pilot and hangar. No cuts, text, or overlays.'"),
         ('mkdir "'+d+'E/rows"', '''mkdir "$E/rows" "$E/taps"
export H3_DUMP_DIR="$E/taps" H3_DUMP_ALL=0 H3_DUMP_SAMPLER_ONLY=1 H3_DUMP_STEPS="$H3_PIKA_TEACHER_INDEX" H3_DUMP_BLOCKS=0,49
taps=step0_denoise_input_latents,step0_denoise_input_audio,video_latent_final_f32
for i in {0..5}; do
  taps="$taps,s${i}_model_raw_f32,s${i}_audio_raw_f32,s${i}_latent_after_euler_f32,s${i}_audio_after_euler_f32"
done
export H3_DUMP_TAPS="$taps" H3_DUMP_QUOTA_GB=0.12 H3_DUMP_MIN_FREE_GB=5''')]
marker="for a,b in ["
s=s.replace("assert s.count(a)==1,a","assert s.count(a)==(3 if a=='./h3 ' else 1),a")
s=s.replace(marker,marker+"\n"+",\n".join(" "+repr(x) for x in changes)+",")
s=s.replace("after_euler", "after_renoise")
print(s)
PY
