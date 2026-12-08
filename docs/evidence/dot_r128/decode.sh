#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
python3 - <<'PY' | bash -s
from pathlib import Path
p=Path("docs/evidence/dot_r121/replay.sh").read_text().replace(".local-r121-clean-decode",".local-r128-teacher-decode")
p=p.replace('$HOME/ComfyUI-Shared/input/ref_pilot_profile.png','$PWD/.local-r127-motion/first.png')
lines=p.splitlines()
i=next(i for i,l in enumerate(lines) if "prepare.py" in l)
lines[i:i+1]=['''cp .local-r125-input/teacher-video.f32 "$E/noise.f32"
cp .local-r128-input/teacher-video.f32 "$E/clean0.f32"
cp .local-r127-motion/tail-padded.f32 "$E/clean2.f32"
cp .local-r128-smoke-locked-renoise/taps/video_latent_final_f32_43008x1_f32.raw "$E/terminal.f32"
printf '%s\\n' 'clean0=noised motion; clean2=unnoised motion VAE; terminal=teacher prediction' > "$E/input.json"''']
print("\n".join(lines))
PY
