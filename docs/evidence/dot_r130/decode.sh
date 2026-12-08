#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
python3 - <<'PY' | bash -s
from pathlib import Path
p=Path("docs/evidence/dot_r121/replay.sh").read_text().replace(".local-r121-clean-decode",".local-r130-gain-decode")
p=p.replace('$HOME/ComfyUI-Shared/input/ref_pilot_profile.png','$PWD/.local-r130-motion/first.png')
lines=p.splitlines()
i=next(i for i,l in enumerate(lines) if "prepare.py" in l)
lines[i:i+1]=['''cp .local-r130-smoke-locked-4/taps/video_latent_final_f32_43008x1_f32.raw "$E/noise.f32"
cp .local-r130-smoke-locked-4/frozen-gain-proposal.f32 "$E/clean0.f32"
cp .local-r130-smoke-locked-5/taps/video_latent_final_f32_43008x1_f32.raw "$E/clean2.f32"
cp .local-r130-smoke-locked-5/frozen-gain-proposal.f32 "$E/terminal.f32"
printf '%s\\n' 'noise=unit knot4; clean0=fixed gain knot4; clean2=unit knot5; terminal=fixed gain knot5' > "$E/input.json"''']
print("\n".join(lines))
PY
