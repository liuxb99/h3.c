#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
python3 - <<'PY' | bash -s
from pathlib import Path
p=Path("docs/evidence/dot_r121/replay.sh").read_text().replace(".local-r121-clean-decode",".local-r125-teacher-decode")
lines=p.splitlines()
i=next(i for i,l in enumerate(lines) if "prepare.py" in l)
lines[i:i+1]=['''cp .local-r121-clean-decode/noise.f32 "$E/noise.f32"
cp .local-r125-input/teacher-video.f32 "$E/clean0.f32"
cp .local-r124-smoke-locked-renoise/taps/video_latent_final_f32_43008x1_f32.raw "$E/clean2.f32"
cp .local-r125-smoke-locked-renoise/taps/video_latent_final_f32_43008x1_f32.raw "$E/terminal.f32"
printf '%s\\n' 'anchor=repeated still; noise=pure noise; clean0=noised known image; clean2=free-run baseline final; terminal=teacher prediction' > "$E/input.json"''']
print("\n".join(lines))
PY
