#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
mkdir .local-r128-input
cp .local-r127-motion/tail-padded.f32 .local-r128-input/observed-repeated.f32
python3 docs/evidence/dot_r125/prepare.py .local-r128-input .local-r126-smoke-locked-renoise > .local-r128-input/inputs.json
