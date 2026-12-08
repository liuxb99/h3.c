#!/bin/bash
set -euo pipefail
cd "$HOME/AI/wt-dot-h3c-metal"
test "$(git branch --show-current)" = rd/dot-h3c-metal
E=.local-r125-input
mkdir "$E"
REF="$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
VAE=/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/video_vae/source
expected=8e7f2d953d931f53c37f9663cc834fe3d58daf3909c44e9201725e81a3a7376c
health(){ curl -fsS --max-time 1 http://127.0.0.1:8080/health; }
freepct(){ memory_pressure -Q|awk '/free percentage/{gsub(/%/,"",$NF);print $NF}'; }
health > "$E/health.before.json"
test "$(shasum -a 256 "$E/health.before.json"|cut -d' ' -f1)" = "$expected"
sysctl vm.swapusage > "$E/swap.before.txt"
trap 'health > "$E/health.after.json" || true; sysctl vm.swapusage > "$E/swap.after.txt"' EXIT
test "$(freepct)" -ge 75
if pgrep -x h3 || pgrep -f '^./h3_dot_r121_vae '; then exit 2; fi
export H3_VAE_LOW_MEM=1 H3_VAE_TILE_PIXELS=256
unset H3_VAE_BF16
/usr/bin/time -l ./h3_dot_r121_vae "$VAE" "$REF" "$E/observed-repeated.f32" > "$E/encode.log" 2>&1 &
timer=$!
for i in {1..30}; do
    kill -0 "$timer" 2>/dev/null || break
    child=$(pgrep -P "$timer" -f 'h3_dot_r121_vae' || true)
    rss=0; if [[ "$child" =~ ^[0-9]+$ ]]; then rss=$(ps -p "$child" -o rss= | tr -d ' '); fi
    if [[ "$(health | shasum -a 256 | cut -d' ' -f1)" != "$expected" ||
          "$(freepct)" -lt 68 || ${rss:-0} -gt 26214400 || "$i" -eq 30 ]]; then
        if [[ "$child" =~ ^[0-9]+$ ]]; then kill -TERM "$child" || true; else kill -TERM "$timer" || true; fi
        wait "$timer" || true; exit 1
    fi
    sleep 2
done
wait "$timer"
python3 docs/evidence/dot_r125/prepare.py "$E" .local-r124-smoke-locked-renoise > "$E/inputs.json"
