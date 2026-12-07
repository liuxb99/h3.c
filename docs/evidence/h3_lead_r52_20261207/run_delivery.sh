#!/bin/zsh
# R52 delivery run: official Ref2VA convrot-int8 trunk + Pika H3 Flex LoRA,
# 6-step shift-12 schedule, single clip 1344x768x124.
# Guardrails: Strata 8080 is never touched; only read-only health probes.
set -u
cd "$(dirname "$0")/../../.."
MODEL=/Volumes/SSD2T/models/MiniMax-H3-h3c-built
LORA="/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors"
REF=/Users/cyliu99/ComfyUI-Shared/input/ref_pilot_profile.png
OUTDIR=${OUTDIR:-docs/evidence/h3_lead_r52_20261207/delivery_6step}
mkdir -p "$OUTDIR"
PROMPT_FILE=$OUTDIR/prompt.txt
if [ ! -f "$PROMPT_FILE" ]; then
  cat > "$PROMPT_FILE" <<'PROMPT'
subject_definitions:
<Subject 1> is the single character defined exclusively by <Picture 1>. The picture supplies character identity and design only, not the target composition or action.

summary:
A ten-second photorealistic scene shows <Subject 1>, a pilot in a black flight helmet with a glowing orange visor, standing in a dim hangar and slowly turning the helmet toward the camera.

retention_analysis:
<Subject 1> (appears throughout Shot 1): partially_preserved. Preserve the helmet silhouette, the black suit, and the exact orange visor glow pattern. Do not reproduce the reference background or any studio lighting setup.

detailed_description:
Photorealistic live-action cinematography inside a dim aircraft hangar at dusk. A single practical light from the open hangar door rakes across the helmet; the orange visor catches and holds the warm glow. Fine dust drifts in the light beam. Shallow depth of field, natural film grain, restrained teal-and-amber color grade.

[Shot 1] One continuous ten-second shot, medium close-up, eye level, helmet centred with space above and beside it. The camera makes a very slow, subtle push inward and holds focus on the visor.

From 00:00 to 00:03.000, <Subject 1> stands still, breathing slowly; the orange visor light pulses faintly with each breath; dust motes drift past the lens.

From 00:03.000 to 00:07.000, <Subject 1> slowly turns the helmet toward the camera; the visor glow brightens as it faces the lens, and the hangar lights glint along the curved black helmet shell.

From 00:07.000 to 00:10.000, <Subject 1> holds the gaze steady, the visor settles into a steady warm glow, and the camera comes to rest. Exactly one character. Normal real-time movement. No slow motion, cuts, mirrors, extra figures, identity drift, helmet removal, subtitles, logos, or watermarks.

overall_soundscape:
Quiet hangar room tone, distant wind through the open door, faint metal creaks, soft breathing filtered through the helmet. No dialogue.

non_diegetic_music:
None.
PROMPT
fi
PROMPT_TEXT=$(cat "$PROMPT_FILE")

STEPS=${STEPS:-6}
WIDTH=${WIDTH:-1344}
HEIGHT=${HEIGHT:-768}
FRAMES=${FRAMES:-124}
SEED=${SEED:-20261207}
COND=${COND:-$OUTDIR/cond_r52.cond}
TAG=${TAG:-r52_1344x768_124f_6step}

health_before=$(curl -s -m 5 http://127.0.0.1:8080/health || echo DOWN)
echo "[strata] before: $health_before"

if [ -f "$COND" ] && [ "${USE_COND:-1}" = "1" ]; then
  COND_ARGS=(--cond-file "$COND")
else
  COND_ARGS=(--dump-cond "$COND")
fi

# R52 native convrot mode (proven correct at 1344x768) + adapter fold.
export H3_NATIVE_INT8=1
export H3_LORA="$LORA"
export H3_R17_IDENTITY=off
# Official Pika H3 Flex sampling contract (ref2va/manifest.json): knots
# [1000,750,500,250,100,40,0] on the 1000-scale, video_shift 12.0 -> the
# exact sigma ladder the O87 workflow feeds KSampler (euler, 6 segments).
export H3_SIGMA_VIDEO_CSV="1,0.972972973,0.923076923,0.8,0.571428571,0.333333333"
# R52: Ref2VA conditioning replay -- the H3C1 file carries the text
# embedding *and* the patchified reference rows, so the 62 GiB Qwen3-VL
# load and the reference VAE encode are skipped on every rerun.
/usr/bin/time -l ./h3 -d "$MODEL" \
  --ref-image "$REF" \
  ${COND_ARGS[@]} \
  -p "$PROMPT_TEXT" \
  --width "$WIDTH" --height "$HEIGHT" --frames "$FRAMES" \
  --steps "$STEPS" --seed "$SEED" --use-int8-row-fc2 \
  --profile -o "$OUTDIR/$TAG.mp4" \
  > "$OUTDIR/$TAG.log" 2>&1
rc=$?
health_after=$(curl -s -m 5 http://127.0.0.1:8080/health || echo DOWN)
echo "[strata] after: $health_after"
echo "rc=$rc"
tail -25 "$OUTDIR/$TAG.log"
