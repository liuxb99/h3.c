# R93 — Pika's source head predicts clean-minus-noise velocity

The [pinned official Pika wrapper](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py#L252-L262)
constructs clean x0 by **adding** sigma times the transformer's raw
target output, for both modalities. The existing C flow helper uses
the opposite (epsilon-minus-clean) convention and subtracts. The packed
forward path exposed the output heads directly to that helper without
converting the convention. An offline row audit finds nine sampled rows
of each original F32 output head in the local GGUF exactly match the
local original FL2VA source (96,768 coefficients, cosine +1, zero
relative L2); the stored heads are not pre-negated.

Opt-in H3_PIKA_NATIVE_CLEAN_VELOCITY=1 negates the raw packed velocities
once, immediately before the native flow helper and its clean-latent
audit. It is restricted to packed re-noising; regular Euler, Ref2VA
and default configurations are not changed. Neither tensor weights,
text encoder, LoRA, cache nor seeds are changed for the same R91
center-cropped 256²×22 camera case.

    bash docs/evidence/dot_r93/replay.sh
    bash docs/evidence/dot_r89/collect.sh .local-r93-velocity-sign
    PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r93/check_head_sign.py \
      /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
      /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json

Compare to actual R91 control metadata. Head audit reads under 0.4 MB
from each side and does not execute any other weights.

## Results

Same reference as R91: final aligned x0 cosine −.0416→+.0329, final
relative L2 1.256→1.128, but shifted/last controls +.0281/+.0627.
This is improvement in one measure, not strong spatial acquisition.
Real 256²×22 H.264/AAC at 24 fps; sampled BF16 2,304/2,304 exact.
Elapsed 465.08 s for this run (stages already slower before changing
velocity; not a timing comparison), RSS 28.09 GB, footprint 3.24 GB.
The five rendered panels are now darker/less saturated instead of harsh
color, but still have mosaic noise, no coherent subject or movement;
**visual FAIL**. The corrected source convention is meaningful and
should be used in future packed Pika diagnostics, but not only to
claim this weight works. No different weights and byte-identical
read-only Strata health and swap.
