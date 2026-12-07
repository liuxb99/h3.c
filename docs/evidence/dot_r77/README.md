# R77 — BF16 FL2VA conditioning order

The [official FL2VA policy](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/numerics.py) changes the normalized keyframe latents to the prompt dtype, normally BF16. Its [wrapper](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/wrapper.py) then widens them to F32 to apply the 0.999 signal plus 0.001 noise. Moving the cast to the model input instead is not equivalent. H3_FL2VA_BF16_CONDITION=1 explicitly applies round-to-nearest-even to the already-normalized fresh keyframe rows, then retains the same F32 augmentation. No change to default, Ref2VA, weight files or cached clean conditioning. Same prompt, source, canvas, model, adapter, sample seed and sampler as the R76 sampled run.

    bash docs/evidence/dot_r77/replay.sh
    ffmpeg -hide_banner -i .local-r76-keyframe-sampled/matched.mp4 -i .local-r77-bf16-conditioning/matched.mp4 -lavfi psnr -an -f null -

PSNR here compares two generated videos, not similarity to the pilot or a quality proxy.

The real 256×256 six-step native run produced 22 H.264 frames at 24 fps and an AAC stream. All five sampled frames (0, 5, 11, 16, 21) remain repeating chromatic patterns without a discernible pilot. **Visual FAIL**. 6,143 of 6,144 normalized values changed; RMS 0.0018448 confirms this path was exercised. See runtime.txt for actual resources and hashes. Strata health matched before and after; no service control.
