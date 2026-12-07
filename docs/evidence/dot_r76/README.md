# R76 — native, independently seeded FL2VA VAE posterior

The native keyframe encoder previously discarded all 24 log-variance channels and passed the normalized mean. The [released Pika conditioner](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/conditioning.py) uses seed 42, posterior sampling, and half rounding. The [pinned Diffusers implementation](https://github.com/huggingface/diffusers/blob/e502c0c5da3d25121e17942b795197dcfdb10bad/src/diffusers/modular_pipelines/minimax_h3/encoders.py) rounds the sample to binary16 *before* F32 normalization.

H3_FL2VA_SAMPLE_KEYFRAME=1 enables this order for actual first/last-frame image encodes. Stitch mean and log variance before the sample, then use a separate native RNG and preserve the old mean option. Prepared/conditioning cache keys separate the modes. Ref2VA, weights, and default behavior are unchanged. This does not match PyTorch CPU's bit stream; the tested change is distribution, operation order, and repeatability. Pika's separate [BF16 conditioning policy](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/numerics.py) is applied to the normalized latent *before augmentation*; that separate boundary is not included in this experiment.

Run in the isolated Mac worktree. The scripts require the existing local VAE, compact FL2VA DiT, matching adapter, quantized TE and local pilot image. Model files, reference, MP4 and frame strips stay outside Git. Compare 0/5/11/16/21 from both genuine MP4s. Measured output, not the act of exporting an MP4, determines visual status.

    bash docs/evidence/dot_r76/replay.sh
    bash docs/evidence/dot_r76/check-posterior.sh
    make h3_tests && ./h3_tests

## Outcome

Both matched compact six-step runs produced a 256×256 H.264 MP4 with AAC, 22 decoded video frames at 24 fps. Direct visual inspection of frames 0, 5, 11, 16, 21: chromatic noise and repeating patterns, no recognizable pilot, no motion that can be judged. **Visual FAIL**, no promotion and no resolution increase. Runtime differences are not a speedup claim; the earlier control had cold I/O (VAE encoder wall 19.226 s versus subsecond warm). Actual posterior normalized std RMS at 256×256 was 0.03821. The tiled 320×256 test additionally checks exact rerun at seed 42, different output at seed 43, a difference from legacy mean and finite latents. 1,779 native host checks pass. See runtime.txt for commands' outputs, SHA256, measured RSS/footprint and identical Strata health; no service control actions. Remaining conditioning boundary is separate pre-augmentation BF16. No weight download or expansion.
