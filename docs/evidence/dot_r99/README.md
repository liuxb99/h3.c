# R99: Does the Qwen image tower affect packed FL2VA?

This is distinct from R90, which removed the VAE anchor rows. Here only the
64 Qwen vision output rows and all three DeepStack tensors are zeroed
*after* computing the normal tower and before the Q4 language model reads
them. Token IDs, positions, prompt, VAE anchor path, seeds, checkpoints,
Pika adapter, schedule, canvas and software binary are otherwise held.
The neutral condition is a diagnostic, not a feature or replacement
workflow. The conditioning cache key explicitly separates it from the
normal path. Normal inference does not read or write any traces unless
asked. The opt-in tap refuses overwrites and limits each array to 2 MiB.
It is designed for one crop, not to export every image in a user request.

```sh
bash docs/evidence/dot_r99/replay.sh
PYTHONDONTWRITEBYTECODE=1 python3 docs/evidence/dot_r99/vision_oracle.py "$PWD" \
  /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model.safetensors.index.json
```

The independent CPU check starts with the actual post-fit float RGB;
it does not treat FFmpeg's crop/resize as byte-identical to Pillow. It
checks Qwen's two temporal copies in channel-major patch rows, 2×2
spatial merge order, position sampling and 2D rotary table. See
[the Qwen image processor reshape](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen2_vl/image_processing_qwen2_vl_fast.py#L215-L245)
and [the Qwen vision inputs and position path](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L583-L657).
This only validates the drawn model's first input/projection boundary,
not all vision blocks or the entire upstream language stack.

* The 393,216 packed vision input values and all 18,432 BF16 rotary
  entries match the independent CPU calculation. A row-major shuffle is
  measurably different. Checked 384 position values and the same number
  of original patch-projection-plus-position outputs: all exact versus
  the native-math reference. Retaining rounding after each source-framework
  BF16 position addition changes just 16/384 values with 0.047% relative
  L2, which is not evidence for the visible failure. The CPU oracle reads
  only 211,968 bytes of original data payload, no large-weight expansion.

## Actual causal comparison

The real 27-layer vision outputs before neutralization (merged and all
three DeepStack arrays) were byte-identical. Initial audio/video noise
also matched, and every one of 3,150,336 post-projection non-text entries
in the first DiT input matched, including all 344,064 VAE-anchor entries.
The Q4 language conditioner reacts to the feature removal: layer-50
normal-to-neutral cosine **0.5282**, after the DiT refiner **0.6661**.
This rules out an entirely disconnected vision tower on this path.

Yet the decoded videos differ by only **1.52 / 255** mean absolute RGB
at 64×64 across frames (range 1.25–1.72). A historical normal mode with
different trace points differs from this baseline by **1.49 / 255**
(mean; not a same-run repeat or a statistical threshold). Neither mode
has a recognizable scene. Final anchor cosine .03283 vs .03271. With
natural variation at this scale, don't claim a reliable visual effect or
infer a single root cause.

Both are actual 256×256 / 22-frame H.264+AAC, 24 fps, six-step outputs.
Viewed frames 0/5/11/16/21 in both: chroma blocks keep shifting; no pilot
or continuous scene. **Visual FAIL for both.** Each guarded run preserved
read-only 8080 health and swap stats; see runtime.txt for times, peaks
and SHA256. This gives a matched IQ1_S normal control for a different
native-quant experiment, not permission to enable any fallback.
