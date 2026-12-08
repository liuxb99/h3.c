# R98: Four projection boundaries in the actual two-block token refiner

Reproduce on the Mac in the isolated branch with the existing packed
FL2VA IQ1_S, existing local Pika adapter, and existing Q4 text encoder:

```sh
bash docs/evidence/dot_r98/replay.sh
bash docs/evidence/dot_r98/audit.sh
```

Replay creates a new output and refuses to overwrite it. It inherits the
8080 read-only health, memory, and overlap checks. The new taps are opt-in
only; no runtime weights, sample settings, or arithmetic were changed.
Refiner subtap filenames now report their true column widths. The probe
accepts an optional refiner-only mode without changing its default output.
Its Makefile recipe also filters generated header dependencies from the
compiler command so rebuilding an existing probe works.

The CPU oracle uses the exact live inputs of seven token rows at each
boundary, decodes selected IQ1_S rows through the C reference, and uses the
deployed LoRA with the same activations. It pairs these with bounded rows
from the original FL2VA base plus the same LoRA; no full dense tensor is
materialized. The QKV comparison remaps per-head original to compact
plain thirds. Native `mlp.fc1` uses gate first on both local raw checkpoint
formats in this comparison: directly sorted raw rows fit, half-swapping is
a negative control. Do not confuse that with the converted Diffusers
SwiGLU API shape or the published adapter's output layout. Relevant
references: [pinned refiner graph](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py),
[pinned Diffusers activation](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/activations.py#L114-L133),
and the [R72 adapter audit](../dot_r72/README.md).

* Both blocks: all 784 sampled live post-adapter projection values match
  independently decoded compact rows plus the adapter exactly in BF16.
  Original base rows with the same adapter and captured inputs differ
  13.66–46.29% relative L2 across the eight projections. This is a
  stage-local measurement, not a full dense-refiner forward or proof of
  the sole cause of the video failure.
* Source layout weight-row cosine: QKV .874–.881 vs .019–.059 for the
  wrong permutation; FC1 .860–.872 vs negative cosine for the swapped
  half. Swapping the native FC1 gate is not supported by these data.
* 223/224 conditioning-projection samples match the original BF16
  rounded exactly, using the already-produced Q4 encoder output. This
  does not verify the tokenizer/vision/text encoder itself. The two
  refiner SDPA checks (10,752 values altogether) are within 0.110%
  relative L2. Both residual sums are exact on all checked values.
* CPU audit: 3.76 s, 287,817,728 B peak RSS, 2,801,664 original weight
  payload bytes and 22,073,344 local adapter payload bytes read. No large
  weights fetched; 186 MiB of raw taps stay local.

Real six-evaluation 256x256/22-frame H.264 + AAC run: 89.71 s wall,
28,134,604,800 B peak RSS, 8,682,087,880 B physical footprint. Strata
health and swap unchanged. Reviewed video frames 0/5/11/16/21: persistent
chroma blocks and no identifiable pilot or continuous shot, **visual
FAIL**. Decoded frames are not byte-identical to R97 with its different
tap/submit boundaries; don't infer from the two noise outputs that the
taps caused a quality change. No candidate promoted, and 1344x768x124
not run. Track the upstream Q4 vision/text encoding or a bounded
source-checkpoint comparison rather than swapping refiner row layouts.
