# R109: distinguish I2VA-shaped inputs from two-endpoint FL2VA

The earlier main pilots used an FL2VA-labeled checkpoint and adapter,
but passed only `--first-frame`. The pinned Pika source defines I2VA as
one anchor and FL2VA as first **and** last anchors, so those pilots
were not complete two-endpoint FL2VA tests. See the released
[request keyframes](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/conditioning.py).
The local stable-diffusion.cpp oracle (e239e4b0) also distinguishes
I2VA and FL2VA by presence of both images. It was inspected read only,
not run as part of this experiment.

Run real 256×256×22 H.264/AAC clips, six evaluations, same prompt, seed,
packed IQ1_S DiT, Q4 TE, existing FL2VA LoRA, Metal, 192-row bounded
attention and MLP. The only generation argument added is `--last-frame`
using exactly the already-selected first image. This is a return-to-same
image test, not an example with two distinct poses. It avoids changing
the end reference asset and can distinguish if matching the expected
endpoint count is sufficient to recover visible structure. No engine
or weight changes. The increase in vision tokens and conditioning rows
is inherent to the second endpoint. Neither run forces raw frames
into the produced MP4.

```sh
bash docs/evidence/dot_r109/replay.sh both
bash docs/evidence/dot_r109/replay.sh first
python3 docs/evidence/dot_r109/compare.py .local-r109-smoke-first \
  .local-r109-smoke-both "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
```

Packed layout measured 705 rows with the first-only control (119 text,
64 image) and 841 with both anchors (191 text, 128 image); both have
448 target video and 74 audio rows. Each video actually decodes 22
H.264 frames at 24 fps, with AAC. Visually examined frames 0, 5, 11,
16 and 21 of each clip. Both show persistent chromatic noise with
no recognizable pilot or scene, **visual FAIL**. Supplying both
endpoint images is not sufficient on this checkpoint/engine at this
diagnostic canvas. Do not extrapolate from the below-tier 256² clip
to all resolutions or from the single anchor asset to all inputs.
Health response bytes and swap matched before and after both runs;
no Q4_K DiT comparison, downloads or service action.
