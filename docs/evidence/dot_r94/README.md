# R94: Activate the timestep embedding before rounding

Pika H3 Flex pins Diffusers to
[`3a2f35d`](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py#L103-L157).
Both block AdaLN and final AdaLN perform SiLU on the FP32 timestep embedding
and cast the **result** to the modulation projection's BF16 dtype. The native
schedule rounded to BF16 first and consequently changed the inputs of every
modulation layer. This differs from merely storing the table in BF16.
`H3_PIKA_TIME_SILU_FP32=1` swaps these two operations at the small timestep
table only. No projection/model weight, default path, latent buffer layout,
or sampler configuration changes.

`check_time_precision.py` reads 8,289,792 bytes of the existing FP32 time
embedder tensors and compares the two operation orders independently on
128 output lanes times seven clean timesteps. It is a scalar diagnostic
with rounded FP32 projections, not a GPU-vendor GEMM bit-parity claim.
159/896 BF16 lanes change; maximum absolute change 0.00048828125.
The program's exact counts are in `time-order.json`.

Commands, from the research worktree:

```sh
make -j4 h3
python3 docs/evidence/dot_r94/check_time_precision.py \
  /Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/transformer/model.safetensors.index.json
bash docs/evidence/dot_r94/replay.sh
```

The guarded reproduction retains R93's corrected velocity and R91's crop.
The only comparison variable is the timestep activation order.

Result on Mac Studio: H.264 + AAC, 256x256, 22 decoded video frames at
24 fps, all six DiT forwards. Process 89.61 s; maximum RSS 28,089,188,352
bytes and peak physical memory footprint 8,872,678,112 bytes. Checked
Strata 8080 via read-only health; identical response hash before and after.
The sampled minimum free memory was 91%; global used swap decreased by
8 MiB over the run, not a per-process attribution.

**Visual FAIL, not promoted.** Real frames 0/5/11/16/21
(`render-review.jpg`) are still a shifting chromatic mosaic, with no
recognizable pilot, orientation, or consistent motion. Last-step aligned
reference cosine 0.03276 vs shifted 0.02806 and last-frame 0.06266;
R93 aligned was 0.0329. This is numerical correctness, not a quality
breakthrough. Sampled native packed projection and independent compact CPU
after LoRA agree exactly for 2,304 BF16 lanes. The actual local MP4 hash
is b275c506b48011ed85e675017b1494655d99fd6e7bd3f8198f8de03f7c5f12d1;
the MP4 stays in the independent Mac working directory.
