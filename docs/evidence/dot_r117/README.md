# R117 — replay the six native solver updates from captured model outputs

The 480 square, 124-frame visual failure does not locate the fault.
This experiment replays actual video and audio latents and raw velocity
at all six model evaluations. The [pinned reference solver](https://github.com/Pika-Labs/Pika-H3-Flex/blob/f961d7ed09a5932b7533559211b7d233e8f1c8e8/src/pika_h3/core/sampling.py)
computes the clean prediction from clean-minus-noise velocity and draws
fresh noise for each nonterminal update. Its pinned evaluation code
specifies FP32 trajectory storage and separate request seeds.

The audit does not call the engine solver. It uses the native RNG library
only to regenerate the exact draws and independently applies rounding,
the schedule, ordering and state transition in Python. Different native
and Torch random bitstreams are not a parity failure. Model weights,
encoder features and DiT layer parity are out of scope. A mathematically
correct sampler can faithfully turn a bad model prediction into noise.

```sh
bash docs/evidence/dot_r117/build.sh
bash docs/evidence/dot_r117/replay.sh
clang -O2 -dynamiclib h3_host.c -framework Accelerate -o .local-r117-bin/rng.dylib
python3 docs/evidence/dot_r117/audit.py .local-r117-smoke-sampler-v4 .local-r117-bin/rng.dylib
```

Real 256×256×22 dual-endpoint pilot test, exact installed IQ1_S/Q4 TE
and Pika LoRA, no Q4_K DiT run. The initial two attempts exited before
denoise: the bounded packed MLP refuses active diagnostic taps. The
third attempt disables that tiling for measurement only rather than
weakening the kernel admission checks. The tap quota and free-space
minimum are bounded; no raw tensor binaries or weights are committed.

The third attempt completed an actual MP4 but the tensor writer retained
only stats for the sampler tags: the filter included block 0 while
sampling runs after block 49. The fourth attempt includes both blocks;
the number of eligible tags is fixed. Preserve all attempt directories.

## Result

All 258,048 video and 14,208 audio update elements passed; the maximum
absolute difference was 2.38419e-7 on each modality. Maximum update
RMS differences were 2.64e-8 video and 2.94e-8 audio. Both initial
noise arrays and the final tapped video latent matched exactly. The
terminal call uses no fresh noise; video clean-prediction RMS fell
0.9256 to 0.6246 over the six actual evaluations. That statistic cannot
establish whether the model correctly predicts a clean scene.

The real 22-frame output completed in 58.95 s, maximum RSS
30,161,469,440 B and physical footprint 10,687,912,160 B. Exact
read-only 8080 health and system-swap snapshots matched. Actual
0/5/11/16/21 frames remain colored noise with no discernible pilot,
so visual **FAIL**. This eliminates an arithmetic or RNG ordering
mismatch inside the sampled native solver to the stated tolerance,
not modelling/input errors, or whether another update rule works
better with this compressed checkpoint.
