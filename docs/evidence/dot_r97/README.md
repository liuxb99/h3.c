# R97: Localize signal loss after actual packed Q/K/V

The released Pika wrapper uses full joint self-attention over the packed
sequence. Using the [pinned reference rotary/layout contract](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/modular_pipelines/minimax_h3/before_denoise.py#L268-L369)
as the independent layout oracle, this diagnostic keeps the exact R96
assets, sign and numerical flags. The existing selective tap layer
captures Q/K after normalization and RoPE, V, and real MPS attention
outputs at transformer blocks 0/25/49 and sampler steps 0/5.
It uses step- and block-limited captures, a half-GiB normal tap quota,
and no new GPU arithmetic. Before any GPU run verify the Mac 8080
read-only health, free system memory and lack of a competing h3.

```sh
make -j4 h3
bash docs/evidence/dot_r97/replay.sh
python3 docs/evidence/dot_r97/attention_oracle.py .local-r97-attention-trace-taps
```

The Python standard-library oracle instead computes selected queries in
double precision with all actual keys and values. It measures per-modality
probability mass and separately renormalizes attention after excluding only
the 64 image-conditioning keys with Q/K/V held fixed. This last metric
does not rerun the transformer, does not remove Qwen's vision information
from text-presentation rows, and is not an end-to-end causal result.
It distinguishes numerical/layout faults in the tested attention core from
weak or inaccurate representations upstream; it is not proof that a model
checkpoint alone causes an image-quality failure. Raw activation captures
stay on the Mac; file hashes and summary numbers are below or in JSON.

**Observed:** exact agreement in 705 rotary position rows across all
three axes (2,115 float64 coordinates). At blocks 0/25/49 on the
first and last denoise step, 768 independent query/head outputs
(98,304 attention values) agree with compact Metal within 0.207%
relative L2 worst vector; group means about 0.16–0.17%, consistent
with BF16 output rounding. The host does not drop the image keys:
target-video query probability mass on image condition is 2.04–8.88%
by group mean, and post-softmax removal of these keys changes the
same layer's attention output by 1.92–11.91% in the six groups, with
other rows/QKV held fixed. This is compatible with the real anchor
ablation in R90 and provides positive evidence that both layout and
tested attention execute the requested conditioning. The packed
dense-to-compact projection errors from R80 remain separate; this
test uses the actual compact Q/K/V, so it cannot assert upstream
representation parity or identify the sole cause.

Actual Mac run 256x256, 22 H.264 frames at 24 fps plus AAC, six
evals, 91.71 s wall including taps. Peak resident 28,109,651,968 B,
physical footprint 8,737,842,752 B. Strata health and total swap
unchanged. MP4 SHA256
92ed8dd4440b1ea4f4e433f8a538424ea39dab384f20d2dd66cae5af3bcca6fb.
Viewed five real frames (0, 5, 11, 16, 21). **Visual FAIL**:
shifting blocks of color, no recognizable pilot/continuous scene.
Final latent alignment 0.03281, spatially shifted 0.02810. Do not
promote or infer visual quality at 1344x768 from the arithmetic.
