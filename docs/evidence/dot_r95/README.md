# R95: Round the BF16 gated product before adding the residual

The official Pika-pinned implementation has distinct BF16 operations for
`gate * branch` and `residual + product` in both the attention and feed
forward paths ([pinned Diffusers block](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py#L346-L369)).
The original Metal fused path did both in FP32, then rounded once.
`H3_PIKA_GATE_BF16_PRODUCT=1` preserves the intermediate round-to-even in
registers without creating a staging array, additional dispatch, or
unpacking the projection weights. Existing mode is still the default.
Only gated residual arithmetic is changed: no claim is made about the
remaining precision boundaries of RMSNorm/AdaLN, RoPE or SwiGLU. INT8
gate-to-activation quantization still uses its original arithmetic.

The Mac Metal fixture checks the standalone gate and both fused
gate/AdaLN residual variants against an independent CPU BF16 conversion
for 512 values per mode. The two rounding contracts differ in 133/512
lanes and each selected GPU contract is exact for every lane.
Additionally, a bounded read checks all 210 retained RMSNorm vectors
(trunk, refiner and final) against the local full-width FL2VA source.
All 583,168 BF16 values match; only 1,166,336 payload bytes read per
side. This excludes a stored RMSNorm vector mismatch, not a run-time
normalization or overall quantization defect.

```sh
make -j4 h3
mkdir -p .local-r95-fixture
clang -std=c11 -D_DARWIN_C_SOURCE -O2 -I. -c \
  docs/evidence/dot_r95/gate_fixture.c -o .local-r95-fixture/gate_fixture.o
link="$(make -Bn h3 | grep '^clang -o h3 ' | tail -1 | \
  sed 's|-o h3 main\.o|-o .local-r95-fixture/gate_fixture .local-r95-fixture/gate_fixture.o|')"
test -n "$link" && /bin/sh -c "$link"
.local-r95-fixture/gate_fixture
python3 docs/evidence/dot_r95/check_norm_vectors.py "$IQ1_S_GGUF" "$FL2VA_INDEX"
bash docs/evidence/dot_r95/replay.sh
```

The guarded real Mac replay retains R94's FP32 timestep activation and
R93's clean velocity sign, same exact reference and model assets,
same six knots, canvas, seed and motion prompt. Only the BF16 gated
product is changed from R94.

Actual Mac output: 256x256, 22 H.264 video frames at 24 fps with AAC,
all six evaluations. Process 305.03 s wall, including unusually long
decoder loading; this single sample is not a gate speed comparison.
Maximum RSS 28,037,398,528 bytes; peak physical footprint 8,655,235,056
bytes. Strata 8080 health body unchanged. Global swap used decreased 8
MiB; no process-level attribution.

**Visual FAIL; unchanged in character.** Five real decoded frames
0, 5, 11, 16 and 21 still show moving multicolored mosaic, with no pilot,
continuous motion, or recognizable scene. Last aligned anchor cosine
0.03287 vs shifted 0.02818 and last-frame 0.06271, effectively unchanged
from R94 0.03276. Packed projection audit still matches independent
compact CPU on all 2,304 sampled BF16 lanes. The actual local MP4
SHA256 is 1d1b327b203ceed482b37855ddd5b1fc594729041b604f46c53de90069dca6d3.
