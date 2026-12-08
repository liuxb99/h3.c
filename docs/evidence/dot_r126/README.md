# R126 — model row oracle for separate Q/K norm and rotary BF16 operations

The [Pika-pinned Diffusers attention](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py#L55-L77)
rounds the RMS-normalized Q/K to BF16 and rounds each of the two rotary
products before adding them. The existing packed Metal path fused
these operations at float precision. Optional
`H3_PIKA_ROPE_BF16_STAGES=1` adds those register rounding boundaries
to the scalar and cached/uncached cooperative BF16 paths. The untouched
dimensions already round at output. The change does not affect native
FP32, Qwen vision, or the specialized INT8/NAX kernels. It does not
test how rotary angle values themselves are computed.

```sh
bash docs/evidence/dot_r126/build.sh
bash docs/evidence/dot_r126/replay.sh renoise
bash docs/evidence/dot_r126/replay.sh control
python3 docs/evidence/dot_r126/audit.py .local-r126-smoke-locked-renoise
```

For the received 841-row live blocked input, the independent CPU oracle
used real packed QKV, norm vectors and BF16 angles on eight sequence
positions and four heads. Q and K were both 4,096/4,096 exactly matched
to the staged rule, while 615 Q and 606 K values differ from the former
single-round result on the same inputs. Preserves the plain thirds,
coordinate system and rotary dimension. Same fixed input, native
IQ1_S, Q4 TE, Pika LoRA and re-noise, no user service interference.

Both real H.264/AAC 256×256, 22-frame clips ran six evaluations.
The option-off clip reproduces R124's MP4 byte-for-byte. The staged
variant changes the first head by 0.8695% and terminal latent by
0.3288% relative RMS. Staged/control clock: 59.38/58.38 s,
RSS 30,187,945,984/30,165,221,376 B and physical footprint
10,707,442,104/10,777,811,096 B. Exact read-only 8080 health and swap
captured unchanged. Actual staged frames 0/5/11/16/21 remain
multicolored noise with no recognizable pilot. Numerical BF16
gate PASS; **visual FAIL**, no candidate promotion or full-size rerun.
