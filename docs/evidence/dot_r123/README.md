# R123 — staged BF16 AdaLN on actual native FL2VA model rows

In the [Pika-pinned Diffusers block](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/transformers/transformer_minimax_h3.py#L346-L369),
the BF16 RMSNorm output, 1 + scale, scaled activation and shifted
activation are materialized separately. Native Metal previously kept
these in float and rounded at the end. The optional
`H3_PIKA_ADALN_BF16_STAGES=1` matches the intermediate storage
boundaries in registers before the final BF16 write. It touches the
standalone BF16 and both fused gate/AdaLN reductions, leaves the
FP32 and INT8 arithmetic unchanged, and is disabled by default.
This test uses the raw FP32 output-head path via standalone AdaLN;
the separate tiled BF16 final-head kernel is outside the option.

```sh
bash docs/evidence/dot_r123/build.sh
bash docs/evidence/dot_r123/replay.sh renoise
bash docs/evidence/dot_r123/replay.sh control
python3 docs/evidence/dot_r123/audit.py .local-r123-smoke-locked-renoise
```

The CPU audit uses the actual live input, norm vector, modulation table
and row indices captured in the first block, nine rows each for attention
and feed-forward. It independently re-evaluates RMS and each elementwise
BF16 operation. The MLP trace stores a QKV-sized aliased backing buffer;
only its active 841×5376 prefix is evaluated. 48,384/48,384 attention
and 48,384/48,384 MLP lanes agree byte for byte with the staged oracle;
15,228 and 14,830 lanes respectively differ from the single-round
formula on the same inputs. No full tensor operands are shared in Git.

Use the same source, installed IQ1_S/Q4 TE/Pika six re-noise steps,
same frozen raw text and noise for both runs. Each branch runs separately
under the existing per-sample Mac resource and read-only 8080 checks.

## Real six-step outputs

The same-binary, option-off control reproduces R119's actual MP4 and
strip byte-for-byte. Fixed raw text, image/latent rows, initial noise
and initial packed hidden rows matched both arms. The staged candidate
changed first-head relative RMS by 1.0015% and terminal latent by
0.3547%. Staged and control respectively: 59.18 s and 58.46 s;
max RSS 30,186,717,184 and 30,164,860,928 B; physical footprints
10,704,083,336 and 10,703,804,664 B. Both produce actual 256×256,
22 frames with H.264 + AAC. Read-only 8080 and swap were identical
before and after both. No Q4_K DiT or model changes.

The five actual staged RGB samples (0/5/11/16/21) remain colored
noise and no scene originates. **Numerical arithmetic PASS for tested
operations; visual FAIL.** Staged mode remains experimental/off by
default. Does not validate untapped attention or FFN activations.
