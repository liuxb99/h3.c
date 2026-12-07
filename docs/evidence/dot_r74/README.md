# R74–R75: verify the actual packed input and isolate a native Block 0 projection discrepancy

R74 sampled the actual 256×256×22 FL2VA Pika stochastic run after the R73 VAE control. The 6,144 augmented first-anchor floats from independent native VAE encode/patchify match the live DiT input byte-for-byte. The text copy is also exact. A separate standard-library CPU dot-product audit over 1,116 BF16 values each matched GPU pack/projection exactly for image condition, audio target and video target. Observed layout 119 text + 64 image condition + 74 audio + 448 target video. This proves this engine's input assembly, not absolute equivalence to all released conditioner numerics.

R75 audited Block 0 FC2 using 13 captured post-SwiGLU rows in text/anchor/audio/target, 16 output channels per row, and the same activation in each comparison. The native Metal result is bit exact against an independent CPU reference using IQ1_S-dequantized row dot product plus the existing Pika adapter, rounded once to BF16. Against sampled original parent FL2VA weights plus that same LoRA on the same input, relative L2 is 0.497 text / 0.530 anchor / 0.350 audio / 0.526 target. For this stage the discrepancy comes from the packed base rows, not FC2 native accumulation or simply over-applying its adapter. It does not establish that one block or quantization alone explains the whole visual failure. Read only 458,752 bytes of dense source FC2 rows plus 3,674,112 adapter payload bytes; no weight change, full expansion or download.

Both actual videos are six-step H.264/AAC 256×256, 22 frames. I opened start, quarter, middle, three-quarter, end; both remain pattern noise without the pilot. Visual FAIL. Frame hashes differ between debug variants and baseline, so the instrumentation is not assumed transparent or bit-reproducible. Results are valid within each captured execution only. See runtime files and SHA. Strata 8080 health stayed identical; no Strata control actions. Large taps and two MP4s remain local, not in Git.

```sh
mkdir -p .local-r74-taps/anchor-verify .local-r75-fc2
H3_DOT_ANCHOR_DUMP="$PWD/.local-r74-taps/anchor-verify/anchor.f32" bash docs/evidence/dot_r73/replay.sh "$PWD/.local-r74-taps/anchor-verify/roundtrip"
bash docs/evidence/dot_r74/replay-packing.sh
python3 docs/evidence/dot_r74/audit_native_packing.py .local-r74-taps/replay/taps .local-r74-taps/anchor-verify/anchor.f32 .local-r74-taps/replay/packed-reference.framemd5 .local-r72-pika-renoise/packed-reference.framemd5
bash docs/evidence/dot_r74/replay-fc2.sh
make h3_iq1s_row_probe
python3 docs/evidence/dot_r74/compare_fc2.py .local-r75-fc2/replay/taps ./h3_iq1s_row_probe /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json '/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors'
```

Next isolate reference conditioning arithmetic (mean versus posterior sample and the FL2VA adapter's stated bf16 policy) without modifying the installed model. Avoid further blind sampler/activation-scale tuning.
