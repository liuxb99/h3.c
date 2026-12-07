# R65 diagnostic: checkpoint-lineage control

R64 did not fail due to a missing ordered image alone. Compare the original compact GGUF, the on-disk full FL2VA source and the known production Ref2VA convrot base, before any LoRA: nine unrotated tensors are numerically identical to FL2VA (both projection matrices plus seven norm vectors), and all nine differ from Ref2VA by 0.29%–3.32% relative L2. Blocks 0, 25 and 49 have a width-8 F16 AdaLN projection in this compact export (with a separate 1025x8 table); production Ref2VA has width 2688 I8 projections and no such table. Widths use canonical output×input order [96768,8] and [96768,2688]. These are independent signs that the compact file is a different base and pruning contract, not merely a lower-bit storage of the verified Ref2VA pipeline. This does not measure each source of the visual failure, nor does it authorize substituting checkpoints. The sampled tensors are deliberately unrotated; the result makes no claim about native INT8 projection equivalence.

0.59 s wall and 38,191,104 bytes sampled max RSS (Python driver); no full model was expanded, no weights downloaded, and Strata health bytes matched. No R65 MP4: this is a localization experiment, not a video acceptance.

```sh
make h3_gguf_dump
python3 tools/compare_checkpoint_lineage.py --dumper ./h3_gguf_dump \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --fl-index /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
  --ref /Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors
```
