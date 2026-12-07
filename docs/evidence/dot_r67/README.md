# R67: QKV layout negative control and IQ1_S weight error

Compare 2,064,384 selected projection coefficients in blocks 0/25/49 against the corresponding original FL2VA weights; read only sampled packed rows with the C reference IQ1_S dequantizer. The direct same-file-row comparison was wrong: the compact projections store Q|K|V while the full source stores rows per head. Correcting this comparison raises QKV cosine from .003–.077 to .865–.872; the opposite permutation remains near zero. The existing packed runtime's split is consistent with this. The actual fused Pika LoRA B amplitudes are block-sparse by rank third: all 128 sampled nonzero rows in each of five targets align exactly with plain thirds (three main targets and two refiners); a per-head remap would instead align 34.375%. Do not introduce that remap in the packed path.

Despite the correct layout, the compact projection remains substantially different from dense FL2VA: weight relative L2 about 0.53–0.54 QKV; 0.50–0.51 out; 0.52–0.53 FC1; 0.57–0.62 FC2. The synthetic signs in the JSON are a controlled row-product test, not real hidden activations or a model quality score. This isolates representational loss against the same FL2VA parent; it neither proves the source of every visual artifact nor establishes compatibility with the distinct Ref2VA checkpoint. No MP4 in this diagnostic.

0.92 s wall and 82,067,456 bytes max RSS on the Mac. No new files or weights were downloaded and no full FP16/BF16 model was expanded. Strata 8080 health unchanged.

```sh
make h3_iq1s_row_probe
VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 scripts/verify_iq1s_row_projection.py \
  --probe ./h3_iq1s_row_probe \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --fl-index /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
  --lora '/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors'
```
