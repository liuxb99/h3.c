# R66: exact failed-pilot AdaLN schedule, native C versus bounded FL2VA oracle

This is a numerical localization check, not a new generated video. The original IQ1_S and Ref2VA evidence remain separate. Take six video and six audio sigmas from the R64 engine's actual log. Convert float32 to 1-sigma as in the active engine mode, plus visual condition=.999 and an explicitly unused audio-condition diagnostic at 1.0. Execute the original C engine's real pruned fold on blocks 0/25/49, sampling 16 channels in each of 18 modality/slot groups. Independently recompute the 8-term basis interpolation and float32 accumulation with BF16 round-nearest-even; compare to the original FL2VA time embedder and 288 selected full-width projection rows per block.

All 12,096 sampled BF16 values matched the independent compact arithmetic exactly. Relative L2 against full-width FL2VA was 0.1813%, 0.1997% and 0.1820% overall for blocks 0, 25 and 49. Active-video rows were 0.1474%, 0.1890% and 0.1342% respectively. A gross error in compact AdaLN folding is therefore not supported by this experiment. These are samples, not full activations, and are not parity to the distinct production Ref2VA model.

Read 68,565,504 bytes from existing FL2VA shards; no full BF16/FP16 model was loaded, no weights downloaded. Wall 3.48 s, max RSS 117,391,360 bytes, peak physical 104,399,472 bytes for the Python driver. Strata 8080 health unchanged.

```sh
make h3_adaln_fold_probe
VECLIB_MAXIMUM_THREADS=2 OPENBLAS_NUM_THREADS=2 python3 scripts/verify_pilot_adaln.py \
  --probe ./h3_adaln_fold_probe \
  --gguf /Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf \
  --fl-index /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model.safetensors.index.json \
  --pilot-log docs/evidence/dot_r66/sigmas.log --raw-out /tmp/h3-r66-native.csv
```
