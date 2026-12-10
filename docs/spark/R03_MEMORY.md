# R03-D: Unified-memory peak accounting for MiniMax-H3 on Apple Silicon

**Owner:** memory (worktree `wt/d`, branch `spark/r03/d`)
**Target:** 1344x768 canvas, 124 frames, full audio MP4, 128 GiB and 256 GiB Macs
**Base commit:** `8974cc055ea9c02fcd14cc27dfda3e1027c05153`

| Label | Meaning in this document |
| --- | --- |
| **MEASURED** | Published by h3.c's README from a real Mac run |
| **CALIBRATED** | This model reproduces a MEASURED number within 1% |
| **ESTIMATE** | Source-derived arithmetic, not verified on a Mac |
| **BLOCKED** | Needs a Mac; this session's `mac-studio` SSH authentication failed |

No CUDA/VRAM number is used anywhere in this document or in the calculator.
Apple Silicon is a unified-memory system: the GPU and CPU share one physical
pool, so the honest question is "what is the process footprint plus OS
reserve", not "how much VRAM does a kernel need" (R03_BRIEF.md honesty rule 3).

---

## 0. Result in one paragraph

At 1344x768x124 the packed DiT sequence is **37,810 rows** (37,296 video +
414 audio + 100 text). The BF16 DiT weight set is **35.89 GiB** and the
sequence-dependent activation arena is **5.70 GiB**, so the baseline DiT phase
is **47.22 GiB (ESTIMATE)**, leaving about **73 GiB** of headroom on a 128 GiB
Mac and about **199 GiB** on a 256 GiB Mac after an 8/10 GiB OS reserve. The
current engine is therefore not weight-bound at this canvas on either machine.
The one thing that could break that statement is the MPSGraph SDPA workspace at
37,810 rows: a naive materialised score matrix would be **149 GiB per buffer**,
which fits on neither machine. Whether MPSGraph tiles it is the single most
important `--profile` question on a Mac. Every table row says `mac_profile_required=yes`
for that reason; none of the numbers here is a Mac PASS.

---

## 1. Geometry at the benchmark canvas

Derived by exactly porting `h3_host.c` (`align_frame_count` 19-25,
`video_latent_t` 27-30, `temporal` 32-39, `latent_canvas` 41-44, `h3_frame_grid`
231-268, `h3_audio_grid` 277-292, `h3_video_grid` 294-310) into
`tools/r03_memory_calculator.py`.

| Quantity | Value | Source |
| --- | --- | --- |
| Canvas | 1344 x 768 (exactly `H3_MAX_PIXELS`) | `h3_host.h:9` |
| Frames requested / aligned | 124 / 124 (124 = 17*7 + 5) | `h3_host.c:19-25` |
| Latent canvas | 84 x 48 (VAE spatial ratio 16) | `h3_host.h:11`, `h3_host.c:41-44` |
| Latent frames `video_t` | 37 = 7*5 + 2 | `h3_host.c:27-30` |
| Patch grid per latent frame | 42 x 24 = 1008 rows (patch 1x2x2) | `h3_host.c:231-268` |
| Video rows | 37,296 | `h3_host.c:294-310` |
| Audio latent frames / rows | 207 / 414 (stereo) | `h3_host.c:32-39,277-292` |
| Text rows (default assumption) | 100 | prompt-dependent |
| **Packed sequence** | **37,810** | `h3_dit.c:374` |
| Spark chunks | 7 = (37 - 2) / 5 | `geometry.py` (Spark backend) |

The Spark H3 geometry file independently agrees on the VAE ratio 16, patch
(1,2,2), 40 audio latents/s, and 37 latent frames for 124 pixels
(`sparkstreamer/backends/minimax_h3/geometry.py`).

At 512x512x22 the same code gives latent 7x32x32, 1,792 video rows, and a
1,966-row sequence; that is the configuration used for calibration in §4.

---

## 2. Allocation sites extracted from h3.c

Every row is a real allocation site, not a guess. "Resident" means live at the
same time as the DiT forward.

### 2.1 DiT weights

| Component | Shape / size | Source |
| --- | --- | --- |
| Per block QKV | `21504 x 5376` BF16 | `h3_dit.c:517` |
| Per block attention out | `5376 x 7168` BF16 | `h3_dit.c:520` |
| Per block FC1 | `28672 x 5376` BF16 | `h3_dit.c:521` |
| Per block FC2 | `14336 x 5376` BF16 | `h3_dit.c:522` |
| 50 blocks | 385,351,680 params/block | `h3_dit_schedule.h:11` |
| Patch/final projections | 1.39 M params | `h3_dit.c:1295-1307` |
| Token refiner | 2 blocks + projection, transient | `h3_dit.c:820-885` |
| AdaLN projection weights | `96768 x 2688` per block, transient | `h3_dit_schedule.c:262-309` |
| **Core BF16 total** | **35.892 GiB** | derived; CALIBRATED §4 |

The AdaLN projection is loaded per block, projected into a small schedule
cache, and freed; it is not resident afterwards (`h3_dit_schedule.c:275-300`).

### 2.2 DiT activation arena (`h3_dit.c:1356-1556`)

Default configuration: fused MLP, M5 TensorOps/int8 path, activation aliasing.
At sequence 37,810:

| Buffer | Elements | Bytes | Source |
| --- | --- | --- | --- |
| `hidden` | seq * 5376 | 406.5 MB | `h3_dit.c:1372` |
| `mod_attention` | seq * 5376 | 406.5 MB | `h3_dit.c:1373` |
| `qkv` | seq * 21504 | 1,626.2 MB | `h3_dit.c:1374` |
| `query`, `key`, `value` | seq * 7168 each | 541.9 MB each | `h3_dit.c:1375-1377` |
| `attention_output` | seq * 5376 | 406.5 MB | `h3_dit.c:1378` |
| `attention_heads` | aliases `qkv` | 0 | `h3_dit.c:1418` |
| `mod_mlp` | aliases `qkv` | 0 | `h3_dit.c:1419` |
| `activated` (int8/NAX MLP) | seq * 14336 | 1,084.2 MB | `h3_dit.c:1482` |
| int8 activation | padded_seq * 14336 | 542.2 MB | `h3_dit.c:1492` |
| int8 scales | padded_seq * 14 * 4 | 2.1 MB | `h3_dit.c:1494` |
| `video_input`, `audio_input` (F32) | 37,296*96 + 414*32 | 14.4 MB | `h3_dit.c:1370-1371` |
| final inverse vectors, outputs | small | 7.3 MB | `h3_dit.c:1379-1382` |
| **Arena total** | | **5.702 GiB** | CALIBRATED by §4 |

Optional buffers that this canvas does not pay by default: separate
`fc1` when MLP is unfused (`h3_dit.c:1479-1480`), `core_input`/`core_residual`
when `core_reuse > 1` (`h3_dit.c:1535-1538`, 2 x 406.5 MB), token-reduction
residual state (`h3_dit.c:1514-1530`), and the F32 final path
(`h3_dit.c:1461-1471`).

### 2.3 KV / attention working set

H3 is a diffusion transformer with full (non-causal) attention over the packed
sequence. **There is no autoregressive cross-step KV cache**: every denoising
step recomputes Q/K/V for all rows (`h3_dit.c:1876-1960`). The per-forward
working set at 1344x768x124 is:

| Buffer | Bytes |
| --- | --- |
| `qkv` | 1.514 GiB |
| `query` + `key` + `value` | 1.515 GiB |
| **Total** | **3.029 GiB** |

SDPA itself is `h3_gpu_sdpa_bf16` (`h3_dit.c:1924-1934`), which calls the native
MPSGraph `scaledDotProductAttentionWithQueryTensor:...` (`h3_gpu.m:1449-1517`).
The graph is cached by shape (`h3_gpu.m:1454-1460`). On the BF16 path the
inputs are row-major and MPSGraph transposes them inside the graph
(`h3_gpu.m:1476-1481`); the int8 QKV path can write head-major directly and
skip the transpose (`h3_gpu.m:3881,4022`). Those transposes are one reason the
attention workspace is uncertain.

### 2.4 Other components

| Component | Behaviour | Source |
| --- | --- | --- |
| AdaLN schedule cache | `time_rows * 96768 * 2` per block; 0.354 GiB at 20 steps | `h3_dit_schedule.c:262-309` |
| Modulation row maps | `steps * seq * 4` bytes + final maps; ~0.01 GiB | `h3_dit.c:1003-1065` |
| Euler velocity cache | `video_rows*96 + audio_rows*32` BF16; 7.2 MB | `h3_dit.c:2601-2608` |
| Video VAE weights | 36 F32 blocks + embedding/projection; **9.025 GiB** | `h3_video_vae.c:169-240,518-527` |
| Video VAE activations | per tile, sequence = patches + 5 | `h3_video_vae.c:397-420` |
| VAE tile plan | 320 px -> 5 x 3 = 15 tiles at 1344x768 | `h3_video_vae.c:658-690` |
| VAE output staging | 15 tiles x 22 frames x 320x320x3 F32 | `h3_video_vae.c:761-810` |
| F32 RGB frames | `124*768*1344*3*4` = 1.43 GiB | `h3.c:1633-1635` |
| uint8 RGB copy | 0.71 GiB | `h3.c:1635` |
| Audio VAE weights | F32 decoder, ~0.55 GiB ESTIMATE | `h3_audio_vae.c:13-24,425-463` |
| Audio VAE activations | ~0.06 GiB at 207 latent frames | `h3_audio_vae.c:539-543` |
| Text encoder ring | 2-3 layers resident, 0.91 GiB/layer | `h3_text_encoder.c:124-146,166-210` |
| Text encoder activations | `token_count` rows only | `h3_text_encoder.c:577-587` |
| Metal buffers | `MTLResourceStorageModeShared`, page-rounded | `h3_gpu.m:559` |
| Zero-copy weights | `mmap` + `newBufferWithBytesNoCopy` | `h3_gpu.m:638-659` |
| Buffer release | `setPurgeableState:Empty` then nil | `h3_gpu.m:802` |
| Command buffers | one ordered queue; `inflightCommands` waited in `h3_gpu_submit` | `h3_gpu.m:880-955` |
| MPSGraph caches | one graph per shape for SDPA/linear/MLP/conv | `h3_gpu.m:1449-1517,1730-1745,2357-2362,2552-2557` |
| Device limits | `physicalMemory`, `recommendedMaxWorkingSetSize`, `maxBufferLength`, `hasUnifiedMemory` | `h3_metal.m:31-34` |

The text encoder is streamed: the whole Qwen3-VL weight set is ~48.8 GB on disk
(derived from `h3_text_encoder.c:13-23`), but only a 2-3 layer ring is resident
(`h3_text_encoder.c:135-146`). That is 1.83 GiB on M3/older and 2.74 GiB on M5.

---

## 3. The calculator

`tools/r03_memory_calculator.py` (stdlib only) implements the model above with
named components:

```
weights + KV + activations + schedule + video VAE + audio VAE + text encoder
+ attention workspace + Metal overhead + fragmentation
= process peak
headroom = RAM - peak - OS reserve
```

Key parameters and their defaults:

| Flag | Default | Meaning |
| --- | --- | --- |
| `--width/--height/--frames` | 1344/768/124 | canvas |
| `--text-tokens` | 100 | prompt presentation rows |
| `--layers` | 50 | retained DiT blocks |
| `--steps` | 20 | sigma schedule length |
| `--ram` | 128 | physical memory in GiB |
| `--attention-workspace-factor` | 1.0 | extra copies of dense K+V for SDPA staging |

Weight formats are parameterised as bytes/element: BF16 2.0, MXFP8 1.0 + E8M0
scale per 32, INT8 1.0 + F32 per-output-channel scales, INT4 0.5 + BF16 scale
per 32. Only BF16 and INT8 exist in h3.c today (`h3_dit.c:692-762`); INT4 and
MXFP8 are proposals and are labelled ESTIMATE.

Fragmentation is 0.5% of tensor bytes (Metal page rounding, `h3_gpu.m:559`);
Metal/process overhead is 1.0 GiB, calibrated in §4. The OS reserve is a
planning margin (8 GiB at 128 GiB, 10 GiB at 256 GiB), not part of the process
peak. The `recommendedMaxWorkingSetSize` comparison uses Apple's typical ~75%
guidance; the exact value is printed by `./h3 --info` on a Mac
(`h3_metal.m:31-34`).

File-backed does not mean free. Zero-copy DiT weights are `mmap`ed and wrapped
in `newBufferWithBytesNoCopy` (`h3_gpu.m:638-659`), so their pages are
reclaimable, but they still occupy physical memory while resident and must be
re-read from SSD if the OS evicts them. The model counts them at full size;
headroom is what protects the page cache from thrashing.

---

## 4. Calibration against h3.c's published numbers

`python3 tools/r03_memory_calculator.py --calibrate`:

| Check | Model | h3.c | Error |
| --- | --- | --- | --- |
| DiT BF16 tensor peak, 512-class | 36.544 GiB | 36.4 GiB (README.md:716) | +0.39% |
| DiT int8 **MLP-only** tensor peak | 25.783 GiB | 25.9 GiB (README.md:716) | -0.45% |
| End-to-end 512-class process peak | 40.31 GB | 40.1 GB (README.md:688) | +0.53% |
| Video VAE weight set | 9.025 GiB | "about 9 GiB" (h3_video_vae.c:532) | +0.28% |

### 4.1 The BF16 number

Exact checkpoint shapes give 35.892 GiB of weights. Adding the AdaLN schedule
cache (0.354 GiB) and the 512-class activation arena (0.297 GiB) gives
36.544 GiB, which is the measured 36.4 GiB within 0.4%. The model therefore
does not treat "36.4 GiB" as a weight-only figure; it is a peak live-tensor
figure, and the calculator reproduces it as such.

### 4.2 The 25.9 vs 36.4 GiB discrepancy

The README says the int8 path reduced peak tensor storage to 25.9 GiB by
releasing each block's BF16 FC1/FC2 buffers after quantization
(README.md:714-718). Quantizing **everything** (MLP, QKV and attention out)
predicts 18.609 GiB, which is 7.291 GiB *below* the measurement. Keeping QKV
and attention-out in BF16 while the MLP is int8 predicts **25.783 GiB**, which
matches 25.9 GiB to 0.45%.

The honest conclusion: the published 25.9 GiB is an *MLP-only* int8 peak, not
an all-int8 peak. The README's later paragraphs describe QKV and attention-out
quantization as separate steps, and the 19.32 s result comes after them. We
should not quote 25.9 GiB as the all-int8 footprint. A Mac `--profile` run with
`H3_INT8_KEEP_BF16_QKV` / `H3_INT8_KEEP_BF16_ATTENTION_OUT` toggled would close
this completely (BLOCKED here: no Mac).

### 4.3 What is *not* calibration

- 40.1 GB at 512x512x22 is a different configuration (references, steps,
  layers, `--show` unknown). It agrees within 0.5% only because the DiT weights
  dominate; it is an order-of-magnitude check, not a per-row validation.
- The 2.0 GiB SSD-streaming figure (README.md:144) is reproduced by the model
  as 1.49 GiB of two BF16 slots plus 0.35 GiB schedule plus 0.30 GiB arena =
  2.14 GiB. Good agreement.
- Nothing at 1344x768x124 has ever been measured. Those rows are ESTIMATE.

---

## 5. Tables at 1344x768x124

Generated by `python3 tools/r03_memory_calculator.py --ram 128` (and `--ram 256`).
Full machine-readable tables: `docs/spark/R03_MEMORY_TABLES_128GB.csv` and
`docs/spark/R03_MEMORY_TABLES_256GB.csv`.

`CALIBRATED_512` in the status column means the weight and activation model was
validated against a measured 512-class number; the 1344x768x124 peak itself is
still an ESTIMATE because the attention workspace there has never been
measured.

Columns: weights, KV working set, activations, AdaLN schedule, VAE, text
encoder, attention workspace, peak, headroom after OS reserve, headroom against
the ~75% recommended working set, status.

### 5.1 128 GiB

| scenario | weights | KV | act | sched | VAE | TE | attn ws | peak GiB | headroom GiB | vs rec. | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_bf16 | 35.89 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **47.22** | 72.78 | 48.78 | CALIBRATED_512 |
| ssd_streaming | 1.49 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **12.64** | 107.36 | 83.36 | CALIBRATED_512 |
| quant_int8 | 17.96 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **29.19** | 90.81 | 66.81 | ESTIMATE |
| quant_int8_mlp_only | 25.13 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **36.40** | 83.60 | 59.60 | CALIBRATED_512 |
| quant_int4 | 10.09 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **21.29** | 98.71 | 74.71 | ESTIMATE |
| quant_mxfp8 | 18.51 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 1.01 | **29.74** | 90.26 | 66.26 | ESTIMATE |
| chunking | 35.89 | 1.28 | 2.29 | 0.35 | 0.00 | 0.00 | 1.01 | **42.03** | 77.97 | 53.97 | ESTIMATE |
| chunking_kv_window | 35.89 | 1.09 | 2.29 | 0.35 | 0.00 | 0.00 | 0.82 | **41.65** | 78.35 | 54.35 | ESTIMATE |
| chunking_kv_window_sparse | 35.89 | 1.09 | 2.29 | 0.35 | 0.00 | 0.00 | 0.21 | **41.03** | 78.97 | 54.97 | ESTIMATE |
| chunking_kv_evict_sparse | 35.89 | 0.47 | 1.67 | 0.35 | 0.00 | 0.00 | 0.05 | **39.64** | 80.36 | 56.36 | ESTIMATE |
| chunking_kv_window_sparse_int8 | 17.96 | 1.09 | 2.29 | 0.35 | 0.00 | 0.00 | 0.21 | **23.01** | 96.99 | 72.99 | ESTIMATE |
| best_combined_int4 | 10.09 | 0.47 | 1.67 | 0.35 | 0.00 | 0.00 | 0.05 | **13.71** | 106.29 | 82.29 | ESTIMATE |
| risk_workspace_x4 | 35.89 | 3.03 | 5.70 | 0.35 | 0.00 | 0.00 | 4.04 | **50.25** | 69.75 | 45.75 | ESTIMATE |
| baseline_bf16_plus_show | 35.89 | 3.03 | 5.70 | 0.35 | 10.00 | 0.00 | 1.01 | **57.22** | 62.78 | 38.78 | CALIBRATED_512 |
| phase:text_encoder | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 2.74 | 0.00 | **3.79** | 116.21 | 92.21 | ESTIMATE |
| phase:audio_vae | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | **1.31** | 118.69 | 94.69 | ESTIMATE |
| phase:video_vae | 0.00 | 0.00 | 0.00 | 0.00 | 11.71 | 0.00 | 0.00 | **12.77** | 107.23 | 83.23 | ESTIMATE |
| phase:encode_mux | 0.00 | 0.00 | 0.00 | 0.00 | 2.19 | 0.00 | 0.00 | **3.24** | 116.76 | 92.76 | ESTIMATE |

Peak phase: `dit:bf16` at 47.22 GiB, headroom 72.78 GiB.

### 5.2 256 GiB

Every component is identical (the model does not change with RAM); only
headroom changes. Baseline headroom becomes **198.78 GiB**, `--show` becomes
188.78 GiB, and the worst workspace-risk row becomes 195.75 GiB.

| scenario | peak GiB | headroom GiB | vs rec. |
| --- | --- | --- | --- |
| baseline_bf16 | 47.22 | 198.78 | 144.78 |
| ssd_streaming | 12.64 | 233.36 | 179.36 |
| chunking_kv_window_sparse | 41.03 | 204.97 | 150.97 |
| best_combined_int4 | 13.71 | 232.29 | 178.29 |
| risk_workspace_x4 | 50.25 | 195.75 | 141.75 |
| baseline_bf16_plus_show | 57.22 | 188.78 | 134.78 |
| phase:video_vae | 12.77 | 233.23 | 179.23 |

---

## 6. What each optimisation actually buys

Deltas against the 47.22 GiB baseline DiT phase (negative = saving):

| Optimisation | Peak | Delta | Honest comment |
| --- | --- | --- | --- |
| SSD weight streaming (existing) | 12.64 | **-34.58** | Biggest lever by far. It is a speed/memory tradeoff, not free: README reports 84% slower at 512 square. |
| INT8 all weights | 29.19 | -18.03 | Only valid if QKV/out are quantized too; the published 25.9 is MLP-only. |
| INT4 (proposed) | 21.29 | -25.93 | No INT4 kernel exists; ESTIMATE only. |
| MXFP8 (proposed) | 29.74 | -17.48 | No MXFP8 kernel exists; ESTIMATE only. |
| Chunking (7 x 5 latent frames) | 42.03 | -5.19 | Semantics change: chunks become causal with history, unlike today's bidirectional DiT. Memory saving comes from query-sized projection/MLP buffers; residual state stays full-sequence. |
| + 5-chunk KV window | 41.65 | -5.57 | At 124 frames the window covers 25 of 37 latent frames, so eviction saves little. It matters for long clips. |
| + RoLA sparse attention | 41.03 | -6.19 | Memory benefit is workspace-only; dense K/V remain. Compute benefit is the real point and is not modelled here. |
| + 25% KV residency | 39.64 | -7.58 | Eviction of K/V to CPU/SSD is a bandwidth tradeoff; not measured. |
| INT8 + chunk + window + sparse | 23.01 | -24.21 | |
| INT4 best combined | 13.71 | -33.51 | |

Interaction warning (R03_BRIEF.md honesty rule 2): these deltas are *not*
multiplicative. Chunking and eviction overlap (both shrink KV), and sparse
attention's workspace saving overlaps with eviction. The table applies each
factor independently in the model; the combined rows are one consistent
combination, not a product of speedups.

---

## 7. 128 GiB vs 256 GiB: what the extra memory is for

For this exact benchmark the honest answer is: **the extra 128 GiB is not
needed by the baseline** (47.22 GiB peak, 57.22 GiB with `--show`). It matters
for these cases, in order of likelihood:

1. **Attention workspace at long sequences.** If MPSGraph's SDPA does not tile
   well, workspace can grow superlinearly. The `risk_workspace_x4` row is
   50.25 GiB; a truly dense score matrix is 149 GiB and fits nowhere.
2. **Much longer clips.** Rows grow linearly with latent frames. At 124 frames
   the sequence is 37.8k; at 500 frames it is ~152k and the arena alone is
   ~23 GiB.
3. **Multiple / video references.** Reference video rows are added to the
   sequence, and the vision encoder phase adds its own activations
   (`h3.c:1230-1440`).
4. **Interactive caching.** `h3_cache_set_enabled` can keep the DiT (35.9 GiB),
   the preview VAE (9 GiB) and conditioning resident across prompts
   (`h3.h:180-184`, `h3_internal.h:34-36`). That is ~46 GiB before activations.
5. **`--show`.** A preview VAE stays resident during denoising, +10 GiB
   (README.md:95,153).

On a 128 GiB Mac, the baseline plus `--show` still leaves 62.8 GiB after the OS
reserve; the machine is not the constraint for this configuration unless the
SDPA workspace is pathological.

---

## 8. Uncertainties and what a Mac `--profile` must answer

Ranked by how much they could move the answer:

1. **MPSGraph SDPA workspace at 37,810 rows** (highest). The calculator's
   factor is 1.0 copy of dense K+V = 1.01 GiB. Transposes are visible in
   `h3_gpu.m:1476-1481` for the BF16 path. A factor of 4 is 4.04 GiB; a
   materialised score matrix is 149 GiB. **BLOCKED**: needs a Mac.
2. **MPSGraph per-graph internal allocations and command-buffer retention**
   (`h3_gpu.m:1449-1517`, 880-955). Modelled as part of the calibrated 1 GiB
   overhead; could be larger at this sequence.
3. **Audio VAE weight inventory** (~0.55 GiB ESTIMATE). `./h3 --info` prints
   the exact component tensor bytes (`main.c:127-145`).
4. **VAE tile staging and stitching** at 1344x768 (15 tiles of 320 px).
   ESTIMATE; the 9 GiB weight set is CALIBRATED.
5. **Text encoder ring depth** (2 vs 3 layers, `h3_text_encoder.c:135-146`).
   Already bounded: 1.83-2.74 GiB.
6. **OS reserve.** A planning choice, not measured.

### Exact Mac commands

On a Mac with the model directory (run from the worktree root):

```sh
# 1. Device limits + exact component inventory
./h3 --info -d ./MiniMax-H3

# 2. Baseline memory profile at the benchmark canvas
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3 --profile \
  -d ./MiniMax-H3 \
  -p "A red fox walks through fresh snow in a pine forest." \
  --width 1344 --height 768 --frames 124 --steps 20 \
  -o outputs/r03-memory-baseline.mp4

# 3. Same with the int8 fast path and with the A/B retention flags
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3 --profile ... --use-int8-row-fc2
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 H3_INT8_KEEP_BF16_QKV=1 ./h3 --profile ...
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 H3_INT8_KEEP_BF16_ATTENTION_OUT=1 ./h3 --profile ...

# 4. SSD streaming (the low-memory mode)
H3_DEBUG_GPU_MEMORY=1 H3_PROFILE=1 ./h3 --profile ... --ssd-streaming

# 5. Whole-process peak (independent of h3's own counters)
/usr/bin/time -l ./h3 ... 2>&1 | grep -E "maximum resident|peak memory"
```

`--profile` prints, per Metal-backed phase, wall time, encode time, wait time,
GPU time, peak live tensor storage, cumulative allocation and dispatch counts
(`h3_gpu.m:184-200`, README.md:345). `H3_DEBUG_GPU_MEMORY=1` adds
`device.currentAllocatedSize` at GPU context startup and teardown
(`h3_gpu.m:347-352`, 512-522).

**None of this has been run.** `mac-studio` authentication failed in this
session (`All configured authentication methods failed`), so all Mac rows are
BLOCKED and must be handed to Mac Hermes / DirectWork.

---

## 9. Reproducing this document

```sh
python3 tools/r03_memory_calculator.py --calibrate
python3 tools/r03_memory_calculator.py --ram 128
python3 tools/r03_memory_calculator.py --ram 256
python3 tools/r03_memory_calculator.py --sensitivity
python3 tools/r03_memory_calculator.py --ram 128 --csv docs/spark/R03_MEMORY_TABLES_128GB.csv
python3 tools/r03_memory_calculator.py --ram 256 --csv docs/spark/R03_MEMORY_TABLES_256GB.csv
python3 -m unittest tests.test_r03_memory -v
```

Verified in this environment: geometry port, weight arithmetic, activation
arena arithmetic, VAE tile plan, KV window arithmetic, calibration against the
four published numbers, CSV round trip, and headroom positivity on both RAM
sizes (26 tests). Not verified: every Mac number in §5 and §8.
