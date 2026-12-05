# h3.c R23 — sol_vae 低記憶體解碼（引擎源碼落地，2026-12-05）

分支 `r23_solvae_lowmem`（自 evidence tip 652d41c）。本檔對應 roadmap item 11。
用戶 21:35 指令：串流解碼必須落在 src/ C 碼的實際 decode 路徑（env 切換、預設不變）；合成小張量僅作輔助驗證。本檔記錄的實作即 `h3_video_vae.c` 正式 decode 路徑本身。

## 1. 現行 VAE decode 峰值審計（file:line，改動前後同名結構）

引擎常量 `h3_video_vae.c:14-30`：`CHUNK_LATENT_TIME=7`、`FIRST_CHUNK_FRAMES=22`、
`HIDDEN=2048`、`SPATIAL_RATIO=16`、`TILE_OVERLAP_MIN=64`。

既有（本分支之前即有的）結構：
- `tile_axis_build` `h3_video_vae.c:687`（tile 數規則 `:653-659`，`configured_tile_pixels` 啟發式 `:661`）。
- 逐 chunk 視窗解碼 `decoder_decode_chunk` `:826`：每 chunk 建**整幅** tile 陣列（`:1428` `calloc(tile_count)`）+ 每 chunk 全幅輸出，時間快取僅保留 **5 幀像素重疊**（`:1421` `malloc(5 * frame_elements …)`）——時間維已是串流的。
- 峰值來源：`h3_video_vae_decoder_decode` `:1324` 把**整段影片** `final_rgb` 一次性常駐（`:1340` `malloc(output_frames * frame_elements * 3)`＝產解析度下 124 幀 × 2.95 MB ≈ 1.27 GB）＋ `h3_video_vae_decoder_decode_stream`（頂層函數，全片 host 累加）；空間維每 chunk 同時持有全部 3×5=15 tile ≈ 1.81 GB（latent 窗 22 幀 × tile 全幅）。
- 產線實測 121 GB 常駐峰（transformer+VAE 全鏈，1344×768×124）見 `docs/research/low_memory_tiers_plan_20261205.md`；本檔只處理解碼端可動的部分。

## 2. 已落地的低記憶體解碼（src/ C 碼，env 切換、預設不變）

- `h3_vae_lowmem_enabled()` `:893`：讀 `H3_VAE_LOW_MEM`；預設 0（原路徑逐指令不變）。
- 公共算術 API（供對拍 UT）：`h3_vae_tile_axis_build/free` `:898`、
  `h3_vae_stitch_tiles` `:756`（整幅參考拼貼）、`h3_vae_stitch_tiles_streamed`
  `:966`（**行帶 strip 快取**：只常駐 `max_overlap` 行 × 寬 × 3ch，帶末就地寫入最終 frame、
  行帶右緣 overlap 帶入下一帶 `:1057-1075`，逐帶释放 live tile `release_live_tile`
  於 `:1078` 串流解碼器 `decoder_decode_chunk_streamed` 內）。strip 常駐塊
  於 `:984` 分配。
- 視窗級串流解碼 `decoder_decode_chunk_streamed` `:1078`（LOW_MEM 時取代 `:826`；同 chunk、同視窗、同 5 幀時間快取，只是逐行帶餵入同一參考拼貼）。
- 峰值公式 `h3_vae_lowmem_peak` `:1122`（UT 斷言其等於分量總和）。
- 解碼路徑預設仍是 CPU ggml（tile 路徑本就 `use_cpu`）；Metal GPU 整批路徑不受開關影響。
- sol_vae/sol_attn（7a08036）是 transformer 注意力側，與本 int8 convrot VAE 空間串流正交，未混合。

## 3. 等價性實測（CPU，位元相同）

- 合成小張量拼貼對拍（`tests/test_stream_video_vae.c` mode `tiles`，4 組態）：
  128×192×3f（2×2 均勻）、96×96×2f（單 tile）、48×176×1f（非均勻 overlap）、
  **768×1344×1f（產解析度網格）**——streamed 輸出與整幅參考拼貼 **逐位元相同**；
  產解析度組 streamed 常駐 live tiles 1,572,864 B vs 全幅保留 22,020,096 B（**14×**）。
- 引擎級真實 shape 串流：latent 17×96×168 → 56 幀（3 chunk）CPU 解碼，預設 vs
  `H3_VAE_LOW_MEM=1` 輸出逐位元相同（同測試 `full` 前段，async 回退路徑同檢核，8f 16×16 逐位元）。
- 增量 mux 回歸逐位元 PASS（`mux` mode）；CPU 安全測試套件零回歸：`h3_tests` 1768 checks、
  `h3_gguf_tests` 9、`h3_native_loader_tests` 253、`h3_native_rotquant_tests`、
  `h3_tokenizer_tests`/`h3_av_mux_test`/`h3_stream_video_vae_test` 全綠；
  `h3_bf16_tests` 僅因缺 fixture `misc/fixtures/h3_dit_bf16.safetensors` 跳過（與本改動無關）。

## 4. 峰值公式與 1344×768×124 推算（latent 48×84×36；引擎自算，非手推）

UT 執行輸出（`h3_stream_video_vae_test "" tiles`，2026-12-05）：
tile 3×5 @320px（引擎啟發式選 320）；各分量（bytes）：

| 分量 | 值 | 說明 |
|---|---|---|
| resident weights | 3,027,805,208 | f32 解碼權重組（公式＝Σ w×h×k²，engine enum） |
| gpu activations | 140,935,280 | 每 tile-chunk 批：patches=6×20×20 |
| window | 272,498,688 | 22 幀視窗全 tile（22×5 幀 latent chunk） |
| temporal cache | 61,931,520 | 5 幀像素重疊 |
| strips | 40,550,400 | (5−1) 帶 × 帶高 256 × 1344 × 3ch |
| live tiles | 54,067,200 | 每帶 5 tile 常駐 |
| host latent | 13,934,592 | 48×84×36×16（**待優化**：全 latent 常駐，應縮到視窗） |
| **合計** | **3,611,722,888 = 3.36 GiB** | UT 斷言＝分量總和、<25 GiB tier **PASS** |

加全片輸出累加 1.27 GiB（現行 `final_rgb` 仍整段常駐）→ 解碼端推算峰值 **≈4.63 GiB ≪ 25 GB tier，PASS**。
公式：`peak = weights + act(patches_per_chunk) + window(22f) + 5f + strips(count_y−1, band_h, W) + live(band_w tiles) + latent`；UT 以公開軸重建斷言幾何（`tiles_axis_build(768/1344, 320)` 與 peak 一致）。

## 5. 真實模型執行狀態（佇列中，未完成項誠實標記）

`tools/run_lowmem_vae_queued.sh`（job `h3_r23_solvae_lowmem`，peak 宣稱 RAM 10 / Metal 11 GB，
>8GB 已申報；governor 127.0.0.1:8095；不觸 Strata）：ALLOW 後依序跑
`./h3_stream_video_vae_test /Users/cyliu99/AI/h3c_mac_20261125/model_native full`（預設）與
`H3_VAE_LOW_MEM=1` 同命令，證據寫入 `docs/evidence/h3_r23_solvae/stream_lowmem_*.log`。
21:5x 啟動時 governor 仍 QUEUE；SSD5（symlink 目標）離線，故用 Mac 本機 10.4 GB
`model_native/FL2VA/video_vae/source/model.safetensors`。結果未回前此項標 **PENDING**。

## 6. Verdicts / next steps

- 合成+引擎級等價 **PASS**（逐位元）；25 GB tier 推算 **PASS**（3.36+1.27 GiB）；UT 綠、零回歸。
- 真實模型 LOW_MEM 路徑端到端：**PENDING**（governor 佇列，腳本+證據檔已就位）。
- 後續：(a) 把 `final_rgb` 改為逐 chunk 直出（消 1.27 GB）；(b) host latent 縮到視窗（現行全 latent 常駐於 `h3_video_vae_decoder_decode_stream` `:1257` 起）；(c) tile 級 GPU 解碼讓 320px tile 走 Metal（現行 tile 路徑 CPU）；(d) 真實模型數字回填本檔 §5 後再宣稱 tier 實測。
