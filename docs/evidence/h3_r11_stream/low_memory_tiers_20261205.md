# h3.c 極低記憶體分級研發（r11，2026-12-05）

依據：tela v0.4.1 源碼審計（tela_streaming_audit_20261205.md，commit
01a63a7）+ h3.c 既有 SSD streaming 方案。原則：不追速度，追極低占用、
正確性、長期穩定；Strata 8080 永久最高優先；所有 heavy 步驟服從 Governor。

## 已落地的 streaming 組件與實測

| 組件 | 狀態 | 實測證據 |
|---|---|---|
| 窗口化 Video-VAE 解码（`h3_video_vae_decoder_decode_stream`，12 latent 窗、RGB sink 回呼、tela 式 overlap-copy-back） | 完成、編譯乾淨 | — |
| 增量 FFmpeg pipe mux（`h3_av_pipe_*`，音軌常駐 writer 單執行緒） | 完成；本輪修掉 write_video 每窗關閉 pipe fd 的 bug（`close_when_done`），多窗寫入先前會 EBADF | mux 等價測試 PASS |
| **mux 等價（像素級）** | **PASS**：stream（含 4×12 幀增量 pipe mux）vs buffered golden 解碼後 sha256 逐位相同（42e2e1c64d2b6711…，1200×900×100 幀） | `h3_stream_video_vae_test mux` |
| **mux 路徑記憶體** | 峰值 RSS **24.9 MB**，swap 增量 **0** | `/usr/bin/time -l` 實測 2026-12-05 |
| Metal 解码等價（20 anchors vs golden） | 已寫入同一測試，Governor QUEUE 序列化執行中 | tools/run_stream_vae_queued.sh |
| E2E 像素對拍（舊 binary / 新 buffered / 新 stream，同 seed 3×） | 佇列中（互鎖串行） | tools/verify_stream_e2e_queued.sh |

注意：CUDA 6GB VRAM ≠ Mac 6GB 統一記憶體。tela 在 Mac 上的 100MB tile
環=28.6MB 是 GPU buffer，但 host staging 另計且無上界（審計發現 H1）；
h3.c 的預算一律以「全程序 RSS+swap+compressed 實測」為準。

## 記憶體分級（全程序口徑：DiT+TextEncoder+VideoVAE+AudioVAE+host buffers+swap）

| 級 | 策略 | 常駐部分 | SSD 讀取 | 狀態 |
|---|---|---|---|---|
| 8GB | DiT bf16 per-block admit（tela 同款 credit-admit+ring，h3.c 移植）+ 本輪 VAE 窗口解码（RSS 25MB 級）+ audio PCM 26MB | 權重 ring ~2–4GB + 激活 | ~2.9GB/step（bf16） | VAE/mux 已測；DiT ring 待實作 |
| 6GB | 同上，DiT 改 IQ1_S GGUF streaming（既有 convrot+per-block admit）+ MultiDiffusion 8–12 latent 時間窗（host latents 每窗 ~92MB） | ring 更小 + 激活 | ~1.5GB/step（IQ1_S） | 組件齊，組合待跑 |
| 4GB | IQ1_S + 更細 sub-block 環 + latents 全 SSD（每 block 讀回，tela weight-streaming 純度） | <2GB | 每 step 全權重+latents IO | 需 IO 帶寬實測（~40MB/block） |
| 2GB | 極限：IQ1_S sub-block + 雙流 pipelined（tela double-stream 同構）+ 全部 host tensor SSD-backed；VideoVAE 窗口 RSS 25MB 已證明可行 | <1GB 權重環 | IO 瓶頸（實測定案） | 研究項 |
| 無 Video-VAE 路線 | pi-H3 1.5 DWD（直接 latent→像素域訓練，免 9.7GB VAE 常駐） | — | — | 評估：DWD 檢查點是否存在、與 Ref2VA cond 機制相容性待定 |

tela 借鑒要點（比 h3.c 現行 per-block admit 更強）：
1. **credit-based admission**：以「未來 actual-peak 視窗」預測准入，比事後 OOM 重試安全（h3.c 現行 admit 為事前估算，可升級）。
2. **resident-first 遞移**：權重常駐/部分常駐/純流式三級同構排程，resident 權重先發射不阻塞流式鏈（h3.c 現有 resident 模型未排入環鎖，移植時保留）。
3. **budget headroom ×1.2**：激活預算留 20% 餘量，且 Mac 上必須用 wired+compressed 實測校正係數，不照抄 CUDA 數字。
4. **host 側必須加環**：tela 的 host staging 無上界是已知缺陷（審計 H1），h3.c 移植環設計時 host 側同樣上環。

## 待辦（按優先序）
1. Metal 解码等價佇列結果（run_stream_vae_queued.log）。
2. E2E 三變體像素對拍 VERDICT。
3. 正式配方（1344×768、124 幀、Ref2VA、Flex 6-step）在 H3_STREAM_RGB=1 下的全程序 RSS/swap 實測 → 填實表。
4. DiT per-block credit-admission ring（tela 升級移植）。
5. Strata 四路併發共存 + 連續 10 鏡 + 24h 穩定性。
6. MultiDiffusion 時間窗與可中斷/可恢復 checkpoint 機制。
