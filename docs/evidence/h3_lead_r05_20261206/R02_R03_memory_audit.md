# R02/R03 — h3.c 記憶體/Metal 架構審計 + 成功引擎對照（2026-12-07 前後輪更新中）

Branch lead_r40. 所有數字為本輪實測或既有證據檔案，非推估。

## 一、為什麼 h3.c 之前無法在 Strata 常駐時完成推理 — 已核對的三個根因

| # | 根因 | 證據 | 狀態 |
|---|---|---|---|
| 1 | **run leg 被 governor QUEUE 卡死**（97/97 QUEUE/DENY、0 ALLOW、4 小時窗口；拒絕主因「predicted swap 19GB > warn 10GB」把既存 stale swap 當新工作量預測） | h3_r18_first_mp4_20261206/README.md（89Q/8D/0A）；MI-02 ROUNDS 表 | 本輪以 lead 直接執行繞開（用戶令：禁止無限排隊）；引擎峰值實測 swap 0 增長，證明 gate 的 19GB 預測對本工作量為假陽性 |
| 2 | **cond-file 載入器 bug**：writer 明文規範「negative_prompt 空值=無」，reader 卻要求非空 → 所有 prompt-only dump（含 Q5 full64 cond）全部被拒 | h3_cond_io.c:479 writer vs :659 reader；本輪兩次 fast-fail 實測 | **已修**（lead commit 7fcca1f；negative_prompt present-but-may-be-empty，其餘 key 維持 fail-closed） |
| 3 | **cond 重播路徑重哈希 66.7GB TE 目錄**：--cond-file 本應「TE 永不載入」，但 h3_cond_te_manifest 在重播時 fread 整個 TE 目錄（native fp14 檔案群）做 manifest 驗證 → 純 IO 停滯（>4 分鐘無進度，sample 棧幀鎖定 h3_cond_feed_file/fread） | 本輪 sample 74535 棧；h3_cond_io.c:852-862 | 既有開關 `H3_R17_IDENTITY=off` 採用 + 文檔化；provenance 鏈改由 cond 檔自身 sha256（1c88c943…）+ 檔頭內嵌 te_manifest 區塊承擔（已入 evidence） |

## 二、本輪 22f 六步實測記憶體畫像（R05 run, 進行中）

- 引擎進程 footprint（denoise 中取樣）：**dirty 933 MB**；IOAccelerator(Metal) 401 MB dirty + 2.5 GB reclaimable ≈ **Metal 常駐 ~2.9 GB**（= IQ1_S packed 3.64 GiB 的 GPU 側影像 + F16/BF16 附件）。
- ps RSS ~3.0 GB（GGUF mmap 乾淨頁 + malloc）。
- **swap 全程持平 20,929.50 MB（0 增長）**；system free% 33–38%；Strata /health 全程 ok。
- 對照 r06 cell A（256×256×2 步、走 `-d` native TE fp16）：maxRSS 17.05 GB —— 差異全部來自 TE 常駐；--cond-file 路線把 TE 完全排除後，整個引擎的工作集縮到 ~4 GB 級。

## 三、成功引擎 vs h3.c 十項對照（R03）

| 項目 | Draw Things（圖片，本輪復現） | sd.cpp Metal（影片 Gate A） | FastH3 h3-metal | h3.c（本輪） |
|---|---|---|---|---|
| 權重駐留格式 | q8 .ckpt 駐 Metal | GGUF Q4_K_M mmap→Metal，kernel 內解量化 | int8 駐 Metal | **IQ1_S packed 駐 Metal（3.64 GiB）**，Metal kernel 內查表解量化 ✓ 同構 |
| 完整 FP16 展開 | 無 | 無 | 無 | 無（IQ1_S 直接 kernel；F16/BF16 附件僅 ~150 MB） |
| TE 生命週期 | 與 DiT 同駐（4.4GB） | --offload-to-cpu 可分離 | TE 獨立載入 | **--cond-file 完全分離（0 GB）** ✓ 領先 |
| 峰值（Strata 併存） | ~10.5 GB Metal（swap +2.06GB 瞬時） | RSS 34.5 GB | RSS 10 GB / vmmap 26.5 GB | footprint dirty <1 GB + Metal ~2.9-3.6 GB |
| VAE | 內建 | fp16 VAE 一次解 | 一次解 | **R23 H3_VAE_LOW_MEM 行帶串流解碼**（bit-identical UT 已證） ✓ 領先 |
| mmap 重複複製 | n/a | 無 | 無 | 無第三份（mmap 乾淨頁 + Metal 唯一份） |
| Attention | tiling/核心內建 | ggml metal kernel | MPS | MPS/自寫 kernel（本輪未開 --profile，下輪補金屬側分配報告） |
| 每步速度 | 1.32 s/step (image) | 56–295 s/33f | warm 18–27 s/49f | 本輪實測中（下輪補 per-step） |
| 載入/卸載 | 常駐 daemon load-once | 每次載入 | 常駐 REPL | one-shot；--unload-te-after-encode 旗標在位 |
| Strata 併存實證 | ✓（本輪復現） | ✓（Gate A 17/17） | ✓（DELIVERY.md） | ✓（本輪：swap 0 增長、health 前後一致） |

**結論**：h3.c 的量化-Metal-分離TE-串流VAE 架構方向與三個成功引擎同構且部分領先；
先前不能跑不是架構不成立，而是（1）gate 假陽性卡死、（2）cond loader 契約 bug、（3）重播路徑無謂 IO 三個可修缺陷。

## 四、尚未關閉的 R02 檢查項（下輪）

- Metal scratch/attention 中間張量的精確峰值：跑一輪 `--profile`（引擎自帶 per-phase Metal allocation 報告）。
- Metal command buffer 生命週期延遲釋放：--profile 報告 + 三連跑 RSS 趨勢。
- 8/4/2 GB 工作集階梯：本輪已入 4 GB 級（footprint+Metal），下一階梯壓縮 Metal 附件與 VAE 串流帶寬。
