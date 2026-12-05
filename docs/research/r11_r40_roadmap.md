# R11–R40 長程自主研發路線圖（用戶指令 2026-12-05）

最高原則：**穩定性優先於生成速度**。最終目標：Strata 全天候正常服務的同時，
Mac 用剩餘資源持續完成影片生成。

## 硬性限制（每一輪都有效）
1. Strata 8080 / vision / draft engine：不得停止、重啟、暫停、kill、修改。
2. 不得改 Strata 主模型、context、KV cache、併發數、launchd。
3. 不得強制清 swap、繞 Governor、為過閘放寬安全門檻。
4. 所有重型測試經 Governor 8095 准入（rgov，job 誠實申報 peak_ram/peak_metal）。
5. 資源不足 → 繼續源碼研發/靜態分析/輕量測試，不無限空等（佇列腳本一律有硬期限 → BLOCKED_RESOURCE）。
6. 未實測不得標 PASS。驗收表只用 PASS / FAIL / BLOCKED_RESOURCE / NOT_VERIFIED。

## 巡檢政策變更（用戶 2026-12-05）
- R08b CPU 閉環已完成 → 重複巡檢 cron（job 69bdf84f8abf，每 90 分鐘）已移除。
  證據與結案保留：`docs/evidence/h3_r08_maint_20261203/CLOSURE_20261204_cpu_chain.md`
  + 最後巡檢 commit 4df78d6（50/50 refchain、650/650 CSV、closure PASS）。
- 尚未完成的 **Metal 驗證不屬 R08b**，移入 R11 後續驗收（佇列腳件化，見下）。

## 階段
### R11–R15 Streaming 閉環（進行中）
- Metal VAE 20-anchor 等價：tools/run_stream_vae_queued.sh（佇列中）。
- 三路 E2E 對拍（oldbuf=c77fd90 pin / newbuf / newstream）：tools/verify_stream_e2e_queued.sh。
  舊 binary 冷存 scratch/accepted/r11/h3_c77fd90_oldbin（sha256 8c5979b1a8b0170a…，pin 於 c77fd90）。
- 驗收細項：窗口重疊區逐像素、首尾幀、音訊同步（PCM 軌 sha）、幀數、像素 sha256。
- 記錄分欄：CPU RSS、Metal allocation（ps RSS 不含 Metal → swap 增量+footprint 代理）、
  memory_pressure、compressor、swap 增量、SSD I/O（`iostat`/`fs_usage` 取樣）。
- 禁令：24.9MB 是 **窗口化解码+mux 路徑** 的 CPU RSS，不得宣稱為完整 VAE 或整支影片生成記憶體。

### R16–R22 DiT 超低記憶體引擎
- 借鑒 tela：credit-based admission（事前預測未來窗 actual-peak）、resident-first 遞移排程。
- per-block 事前預測准入；GGUF mmap + 逐層載入 + 按需反量化 + Metal buffer 重用。
- 有上限的 SSD staging buffer / host ring / GPU buffer pool（host 側必須上環，補 tela H1 缺陷）。
- 單一權重副本原則：CPU、Metal、反量化產物不得同時多份。
- 四種預算模式：額外 2 / 4 / 6 / 8 GB（全程序口徑，含 TextEncoder+VideoVAE+AudioVAE+host buffers+swap）。
- 不足時：安全等待、降級、checkpoint 保存——不得 OOM。

### R23–R28 Strata 共存調度
- Governor 動態預測影片任務對 Strata 的影響（准入前影響模型，非事後補救）。
- 以 Strata 自然負載觀察 1→4 路併發（**不自發壓力測試**打正式服務）。
- Strata 優先取記憶體與算力；影片引擎在 block/step 安全邊界暫停並釋放可回收資源。
- 研究 Metal command buffer 粒度/GPU 工作切片，避免長阻塞 LLM。
- 記錄 Strata TTFT、tokens/s、P95、HTTP 錯誤率、模型一致性（/v1/models 對照）。

### R29–R35 正式影片驗證（逐級，每級記錄畫質/身份一致性/記憶體峰值/SSD 讀取量/時間/Strata 影響）
低解析短影片 → 832×480×124 → 1280×720×107 → 1344×768×124（Ref2VA、Flex 6-step、角色參考圖、參考音訊）→ 多鏡連續+中斷恢復。

### R36–R40 正式交付
- 單一低記憶體入口（自動選符合 Governor 預算的模式）。
- SQLite 任務狀態：斷點續跑、失敗重試、資源回收。
- Mac Studio 128GB 與 256GB 分別給配置建議。
- 源碼、測試工具、skill、技術文件、GitHub fork 提交；證據化驗收表。

## 每輪循環
find → fix → compile → 實跑（Governor）→ 實測記錄 → commit+push fork（ls-remote 驗證）→ 更新本表狀態列。
狀態列只允許 PASS/FAIL/BLOCKED_RESOURCE/NOT_VERIFIED + 實測數字。
