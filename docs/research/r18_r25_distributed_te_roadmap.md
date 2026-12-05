# R18–R25 路線圖：分散式 TE 文字編碼架構（2026-12-05，用戶指令）

前提（用戶已接受）：R16 實測定調 Strata(Flash 2560/248320 hybrid) 與 H3 TE(Qwen3VL 5120/64L/151936) 架構不相容，放棄直接共用權重。

最終目標：**Mac 不常駐任何額外 TE 模型即可完成 H3 影片生成**，且 Strata 8080 正常服務不受任何影響。

## 需求 → 分階段映射

| # | 用戶要求 | 階段 |
|---|---|---|
| 1 | TE 獨立 CLI + HTTP API | R18a 抽取 h3_te 獨立 CLI（CLI 先行，HTTP 後上） |
| 2 | Mac ARM64 / Linux x64 / Windows x64 | R18b 跨平台建置矩陣（CMake ggml；Windows 記 UNKNOWN 直至實測） |
| 3 | CPU / CUDA / Metal / 混合卸載 | R18b（Metal+CPU 本機實測；CUDA 於 ODA RTX5060Ti×2；離散 GPU 卸載 ggml offload 路徑評估） |
| 4 | Q4/Q5/Q6/Q8 TE 量化，逐張量對拍原版 oracle | R19 量化階梯（safetensors→gguf→ggml quantize；cosine/max-err 逐張量表，FAIL 即停） |
| 5 | 遠端 conditioning，Mac 直接接收、不載本機 TE | R20 h3.c `--cond-url` / `--cond-required`（失敗只重試/排隊，嚴禁自動 fallback 載大 TE） |
| 6 | cond 二進位格式：模型 SHA、tokenizer SHA、dtype、shape、mask、layer selection、完整性校驗 | 規格已在 R17 worktree 落地（H3C1 擴充頭 + payload SHA + fail-closed 驗證，用戶 2026-12-05 直接指令 steer），R20 服務複用同一格式 |
| 7 | 相同 prompt/模型/參數 → 內容雜湊快取 | R21 cache dir，key = SHA256(model_sha ‖ tok_sha ‖ prompt ‖ 參數) |
| 8 | ODA / Debian / Mac 多節點分工，選資源充足節點 | R22 節點註冊+資源探查（Governor 語義延伸；ODA=Tailscale desktop-odaqn0d，先行健在性實測） |
| 9 | TE 按需喚醒、完成卸載、閒置自動退出 | R20 服務端：每請求可常駐窗口+idle TTL 自動退出（launchd/systemd 拉起） |
| 10 | 本機 TE / 遠端 TE / 預先編碼 三方案比較（速度、峰值記憶體、影片品質） | R23 三通路對照表（同 prompt、同 seed、同配方，分級分辨率） |
| 11 | 遠端失敗可重試/排隊，不得自動在 Mac 載入大型 TE | R20 硬規則（程式層開關強制，非約定） |
| 12 | 全程 Strata 8080 正常服務、不得修改 | 永久規則（AGENTS.md 保護令） |

## 既有積累（复用，勿重做）
- R16 審計：docs/research/strata_te_sharing_audit_20261205.md（21b33b4@fork）。
- R17（進行中，worktree wt-h3c-te，branch r17_te_lifecycle）：--dump-cond / --cond-file（跳過 TE 載入、SHA 驗證 fail-closed）/ --unload-te-after-encode + oracle 對拍工具。R18 的 CLI 直接以 R17 的 TE 抽取與格式為地基。
- 量化 TE 現成資產：r07 nvfp4 GGUF（24.3GB）——R19 階梯起點對照。

## 驗收口徑
每階段 PASS/FAIL/BLOCKED_RESOURCE/NOT_VERIFIED，僅以實測數據定讞；穩定性優先於速度；數值一致性以原版 bf16 TE 為 oracle。
