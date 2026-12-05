# h3-unified 總路線圖（2026-12-05，用戶最終定案，取代此前分支式編號）

**最終交付**：單一 Mac 原生 C/Metal GGUF **Pika H3 Flex 6-step** 低記憶體影片推理引擎（暫名 h3-unified）。
不是三套工具外部串接、不是 Python wrapper、不是 ComfyUI workflow。核心原則：**相同模型、相同 LoRA、相同推理配方，只換推理引擎與量化儲存格式**。

## 研發方法切換（2026-12-05 21:35/21:47 用戶指令，最高優先，凌駕本檔舊節奏）

**驗收回合 R01–R10（用戶 21:47 定義，未通過不得標 PASS；不得小步停下等指示）**：
R01 IQ1_S 真實模型載入+單層 Metal 運算 ▸ R02 既有 conditioning 跑通全部 DiT blocks 單步 ▸ R03 修 IQ1_S 算子/RoPE/sigma/velocity 數值差異（與同權重 CPU 參考對拍） ▸ R04 Pika H3 Flex 6-step 整合+LoRA×pruned 相容性 ▸ R05 VAE 分塊解碼，輸出第一支真實 MP4 ▸ R06 tela 低記憶體移植（clean-room），逐步降峰值 ▸ R07 逐級升解析度/幀數至 1344×768×124f×6-step ▸ R08 單一 Mac 原生 CLI（無 ComfyUI/常駐 Python 推理服務） ▸ R09 Strata×影片引擎併發穩定性 ▸ R10 技術文件+GitHub+AI-Skills。
**記憶體預算目標 8GB**（必要時以分層串流/分塊/buffer 重壓低；可行預算依實測調整）。TE 未完成前以既有 conditioning 驗 DiT，不得阻塞主線；不再下載任何 DiT；Q4_K 僅作數值/畫質對照。排隊/巡檢/磁碟歸因不再是研發成果——成果 = 源碼修改 + 模型執行 + 影片輸出。

- **唯一主線模型** = 現有最小 pruned IQ1_S GGUF（`MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf`，4.06GB，sha 已錄）。直接在現有 h3.c 源碼上修改，每回合閉環：真實模型執行 → 定位瓶頸（逐階段記錄記憶體配置/峰值/失敗位置）→ 修改 C/Metal 源碼 → 重新編譯 → 同模型重跑 → 數值+記憶體驗證 → **Git commit+push 後才進下一個瓶頸**。
- 研究報告/設計文件/獨立 Python 原型**不構成回合產出**；小張量測試僅為源碼修復的輔助驗證，不得代替真實模型測試。
- **逐級擴大階梯**（Pika H3 Flex 六步配方，驗 GGUF+LoRA 相容性）：640×352×4f → 640×352×12f → 832×480×32f → 1344×768×64f → 1344×768×124f。每級遇記憶體瓶頸就回源碼修改，**不得單純排隊等待**。
- Governor 拒完整推理 → 改用更小的實際模型執行單元驗證；不得強行執行、不得繞閘/降門檻。以 `--cond-file` 避免載入 TE。
- 源碼修改優先序：GGUF mmap（禁全模型反量化常駐）→ 逐 tensor/逐 block 載入釋放的 → tela 低記憶體量化運算移植 Metal（clean-room）→ fused dequant+matmul → attention 分塊 → activation/scratch 重用 → ring buffer depth-1 優先（穩定後才研究 depth-2）→ TE/DiT/VAE 分階段執行與卸載 → VAE 時空分塊串流解碼。
- **次要支線**：TE GGUF 轉換（f16/Q4_K_M/Q5_K_M 已產出 @ MiniMax-H3-gguf/TE/，數值驗證繼續但不阻擋主線）；大型模型新下載暫停。初期不追求生成速度，優先穩定性與正確性。
- **核心驗收**：以最小 GGUF 成功生成完整六步影片，且 Strata 8080 全程正常服務。

## 階段（用戶 R01–R40 定義）

| 階段 | 內容 | 主要地基（繼承，勿重做） |
|---|---|---|
| R01–05 資產審計 | antirez/h3.c、sfumato-ai/tela（**v0.4.10**，24h 內 9 版，機制逐項重驗在位）、~~zcag/tela~~ **勘誤：非 tela fork，是 Go+PG wiki（AGPL）**、我方 fork、AI-Skills、ODA tela 成果；GGUF/Metal kernel/低記憶體串流/六步成果全盤回；功能·算子·模型格式·**授權**·缺口對照表 | upstream_h3c_audit_20261128.md；tela_v041_streaming_audit.md（標註 v0.4.1 tag）+ tela_port_decision_20261205.md（e07fc32）；**tela_duo_source_audit_20261205.md（25b5a51，16 列缺口表+授權判定）**；r16 gap audit G1-G6（9e20564）；low_memory_tiers_plan；本文件以下資產清單 |
| R06–10 統一模型層 | ODA 驗證之 Pika H3 Flex 模型來源+LoRA；GGUF TE/DiT/VAE；Q4/Q5/Q8/IQ1_S/INT8；tensor mapping、LoRA 合併、tokenizer、RoPE；manifest+SHA256 | MiniMax-H3-gguf/（IQ1_S pruned 4.06GB sha 已錄、Q4_K 11.4GB sha dd948e08…）；FL2VA_R01/；convrot sidecar（skill native_a8w8）；gguf_native_iq1s.md；fold_flex_lora.py 已落地 |
| R11–16 tela 低記憶體移植 | 真实源碼審計（不憑文件）；分層串流、非同步預取、雙緩衝、有界 buffer、SSD mmap 按需、禁全量反量化、記憶體預算+動態調度器 | r16 gap audit G1-G6 對應 P0-P3 計劃（credit admission、per-block admit）；既有 ssd-streaming 路（h3_dit.c:940-972,3468-3543）為半成品地基 |
| R17–22 Metal 算子 | fused dequant matmul、W4A4 等效、attention/RoPE/MLP 優化、CPU/CUDA/Metal 數值一致性、kernel 效能+峰值比較 | TE 生命週期支線（worktree wt-h3c-te，R17 flags --dump-cond/--cond-file/--unload-te-after-encode，H3C1 fail-closed 格式）直接併入；native_a8w8.md（NAX INT8 事實）；forward_tap_replay.md |
| R23–28 六步正式產線 | 完整繼承 ODA 配方（sigma schedule/CFG1.0/sol_attn tau1.3/SelfLift0.4→upscale/sol_vae/參考圖+動作+音訊 conditioning）；固定 latent/cond/sigma 與 ComfyUI、tela 逐層對拍；禁換基礎模型迴避 | run_recipes.md（Mac 已測 baselines）；golden 配方凍結記錄（skill h3-metal-fasth3-video）；tap dump 工具 SD_TENSOR_DUMP_DIR（sd.cpp fork） |
| R29–32 統一生命週期 | TE 編碼即卸、cond 落盤快取、DiT 按預算逐層串流、VAE 分段解碼、統一記憶體管理器、完成即釋放 GPU/CPU/mmap | R17 支線 + decode_stream（h3_video_vae.c:977）+ h3_dit_free 非 preview 路 |
| R33–36 單一執行工具 | C 主程式+ObjC 橋+Metal shader 單機 ARM64 原生檔；無 Python/PyTorch/ComfyUI/CUDA；CLI+HTTP API+批次+按需啟動；GGUF 外置、kernel 內嵌；6/8/12/16/20/24 GiB 預算模式 | 現 h3 單一 binary 已是 C/ObjC 原生（沿用，非重寫） |
| R37–40 正式驗收 | 640×352×17f → 832×480×124 → 1344×768×124 六步正式；10 鏡/30 鏡連續；Strata 四路併發共存；24/72h 穩定；GitHub 發布原生檔+證據；AI-Skills | e2e 佇列鏈（verify_stream_e2e_queued.sh）；Governor 語義（rgov /admit） |

## 硬性限制（永久）
Strata 8080 不停不重不改；不繞 Governor；Phase MEM Director 修復繼續；穩定性>速度、品質>極端量化；單模組 PASS ≠ 整片 PASS；缺陷從源碼修復不用外部腳本掩蓋；既有成果全部繼承。
**授權紅線（tela_duo_source_audit 判定）**：tela = Sfumato Source-Available Community License（<$1M 免費、衍生散布受綁、可撤銷）→ **只准 clean-room 移植機制、嚴禁複製 tela 碼進我方 MIT 倉**；antirez/h3.c = MIT 乾淨（h3_shaders.metal:850 ccv BSD-3 出處註記保留）；AGPL（telawiki）零接觸。

## 節點可达性 FACT（2026-12-05 實測）
- ODA desktop-odaqn0d（Windows，RTX5060Ti×2）Tailscale active，但 SSH 從 Mac 不可達（publickey,password 全拒）→ ODA 成果經 GitHub/AI-Skills 回收，SSH 通道另行建設。
- debian-1 Tailscale active，port 22 refused → 同上。
- antirez/h3.c upstream HEAD = 8974cc0（= 我方 fork 基，無上游新 commit 需併）。

## 已知 BLOCKED / UNKNOWN
- zcag/tela 內容未審（R01 子項進行中）。
- Q5_K_M/Q4_K_M **TE** GGUF 已由 R06 產出入資產庫（f16/Q5/Q4 大小+sha 見進度表 R06 列）。
- 1344×768×124 全鏈 GGUF-Metal 記憶體峰值未測（Governor 佇列）。

## h3-unified 進度表（2026-12-05，as of 21:00）

| 項 | 狀態 | 實證 / 位置（均已 git 核驗） |
|---|---|---|
| R01 tela 雙源審計 | 已落地 main 分支 | `25b5a51`（upstream v0.4.1→v0.4.10 re-anchor、Sfumato Source-Available 授權判定、zcag/tela=同名 AGPL Go wiki 非 fork、16 列移植差距表）+ `15f8487`（zcag 更正複核 + 授權紅線：**clean-room 機制移植專用、嚴禁複製 tela 碼進 MIT 倉**）。（任務單所列 `29104ed`/`0834290` 兩 hash 於本倉不存在，對應實據即上述兩筆。） |
| R01-assets 資產盤點 | 已落地 | `docs/research/production_assets_audit_20261205.md` @ `1d79d92`：Pika H3 Flex 6-step 配方 ground-truth（含 rho-erratum 更正、sol_vae 不在生產鏈發現）、89 檔 / 571GB SHA256 manifest 全數比对 upstream oids 相符 |
| R17 TE 生命週期 + cond-on-disk | 已合併 `57b7196d6` | `--dump-cond` / `--cond-file` / `--unload-te-after-encode` + H3C1 v2 共享 cond 格式（fail-closed），11/11 UT 通過；oracle C_diff、e2e-lite、RSS 三實測 Governor 佇列中：`tools/verify_r17_oracle_queued.sh`（`db70326`）21:00 實測 **DENY 誠實排隊**（committed 156GB > hard 115GB），16h 窗口，過窗記 BLOCKED_RESOURCE |
| R11 planner+ring（本輪收官，A/B 佇列中） | `r11_unif_engine` @ `fd854e3`（fork tip=本地 tip） | T-A budget planner **PASS（單元層）**：`h3_mem_planner.c/.h` clean-room 算術 + `--memory-budget-gib` 白名單 CLI；Governor headroom 9.41GiB 實測封顶 resident 15（6→3、8→10），無 flag 時語意逐位等同基底 `15f8487`。T-B prefetch ring depth-2 **PARTIAL**：雙緩衝 ping-pong + lease/GPU-drain-gated release（修掉提前覆寫 data race）、新舊兩樹 `make h3` 0 錯誤；peak-mem 端到端待放行。T-C **PASS**：`docs/design/r11_stream_quant_gemm_gate.md`（gate 現位 2284–2292；建議下一步＝GGUF engine×ring 對拍 R5c golden）。A/B 煙火（base/d2/b8、640×352×17 steps=1 seed42）佇列中：`tools/verify_r11_budget_ab_queued.sh`（21:20 實測仍在輪詢，12+ 次 DENY：committed 187–191GB>115、wired 47–49%，壓力=Strata pinned+用戶 app；6h 窗口逾時自動記 BLOCKED_RESOURCE）。合併入 docs 分支待 A/B 數值補齊。每筆 commit 附「mechanism port, no tela-derived code」。 |
| R18–R25 分散式 TE 批次 | 收官、多項佇列中 | 路線圖 `docs/research/r18_r25_distributed_te_roadmap.md`。進行中實據：TE GGUF 量化階梯 `llama-quantize` Q5_K_M run 中（21:20 觀測 pid 79212，QAT 產物路線、原版不載入）。各項 DENY/QUEUE 皆誠實佇列、未繞閘、Strata 零觸碰（細項證據見各項 evidence 文件）。 |
| R18 第一支 MP4（驗收 2026-12-06） | **BLOCKED_RESOURCE**（Governor 4h 窗口 01:58→05:59 無 ALLOW，97 判定 89 QUEUE/8 DENY；swap_used 18.7–19.3GB>warn10 恒發、wired 47–49%） | 階梯 640×352×22f(12/8→8/5)→512×288(7/4.5)→384×224(6/4) 皆拒；verdict 探測 3.5/2 亦 QUEUE（飽和與宣告規格無關）。4f 對引擎非法（`h3.c:1055-1057` 最短 22f chunk，issue 轉 MI）。Strata `/v1/models` 97/97 sha `f38e9802779e` 零變化；卸載觀察 **BLOCKED_OBSERVATION**（引擎未放行故無切換點）。cond-file 路線就緒（`r18_cond24_seed7.cond` 249KB）供下輪跳過 TE：`docs/evidence/h3_r18_first_mp4_20261206/`（README 全量統計+可重現命令） |
| R06 TE-GGUF 階梯（validation 收官） | 完成 `7aa6ed5`，已推 fork `r06_te_gguf`（ls-remote 2026-12-06 核驗同 tip） | 產物：f16 65.5G sha `9dde6383…`、Q5_K_M 23.2G `ceb29b37…`、Q4_K_M 19.7G `c7a4a484…`；tensor 映射 **707/707 PASS**（0 缺 0 多 0 shape 不符）；cosine≥0.995 兩量化 **93/93 PASS**（Q5 最低 0.999165、Q4 最低 0.996765）；maxerr≤2.5%×RMS 嚴門檻各 **60/93 FAIL**（outlier 尾、如實記錄不假 PASS）；tokenizer 151936=embed 行數、merges 151387、與 FL2VA 乾淨 vocab 逐 token 前綴一致（293 PAD 保留行合法）。引擎 TE 端只讀 HF safetensors → conditioning 端到端 A/B **BLOCKED_INTEGRATION**（名字映射/Q4Q5Q6 dequant dispatcher/反序 shape 未現，GGUF-TE loader 開發中）：`wt-h3c-tegg docs/research/te_gguf_ladder_validation_20261205.md` + `docs/design/r06_te_gguf_engine_integration.md` |

