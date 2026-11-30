# H3cApp 上游技術調研報告（GGUF 影片生成）

- 撰寫時間：2026-11-30 07:2x CST（調研執行自 2026-11-29 夜間起）
- 調研觸發：用戶指令「緊急追加上游技術調研…不要盲目繼續原有研發路線。先研究成熟實作，再決定 R02–R12 是否需要重新排序。」
- 倉庫：https://github.com/JunzoKamahara/H3cApp
- 文檔：https://github.com/JunzoKamahara/H3cApp/blob/main/docs/GGUF.md
- 本地鏡像：`/Users/cyliu99/AI/h3c_mac_20261125/upstream_refs/H3cApp`（唯讀參考，不進主 repo）
- HEAD：`6529012a1c6992caf191c8150e315d5632563cc3`（main，共 715 commits）
- 授權：MIT License, Copyright (c) 2026 Salvatore Sanfilippo（h3.c 原作者，經 README 確認其引擎基於 antirez/h3.c）。THIRD_PARTY_NOTICES.md 另列 ccv（BSD-3-clause，GPU shader 內出處註明）。**授權相容，可移植（須保留出處聲明）。**【FACT】
- Submodules：無。【FACT】
- 關鍵 commits【FACT】：
  - `70057efa145e9f01e52d57613bfc63021a092c69` "Engine: read ComfyUI-GGUF reshaped tensors; GGUF DiTs use split QKV"
  - `f4e5b3091e4d95e56846c174aad4d7a6a46e0121` "Read GGUF checkpoints: GPU dequantization, quantized SSD streaming"

## 0. 摘要（一句）

H3cApp 已在 M5 24GB 用 GGUF 產出正常影片；它的架構是「**GGUF=容器，計算=解量化後表示**」（resident int8 表示或 GPU 逐 block 解量化成 BF16，絕不直接在 GGUF 量化格式上做 matmul）；它**未改排程器語義**（沿用上游 Euler/velocity/時間映射），它解決的「GGUF 出雜訊」問題根因與我們 R02 定位到的 **qkv 行序 contract 不一致**是同一件事。**我們 R02 根因判定成立且有上游獨立印證；四格語義矩陣（時間映射×prediction 消耗）判為錯位方向。**

## 1. 源碼定位【FACT】

| 功能 | 源碼路徑 | 要點 |
|---|---|---|
| GGUF loader | `src/io/h3_gguf.c`（~470 行） | 頭/kv 解析；`comfy.gguf.orig_shape` 還原 reshaped 權重（70057ef）；TE 名稱對映三種 re-publish notation；`model.language_model.*`/`mmproj` aliasing |
| 量化 block 定義＋bit-exact CPU 參考解量化器 | `src/io/h3_quant.h` / `src/io/h3_quant.c` | 註明「引擎不直接在這些格式上計算，而是 GPU 展開成 BF16/F32 跑既有 kernel」；GPU `h3_dequantize` 以 h3_quant_tests 對 bit-exact 參考逐位驗證 |
| split QKV 偵測與重排 | `src/io/h3_weights.c` | `store->qkv_split = adaln_t_table 存在 && (gguf||comfy_quant) && video_patch_proj 存在`；重排公式 `dst = head*3*head_dim + part*head_dim + d`；`H3_QKV_LAYOUT` 環境覆蓋；文檔明言「把 split 行讀成交錯會出雜訊」 |
| curve AdaLN | `src/model/h3_adaln_curve.c/.h` + `h3_dit_schedule.c` | `adaln_t_table`（rank-k 基，k=32、grid 4097、S^T S 主子空間構造）；實測 51 個 projection 最差相對 L2 誤差 1.2e-4（優於純 BF16 取捨的 1.3–1.7e-3）；與我們 R5a 觀察到的 adaln_t_table contract 一致 |
| 時間映射/prediction/Euler | `src/model/h3_dit_schedule.c`、`src/model/h3_dit.c` | 正弦 timestep 特徵 `[count, TIME_INPUT]`；排程沿用上游：`clean = sample + sigma * velocity`、Euler `video_rows += sigma * v`；未見任何 1-sigma/sigma 翻轉或 eps 預測模式 |
| Metal 解量化 | `src/gpu/h3_gpu.m:351`、`src/gpu/h3_gpu_blocks.m:239` | kernel `h3_dequantize`、`h3_comfy_int8_expand`；`h3_gpu_dequantize()` 供 SSD streaming 逐 block JIT 解量化 |

## 2. 「GGUF 直接使用還是載入時轉換？M5 INT8 cache 怎麼運作？」（用戶指令第 4 點）

- **載入時轉換**。resident 模式：載入當下即時量化為引擎自有 int8 表示（~28 s、~18 GiB；無 TensorOps 的機型則展開 ~37 GiB BF16）。SSD streaming 模式：量化 block 原樣從磁碟讀入（每步 8–10 GiB），GPU 逐 block 解量化成 BF16 即用即丟（peak 8.5–9 GiB）。**任何模式下 matmul 都不直接吃 GGUF 量化字節。**【FACT，GGUF.md + 源碼】
- 「int8 cache」= 預建的引擎自有 int8 權重檔（~18 GiB，建檔 ~28 s，跨 checkpoint 共用；TE 亦可 cache 化）。M5 fast mode 走它。【FACT】
- 它們自己的實測（M5 24GB，672×384，5 s）：Q4_K_M DiT resident int8 全程 327 s / peak 15.7 GiB；SSD streaming 378 s / peak 8.9 GiB；對 ComfyUI-CUDA 參考逐 block 輸出差 2–8%。HyperFlow（蒸餾變體）resident ~30 s/step。【FACT】
- 品質門檻數據（對 Q8_0 的相對誤差）：Q2_K 27.7%（**成片壞：融化人體、格紋背景**）、Q3_K 15.6%、Q4_K 7.4%。建議 Q3_K_M 以上。TE 用 Q4_K 級沒問題（8B）；DiT 是最敏感環節。【FACT】
- ConvRot int8 safetensors 匯入：載入時**反 Hadamard 旋轉＋row-scale 還原為普通權重**再走通用路徑——「This is not ComfyUI's rotated int8 arithmetic, so ComfyUI's speed does not carry over」。我們主線的 INT8 ConvRot 融合算術（保持旋轉域計算）比他們更進一步。【FACT】
- **IQ1_S 不在支援清單**（GGUF.md 全文無 IQ1_*）→ 用戶指令第 6 點（sd.cpp 補 IQ1_S）必要且有效。【FACT】

## 3. 與我方 R02 四格實驗逐項比較（用戶指令第 3 點）

我方 2×2（`scratch/sol/r02_2x2.sh`）：A=原生 1-sigma+velocity、B=t=sigma+velocity、C=1-sigma+eps、D=t=sigma+eps。僅 Cell A 執行完（exit 0，`run_cell_A.log`，2026-11-29 17:52；B/C/D 未跑）。

| 我方假設格 | H3cApp 證據 | 判定 |
|---|---|---|
| 時間映射（t=1-sigma vs t=sigma） | 引擎沿用上游映射且成片正常（源碼+端到端紀錄） | 上游原生映射為正確基線；變體格 **N/A（錯位）** |
| prediction 消耗（velocity vs eps/Euler） | 上游 `clean = sample + sigma*velocity` 原封保留，成片正常 | velocity 為正確基線；變體格 **N/A** |
| 四格共有的污染 | GGUF arm 權重行序錯（見 §4）——四格全共用同一系統性 bug，格間比較失效 | 四格數據不可判讀；R02 目標改由替代路徑達成 |

**R02 目標「定位第一個數學分歧點」判定：PASS（經源碼+分佈+上游三重證據，非經四格）。**【FACT＋INFERENCE 區分如下】

## 4. 我方根因判定（第一個數學分歧點）

1. **主線 contract**【FACT，我方源碼】：`h3_dit.c:443-466` —— checkpoint 的 qkv 權重以 q|k|v 分組存檔，engine 以 per-head 交錯消耗；載入時建 rowmap（dst→file：`map[row] = ((head%3)*heads_per_component + head/3)*128 + row%128`）。
2. **GGUF arm 缺失**【FACT，我方源碼】：`h3_dit_gguf.c` 綁定表直接以**檔案序**行綁定 Metal iq1_s matmul（`QKV_OUT` 註「q|k|v rows」），bind/stage 全程無 rowmap/重排。GGUF 由 sd.cpp 量化產生，sd.cpp 無任何 qkv reorder（僅名稱對映），故 GGUF 行序=checkpoint 分組序。
3. **分佈印證**【FACT，tapcmp GGUF vs mainline 統計】：`v_after_qkv` std 3.86 vs 3.20（未歸一化平面能量+20%）；`out_proj_out` std 18.74 vs 6.97（能量×7.3）；`q/k_post_qknorm_rope` cos≈0.003（decorrelated）。qkv 平面之前（adaln_mod_table cos=1.0）一致。`qkv_pre_norm` mainline 側全零為插桩缺失伪影，非分歧。
4. **上游獨立印證**【FACT】：H3cApp commit 70057ef 明言 GGUF DiT 為 split QKV、錯讀成交錯「產生雜訊」，重排公式與我方 mainline rowmap 同构（`dst=head*3*hd+part*hd+d`）。
5. **為何我方 R5b 探針漏掉**【INFERENCE，方法論教訓】：R5b 將 GGUF matmul 對 ggml oracle 同序比較——兩側共用檔案序，行序錯誤自動消去（循環），只抓得到 iq1_s q8-dot 語義的小數值差（7–10e-3）。行序屬「contract 層」錯誤，需跨 consumer 端對端對照才現形。
6. 次要分歧【UNKNOWN，掛待辦】：`hidden_in` cos 0.98（GGUF arm patch/cond 路徑小偏差，fix 後復測）；TE conditioning 兩 arm 同目錄理論應等，待複核。

## 5. 技術差異表（我方 h3.c GGUF 路徑 vs H3cApp）

| 面向 | 我方 h3.c（R4/R5） | H3cApp | 判定 |
|---|---|---|---|
| matmul 資料格式 | 融合 iq1_s Metal matmul（直接吃 GGUF 量化格式，= 用戶原則 4 的字面實作） | 解量化→BF16（streaming JIT / resident int8 表示），不直接吃 GGUF 格式 |  theirs 更保守成熟；ours 是唯一支援 IQ1_S 的路线，但須先建立解量化 oracle 正確性基線（原則 3） |
| qkv 行序 | GGUF arm 未重排 → **雜訊根因** | 載入端重排（公式同构）| 需修（見 §6 P0） |
| reshaped 權重（orig_shape） | 未處理（我方 GGUF 自產 shape 相符，吃 unsloth 檔則必須） | 已處理（70057ef） | 移植 |
| TE GGUF | 未支援（TE 走 bf16 safetensors） | 支援三種 notation aliasing＋50 層裁剪 | 移植（R08） |
| curve AdaLN（adaln_t_table） | R5a 已採相同 contract | h3_adaln_curve.c，另有 dense→curve 離散化工具 | 一致，無需重發 |
| ConvRot INT8 | 旋轉域融合算術（快） | 載入還原成普通權重（慢） | 我方優；須保護（原則 7） |
| 排程器 | 上游原生（主線已驗證） | 上游原生 | 一致 |
| few-step/LoRA | 無 | HyperFlow 4/6/8 步、Turbo/DMAD LoRA 支援 | 後續提速選項（用戶速度偏好） |
| 記憶體模式 | 全 resident 為主 | int8 cache / SSD streaming 雙模式（24GB 級可用） | R07 移植方向（128GB 機仍受益於帶寬） |

## 6. 移植計畫（最小修改，授權相容）

- **P0-a（零引擎改動，本輪）**：GGUF 產生端預套 rowmap——把 pruned safetensors 的 qkv 行按 `h3_dit.c` 同一公式重排後再喂 sd.cpp 量化，重建 `minimax_h3_fl2va_pruned-IQ1_S.gguf`（v2）。engine/loader/kernel 不動 → 主線 INT8 ConvRot 零風險。
- **P0-b**：基線模型 unsloth `minimax_h3_fl2va_pruned-Q4_K.gguf`（11,420,663,904 B，SHA256 `dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10`，來源 https://huggingface.co/unsloth/MiniMax-H3-GGUF）下載中（背景，落至 `/Volumes/SSD2T/models/MiniMax-H3-gguf/`）。吃該檔需移植：TE/qkv 名稱 aliasing、`comfy.gguf.orig_shape`、split-QKV 偵測（各自 <100 行，MIT 可移植）。
- **P1**：移植 `h3_quant.c` bit-exact 參考解量化器 → 我方 CPU Q4_K 解量化 oracle + 單元測試（它們的 h3_quant_tests 同法）。作為 iq1_s/fused kernel 的正確性裁判。
- **P2（可選，R07）**：移植 GPU 逐 block 解量化 kernel（`h3_dequantize`/`h3_comfy_int8_expand`）做量化流式模式。
- 授權處理：移植檔案保留 MIT 頭＋THIRD_PARTY 條目。

## 7. R02–R12 重新排序（本調研後的修訂版）

| 輪 | 內容 | 閘 |
|---|---|---|
| R02 | 根因定位 | **完成（本文件）**：第一分歧點=qkv 行序 contract |
| R03 | P0-a 重建 IQ1_S GGUF（rowmapped）→ 重跑 cell A：影片內容必須出現（非純雜訊）；Q4_K 下載復 SHA | 內容級 PASS 才進 |
| R03b | Q4_K 基線：移植 h3_quant.c 解量化→我方 binary 走 mainline 計算路徑成片（用戶指令 6/7：h3.c 獨立 binary 完成生成） | 成片＋對 H3cApp 紀錄同量級 |
| R04 | iq1_s 數值收斂（我方融合 matmul vs 解量化 oracle；q8-dot 語義差 7–10e-3 在此處理） | 逐 block 對照 |
| R05 | 品質分級：IQ1_S(pruned) vs Q3_K_M vs Q4_K 同 prompt/seed/解析度成片對比（原則 8；參考它們 Q2_K 27.7% 誤差即壞片的門檻數據） | 決定主力量化 |
| R06 | Metal 融合 iq1_s 性能優化（CPU 正確性確立後才動，原則 3） | 排除快取命中（原則 8） |
| R07 | 量化流式模式移植（低記憶體，原則 4 精神） | peak/帶寬實測 |
| R08 | TE GGUF + aliasing 移植 | 記憶體/品質對比 |
| R09 | INT8 ConvRot 主線保護回歸（原則 7） | 主線影片逐位不退步 |
| R10–12 | 整合、文件化（每輪附時間戳中文文檔+SHA 入 Git，原則 10）、性能收尾（HyperFlow/LoRA 可選提速） | — |

## 8. 風險與 UNKNOWN

1. pruned+IQ1_S 的成片品質【UNKNOWN】：以 H3cApp 誤差尺度推，IQ1_S DiT 或落在 Q2_K(壞)～Q3_K 區間，R05 必須用數據決定主力量化；用戶「最小 GGUF」目標與品質門檻可能衝突。
2. `hidden_in` 0.98 次要分歧原因【UNKNOWN】。
3. 下載與盤：SSD2T 已 99% 用（剩 ~33 GB），Q4_K 11.4 GB 可容納；歷史 dumps 已被系统回收，後續大檔需先盤點。
4. 四格 B/C/D 未跑：按判定 N/A，不再補跑（省時）；若 R03 修復後仍有語義疑議，僅補單格。
5. 不干擾 Strata 8080：全程未碰（原則 9 遵守）；下載與重量化均為唯讀+新檔。

## 9. 證據清單

- `docs/evidence/h3_r02_20261129/`：`tapcmp_gguf_vs_mainline.json`（分佈印證）、`run_cell_A.log`（四格唯一完成格）、`r02_*.mp4`。
- 上游鏡像 commit：`6529012a…`（HEAD）、`70057efa…`、`f4e5b309…`。
- Q4_K：SHA 檔案 `Q4_K_sha256.txt`（落盤後生成）；HF API lfs oid 已記錄於 §6。
- 本文件 git commit 於同日 push（見 git log）。

## 10. 用戶方向修正（2026-11-30 上午指令，優先級高於上文）

用戶明確：調研目的=研究 H3cApp 已成熟的 GGUF 原生推理**源碼**並移植，不是下載模型/部署/執行 H3cApp。據此修訂：

1. **停止一切新增模型下載**；Q4_K 已下載件（SHA256 已核對逐位吻合）**封存保留、暫不投入測試**；§6-P0-b 與 §7-R03b（Q4_K 基線）順延，不作為當前路徑。
2. 測試一律繼續使用**本機既有最小 GGUF**：`minimax_h3_fl2va_pruned-IQ1_S.gguf`（4.06 GB），禁止擅自換大模型。
3. 移植順序改為：**移植 H3cApp 載入端 split-QKV 重排（`src/io/h3_weights.c` 邏輯，dst=head*3*hd+part*hd+d）進我方 `h3_dit_gguf.c` bind 段**（~40 行，iq1_s 行粒度 gather 即可，無需重建 GGUF、engine 主線零觸碰）→ 重跑 cell A 驗證內容級生成。此即修訂後 R03。
4. 僅 IQ1_S 相關（H3cApp 不支援處）才參考 sd.cpp。
5. 後續將產出 H3cApp × sd.cpp × 我方 h3.c **三方源碼逐區比較文檔**（loader/tensor mapping/AdaLN/時間映射/prediction/scheduler/Metal kernel 七區逐一），定位我方現有實作錯誤與移植點，同樣推入 Git。
