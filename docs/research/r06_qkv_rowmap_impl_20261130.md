# R06：GGUF qkv 行序修復實施記錄（bind 端 rowmap）

- 撰寫時間：2026-11-30 09:30 CST（run 於 09:2x 執行中，數值結果以本目錄 `run_cell_A.log` / `tapcmp_r06_*.json` 為準）
- 觸發：用戶 2026-11-30 指令「優先移植 H3cApp 已成熟且授權相容的 GGUF 實作，不要重新發明」「繼續使用本機已有的最小 GGUF」「採最小修改」
- 前置：`docs/research/h3capp_gguf_survey_20261130.md` §4（根因判定）、§10（方向修正）

## 1. 根因復述（一句话）

GGUF 檔案的 `attn.qkv_proj.weight` 行序 = checkpoint 的 **q|k|v 三大段分組序**，而我方 engine 主線（`h3_dit.c:443-466`）以 **per-head 交錯序**消耗 qkv；GGUF arm（`h3_dit_gguf.c`）直接按檔案序綁定 Metal iq1_s matmul、未重排 → 第一個 block 的 attention 即 decorrelate → 全片純雜訊。

- 【FACT】上游獨立印證：H3cApp commit `70057efa` 「GGUF DiTs use split QKV」，重排公式 `dst = head*3*head_dim + part*head_dim + d`，文檔明言錯讀「產生雜訊」。
- 【FACT】我方 mainline rowmap 同构公式：`map[row] = ((head%3)*heads_per_component + head/3)*128 + row%128`。
- 【FACT】分佈印證（r02 tapcmp）：`q/k_post_qknorm_rope` cos≈0.003、`out_proj_out` 能量×7.3，qkv 平面之前 cos=1.0。

## 2. 移植點選擇（為何 bind 端 gather 而非 P0-a 重建 GGUF）

原調研 §6-P0-a 提「產生端預套 rowmap 重建 GGUF」；用戶 11-30 指令改為「移植 H3cApp 源碼、最小修改、不動大模型」。bind 端 gather 更優：

| 面向 | P0-a 重建 GGUF | **本輪 bind 端 gather（採納）** |
|---|---|---|
| 需重跑 sd.cpp 量化（4 GB 檔） | 是 | **否** |
| 影響既有 GGUF 資產 | 新檔並存 | 無 |
| engine 主線/ConvRot 風險 | 零 | 零（只動 GGUF arm） |
| 對外部 GGUF（unsloth Q4_K 等）普適 | 否（只修自產檔） | **是**（偵測驅動） |
| 上游同構性 | 無上游對應 | 對應 H3cApp `h3_weights.c` 載入端重排 |

## 3. 修改清單（三檔 + 一測試）

### 3.1 `h3_gguf_metal.h` / `h3_gguf_metal.m` — 新增 `h3_gguf_metal_weight_bind_copy`
- 與既有 `h3_gguf_metal_weight_bind`（mmap NoCopy 綁定）同套幾何/type 驗證，改為 `[device newBufferWithBytes:length:options:]` 全量 copy 綁定：payload 呼叫返回後即可釋放，無 mmap region 註冊。
- 【FACT】SDK 無 `newBufferWithBytes:...:deallocator:` 變體（僅 NoCopy 版有），故採三參數版。
- 動機：gather 後的行序是「合成」的記憶體佈局，檔案中不存在對應字節區，無法 NoCopy。

### 3.2 `h3_dit_gguf.c` — 偵測 + gather + 綁定
- `gguf_qkv_split_layout()`：以 `model.diffusion_model.adaln_t_table` 存在偵測 FL2VA/Ref2VA checkpoint 血統（split-QKV），與 H3cApp `store->qkv_split` 判據同构（我方再加 env 覆蓋 `H3_GGUF_QKV_LAYOUT=identity|split`）。
- `bind_qkv_interleaved()`：讀原始張量字節 → 按行 gather 成 engine 交錯序 → `bind_copy`。
  - 關鍵性質：iq1_s 以 256 元素 block 行對齊（cols%256==0，實測每行 50 B 自包含），**純行 gather 不改變任何量化 block 的位元組內容**，無需 re-quant，語義等價於 H3cApp 的載入端行搬運。
  - 行映射與 mainline `h3_dit.c:458-461` 逐字同构（見 §1）。
- 綁定迴圈：僅對 `attn.qkv_proj.weight`（主 block 與 token_refiner 均以 strstr 命中）、ndim==2、dims==(HIDDEN,QKV_OUT) 的張點走 gather，其餘張量路徑零改動。

### 3.3 `tests/test_gguf_metal.c` — 新增 n5 `copy_bind_content_identity`
- 真實 model 的 iq1_s 張量：payload 經 `h3_gguf_read_tensor_raw` 讀入 → `bind_copy`；與 mmap `bind` 同 activation 各自 dispatch Metal matmul，輸出**逐位 memcmp 相等** → 證明 copy 綁定與 mmap 綁定內容逐位一致（gather 的正確性由 r06 端到端 tap 數值另證）。NULL payload 必須拒絕。

## 4. 三方源碼逐區比較（用戶指令第 4 點；2026-11-30）

| 區 | H3cApp（`upstream_refs/H3cApp` @6529012a） | sd.cpp（產生我方 GGUF 的轉換器血統） | 我方 h3.c（本輪後狀態） | 判定/動作 |
|---|---|---|---|---|
| GGUF loader | `src/io/h3_gguf.c`：kv 解析＋`comfy.gguf.orig_shape` reshaped 還原＋TE 三種 notation aliasing | 名稱對映為主；無 shape/qkv 變換 | `h3_gguf.c`：kv 解析（自產檔 shape 直存，orig_shape 未處理） | 自產 GGUF 現狀可用；unsloth 外部檔需補 orig_shape+aliasing（掛 R08/R03b） |
| tensor mapping（qkv 行序） | `h3_weights.c` 載入端重排 split→交錯，公式 `head*3*hd+part*hd+d` | **不重排**（行序=checkpoint 分組序） | 主線 `h3_dit.c:443-466` 早有同构 rowmap；**GGUF arm 本輪補 gather（§3.2）** | **本輪修復**（錯誤點即在此） |
| AdaLN | `h3_adaln_curve.c` rank-k curve（k=32、grid 4097），誤差 1e-4 級 | 存原 adaln_t_table（同 contract） | R5a 已採相同 adaln_t_table contract | 一致，無需動作 |
| 時間映射 | 上游原生（正弦 timestep，無翻轉） | 不涉及 | 主線上游原生（R02 四格誤區澄清，GGUF arm 沿用） | 一致 |
| prediction 消耗 | `clean = sample + sigma*velocity`（velocity 原封） | 不涉及 | velocity（沿用主線） | 一致 |
| scheduler | 上游 Euler | 不涉及 | 上游 Euler（GGUF arm 僅 CPU/-metal 開關，語義未變） | 一致 |
| Metal kernel | 一律**解量化→BF16**再 matmul（resident int8 表示或 SSD 逐 block JIT），絕不直接吃 GGUF 量化格式 | 無 Metal | **融合 iq1_s matmul 直接吃量化格式**（唯一 IQ1_S 路線）＋CPU oracle 對照 | 我方獨創路線保留；正確性靠 H3cApp 同法思路的 bit-exact oracle（R04 移植 `h3_quant.c` 當裁判） |

結語：我方既有錯誤**只在 tensor mapping 區**（本輪修復）；其餘六區 contract 與上游一致。IQ1_S 支援是唯一超前處，需 oracle 護欄（下輪 R04）。

## 5. 驗證設計與結果

1. 單元：`h3_gguf_tests` 9/9 PASS（bind 語義回帰，patch 前既有項全過）。【FACT】
2. 單元：n5 copy-bind 逐位一致性 → 待 metal 測試重跑結果（GPU 與 Strata 排隊）。【PENDING】
3. 端到端 `r06_rowmap.sh A`（cell A 語義：t=1-sigma+velocity、CPU sampler、注入 init、最小 GGUF 本機檔、seed42/256×256×25/2 步）：
   - 對照組甲：`taps_mainline`（mainline 注入基線，同 init）
   - 對照組乙：`taps_cell_A_cpu`（patch 前 GGUF arm）
   - **PASS 準則**：GGUF arm 各 tap 對 mainline 的 rel_rmse 回落到量化噪声水位（與 qkv 平面之前 tap 同量級，≪patch 前 block0 即 0.30–1.40 的爆點），且 `*_post_qknorm_rope` cos 從 ≈0 回到 ≥0.9；成片不再純雜訊。
   - 結果：【RUNNING — 結果附於本目錄 run_cell_A.log，完成後以數字回填本節並 push】

## 6. 約束遵行自查

- 未新增任何模型下載；測試一律本機最小 GGUF（4.06 GB IQ1_S pruned）。【FACT】
- Q4_K 已下載件封存未測（SHA256 `dd948e08…` 已核對）。【FACT】
- engine 主線、INT8 ConvRot、schedule/scheduler 零字節改動（patch 只觸及 GGUF-metal arm 三檔 + 測試）。【FACT】
- Strata 8080 未觸碰；run 期間僅共享 GPU（既有約定）。【FACT】
