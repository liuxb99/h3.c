# 三方源碼級對照：H3cApp × sd.cpp × 我方 h3.c（GGUF/IQ1_S 鏈路）

- 日期時間：2026-11-30（CST，UTC+08:00）
- 方法：純唯讀源碼比對 + GGUF header 直接解析；未 build、未改任何既有檔。
- 標記規則：**FACT** = 直接讀碼/讀檔驗證；**INFERENCE** = 由 FACT 推導、未經執行驗證。

## 倉庫與基準

| 倉庫 | 路徑 | HEAD commit |
|---|---|---|
| A) H3cApp（成熟參考，MIT） | `/Users/cyliu99/AI/h3c_mac_20261125/upstream_refs/H3cApp` | `6529012a1c6992caf191c8150e315d5632563cc3` |
| B) sd.cpp（我方 GGUF 產生端） | `/Users/cyliu99/tools/stable-diffusion.cpp` | `e239e4b0fd3de49834cec67031a44796ca465abc` |
| C) 我方 h3.c | `/Users/cyliu99/AI/h3c_mac_20261125/h3c` | `2cadf7f5d52d1d683dd286a29b2f07753d491fa4` |

被測 GGUF（**FACT**，直接解析 header）：
`/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf`，4,062,866,976 B，532 個 tensor，**KV metadata 筆數 = 0**（無 `general.architecture`、無 `__metadata__`），預設 alignment 32。
- dtype 計數（實測 Counter）：IQ1_S(19)=208（qkv/out/fc1/fc2 各 52）、BF16(30)=212、F16(1)=102、F32(0)=10；iq1_s packed 合計 3,913,728,000 B = 3.645 GiB。qkv_proj.weight 共 52 顆（50 DiT + 2 refiner）。
- 型錄：50×DiT block（每 block 8 顆：qkv/out/fc1/fc2=IQ1_S，norm1/norm2/q_norm/k_norm=BF16(30)，adaln_proj.linear.weight/bias=F16）、token_refiner×2（各 8 顆、無 adaln）、patch/final/rope=F32、condition_proj=BF16。線性层 bias 全缺（折入激活）。
- 檔案尾端算術核對：`video_patch_proj.weight` off 4,060,757,088 + 96×5376×4 = 4,062,806,528 → 對齊 32 → 4,062,866,976 = 實際檔徑，**完全吻合**。**FACT**
- 注意：先前 R5a 證據檔記「5756 tensors」是另一顆 sd.cpp 基線檔（`docs/evidence/sdcpp_iq1s_baseline_20261128/`），非本檔；勿混用。**FACT**

ggml 型別對照（sd.cpp fork 編號，**FACT**：`ggml/include/ggml.h` 行 409 `GGML_TYPE_IQ1_S = 19`；我方 `h3_gguf.c` traits 表行 41 `{19, 256, 50, "iq1_s"}` 一致）：
- 我方與檔案都採 sd.cpp fork 編號（q8_1=9、bf16=30…）。上游 llama.cpp 系（H3cApp 讀者若沿用其編號）bf16 是 34 而不是 30——跨方言讀同一顆檔案時「同號不同型」是潛在錯讀面。**FACT（編號差異）/ INFERENCE（對 H3cApp 實際影響，因 H3cApp 根本不認 iq 系）**

---

## 區 1：GGUF loader

| 行為面 | H3cApp `src/io/h3_gguf.c` (733 行) | sd.cpp（ggml fork gguf reader） | 我方 `h3_gguf.c` (697 行) |
|---|---|---|---|
| 必需 metadata | 要求 `general.architecture`（行 534） | 依賴 ggml 元資料推模型 | 不要求任何 KV；n_kv=0 照收 **FACT** |
| ggml 型別語義 | 自家 quant 體系（無 GGML iq 系：全倉 `iq1_s/IQ1_S` 0 命中 **FACT**） | 原生 ggml（IQ1_S=19 等） | fork 編號 traits 表 + `h3_ggml_row_bytes`（`h3_gguf_metal.m:234-251` 以 `nbytes==row_size` 驗收）**FACT** |
| 對齊 | 標準 alignment 邏輯 | 標準 | `general.alignment` 讀取+2 的冪驗證（行 514-533）**FACT** |
| 用途 | GGUF 當 safetensors 的替代輸入（bf16/Q4/Q8 等解到 BF16） | 直接 ggml 融合 matmul | 綁 GGUF packed 位元組零複製進 Metal |

**我方錯誤/缺失**：
1. 檔案 KV=0 使 provenance（來源工具、qkv 行序、shift）完全不可偵測；我方亦無任何 env/旁路可宣告行序（H3cApp 有 `H3_QKV_LAYOUT`，見區 3）。**FACT**
2. 無 comfy_quant/int8 分支於 GGUF arm——本檔確無 comfy_quant tensor（532 顆掃描無 `.comfy_quant` 後綴，**FACT**），故此缺失對本檔無害，僅限未來 ComfyUI int8-GGUF 輸入才成立。

**移植建議**：
| 項目 | 我方目標 | 來源 | 預估行數 | 風險 |
|---|---|---|---|---|
| 1a. 在 `h3_dit_gguf.c` scan 增加 provenance 旗標（`H3_QKV_LAYOUT` env + 未來 KV 讀取） | `h3_dit_gguf.c::h3_dit_gguf_scan` | `h3_weights.c:172-185`（detect+env 覆蓋） | +25~40 | 低 |
| 1b.（選做）對 n_kv=0 檔印出「無 metadata」警告 | `h3_gguf.c::h3_gguf_read` | — | +5 | 低 |

---

## 區 2：tensor mapping / 命名對映 / orig_shape

| 行為面 | H3cApp | sd.cpp | 我方 |
|---|---|---|---|
| DiT 名稱 | 引擎直接以發佈版命名索求；別名表只覆蓋 `model.language_model.`/`model.visual.` 前綴（`h3_weights.c:286-345, 362-398`）**FACT** | 直接吃 `blocks.N.*`、`adaln_t_table` 原生名（`minimax_h3.hpp:87,96`）**FACT** | 去 `model.diffusion_model.` 前後綴直映（`h3_dit_gguf.c:17, 51-90`）**FACT** |
| orig_shape 記錄 | 讀取時解到引擎 dtype，不保留 ggml 形狀語義 | ggml ne 原樣（ne0=內圈=in_features） | registry 以「engine order (rows×cols)」記錄：qkv 列 21504×5376 對檔案 ne[5376,21504]（列=輸出行）**FACT** |
| 對照表 | HF↔llama.cpp/clip 名稱翻譯表完整 | 無翻譯（原生） | 無翻譯（原生） |

**我方錯誤/缺失**：本區三方語義等價（ne0=5376 內圈 → 每檔案列=一個輸出列，行粒度的任何操作都是單列連續區）。無命名錯誤。**FACT**
- 但 registry 宣告 `QKV_OUT 21504 /* q|k|v rows */`（`h3_dit_gguf.c:24`）把「檔案行列順序」当成已知——實際行序是 provenance 屬性，檔案本身未聲明（KV=0）。這是假設而非事實。**FACT（宣告存在）/ 判定見區 3**

---

## 區 3：QKV 行序（核心問題）

三方對「qkv_proj.weight 輸出列順序」的假設：

| 方 | 假設的檔案行序 | 證據 |
|---|---|---|
| 官方 checkpoint / 多數參照（H3cApp 註解、我方 int8 路徑註解） | **交錯**（每 head 384 列 q,k,v 相鄰） | `H3cApp/src/gpu/h3_shaders_core.metal:247`「official checkpoint layout」FACT |
| H3cApp 執行期消费 | 交錯 | `h3_shaders_core.metal:257-264`（interleaved row_map）FACT |
| H3cApp 偵測「量化再發佈檔」= split 並自動重排 | split（偵測條件 `adaln_t_table && (gguf||comfy_quant) && video_patch_proj` → `store->qkv_split=1`；`H3_QKV_LAYOUT` 可覆寫） | `h3_weights.c:172-185` FACT |
| sd.cpp 推理端（吃本檔） | **split（q\|k\|v 三段），不重排** | `minimax_h3.hpp:210,232-234`（view_4d 以 `index*heads*head_dim*nb0` 取段）FACT |
| 我方主線 int8-convrot 路徑 | 檔案 split → 建 dst→file rowmap 給 GPU | `h3_dit.c:443-466` FACT |
| 我方主線執行期 split | `grouped=1` 讀 fused 輸出 | `h3_shaders.metal:3799-3822`、`h3_dit.c:1130` FACT |
| 我方 GGUF arm | 預設檔案**已是交錯**（照 bind 直吃，無 rowmap/reorder；`h3_gguf_metal.m` 綁定期無任何 reorder 呼叫） | `h3_dit_gguf.c:58-61`、`h3_gguf_metal.m:234-253` FACT |

**結論（判定）**：本檔由我方鏈路（sd.cpp 衍生工具）產出，而 sd.cpp 推理解讀器視其為 **split**；我方 GGUF arm 的 matmul 輸出列序（engine rows）必須是**交錯**才能餵 `grouped=1` 的下游（主線 contract，`h3_dit.c:443-446` 白紙黑字：「the engine (and the original checkpoint) use per-head interleaved rows」）。因此 bind 時**必須套 split→交錯 rowmap**；我方 GGUF arm 缺了這一層 = 雜訊根因。**INFERENCE（根因判定；由 FACT 鏈推導，待 G1 實測封板）**

- 注意：H3cApp 對「同格式檔」採 split 假設（其偵測式對 gguf 恆真）；sd.cpp 採交錯？——否：sd.cpp 交錯的是**官方原生檔**，它吃这颗 pruned-GGUF 時按 split 解（其 provenance 假設＝unsloth/ComfyUI 匯出保持 HF 三段行序）。兩方對**此檔**的預設相反，終裁決只能靠內容探測（G1）。

### 特別驗證：IQ1_S 打包結構是否允許「純行搬移、無需 repack」？

`block_iq1_s`（sd.cpp `ggml/src/ggml-common.h:425-430`，**FACT**；我方 `h3_shaders_iq1s.metal:31-40` 同構且註明 bit-exact twin）：

| 欄位 | 位元組 | 內容 |
|---|---|---|
| `ggml_half d` | 2 | 區段尺度（block 級） |
| `uint8_t qs[32]` | 32 | 每 8 元组 1 位元符號圖（QK_K/8） |
| `uint16_t qh[8]` | 16 | 高位索引補丁（QK_K/16） |
| 合計 | **50 B / 256 元素** | 1.5625 bpw；block 完全自含（尺度、符號、碼字全在 block 內） |

GGUF 檔案中 qkv tensor 實測（**FACT**）：
- `blocks.1.attn.qkv_proj.weight`：ne `[5376, 21504]`（ggml column-major：ne0=5376=輸入/內圈）、dtype 19、off 87,039,008；元素 115,605,504 = 256×451,584 blocks，packed 22,579,200 B，與下一 tensor offset 差恰為 22,579,200（%32==0）。
- 每輸出列 = 5376 元素 = **21 個整 block = 1050 B 連續**；5376 % 256 == 0 → **列不跨界、block 不跨列**。
- 因此：行重排 = 以 1050 B（21-block）為單位的連續 run 置換，**純行搬移即可、無需 repack**；且 kernel 以「列起始 block 索引 ×50 B」定址，列起點永远是整 block 邊界（1050 B % 50 == 0）。H3cApp 對自家 dequant 明言同一性質：「reorder only moves where the block starts」（`h3_shaders_blocks.metal:2012`）**FACT**。
- 成本：qkv 全檔 52 顆（含 refiner）× 22,579,200 B ≈ **1.12 GiB**（檔案的 29%），一次性 bind 期 gather 可行。**FACT（位元組算術）**

移植兩方案（擇一，推薦 A）：
- **A. 執行期 rowmap間接**：`h3_shaders_iq1s.metal` kernel 增 `constant device uint32 *rowmap` buffer，輸出列 j 讀 `rowmap[j]*21` 為 block base；綁定期建 map（u32 21504 項 = 84 KB/tensor，全檔 3.2 MB）。來源公式可直接搬我方主線 `h3_dit.c:459-463`（`map[row] = ((head%3)*heads_per_component + head/3)*128 + row%128`）與 H3cApp `h3_shaders_blocks.metal:1956-1970`。
- **B. bind 期預重排**：`h3_gguf_metal.m` 綁定期把 qkv entry 以列 run 抄進 permuted MTLBuffer（多 1.14 GiB 常駐；記憶體閘門風險，見 MEMORY 記「Mac 統一記憶體閘門」慣例——需 /admit 級評估）。

### 我方錯誤/缺失清單（區 3）
1. GGUF arm 無任何 qkv rowmap/reorder 路徑（`h3_dit_gguf.c`、`h3_gguf_metal.m` 全無 reorder；grep 無命中）**FACT**
2. 無 `H3_QKV_LAYOUT` 式開關與偵測（區 1a）**FACT**
3. CPU 對照路徑 `h3_dit_gguf_expand_f32` 也不重排 → oracle/probe 與 GPU 同錯，無法互偵 **FACT**

### 移植建議（區 3）
| 項目 | 我方目標檔案/函數 | 來源檔案/行號 | 預估行數 | 風險 |
|---|---|---|---|---|
| 3a. iq1_s kernel rowmap 引數（方案 A） | `h3_shaders_iq1s.metal::kernel_h3_mm_gguf_iq1_s_f32`、`h3_gguf_metal.m`（綁定/派發時附 rowmap buffer，僅 qkv 條目） | 公式：我方 `h3_dit.c:443-466`；結構概念：`H3cApp/src/gpu/h3_shaders_blocks.metal:1956-2015`、`h3_shaders_core.metal:247-264` | kernel +10~15、.m +40~70 | 中（須全 kernel 變體同步；R0 對拍必須帶 flag=identity 先行） |
| 3b. CPU 對照同構重排（identity/split 兩態） | `h3_dit_gguf.c::h3_dit_gguf_expand_f32`（對 qkv 條目套同一 map） | 同 3a 公式 | +20~30 | 低 |
| 3c. 偵測+env 覆寫（預設改 split→交錯） | `h3_dit_gguf.c` scan（新增 `qkv_split` 旗標進 registry entry） | `H3cApp/src/io/h3_weights.c:172-185` | +25~40 | 低 |
| 3d.（選做，fc1 gate/up 同步探測） | 同 3a/3c 機制套 `mlp.fc1`（若探測顯示交錯对，現 kernel 為 halves 語義 `h3_shaders.metal:465-476`） | `H3cApp/src/gpu/h3_shaders_core.metal:247-264`（interleaved 參數化） | +30~60 | 中 |

---

## 區 4：AdaLN（curve / dense）

| 行為面 | H3cApp `h3_adaln_curve.c` (673 行) | sd.cpp `minimax_h3.hpp` | 我方 |
|---|---|---|---|
| 表語義 | `adaln_t_table [grid,k]`＝曲線座標（W'=W*V 已摺在權重行上），逐 t lerp（`h3_adaln_curve_lerp` 行 237-249；座標 API 行 251-256）**FACT** | 同語義：t 索引进 lower/upper 整數 + fraction，`ggml_get_rows` 取行後與 [rows,8] 基乘加（`minimax_h3.hpp:1076-1079` 座標索引）**FACT** | `h3_dit_gguf_adaln_fold_row`（行 420-460）＝ lerp×[rows,8]+bias → bf16 單行，語義與両者一致（R5a taps 對拍 bit-identical，`docs/evidence/r5a_adaln_taps_20261128/LOG.txt`）**FACT** |
| schedule 接線 | `h3_dit_setup.c:1641-1673` curve→schedule_precompute_curve | 執行期 graph 內做 | **主線 h3_dit_schedule.c 只走 dense 契約**：強要 `time_embedder.proj_in/out`（行 202-210）與 `blocks.N.adaln_proj.linear.weight` as **2688 列**（行 297-322，H3_DIT_TIME_DIM=2688，h3_dit_schedule.h:13）**FACT** |
| GGUF arm 對 adaln 的實際消費 | — | — | `h3_dit_gguf.h` 註解宣稱 per-step fold，但 `h3_dit_gguf_adaln_fold_row` 於 `h3_dit.c/h3_weights.c/h3_dit_schedule.c` **零呼叫**（僅 test 引用）**FACT**；且 fallback 寬化對 adaln 條目必失敗：引擎要 2D 96768×2688、GGUF registry 是 96768×8 → shape mismatch hard fail（`h3_weights.c:54-61` + `h3_dit_schedule.c:302-304`）**FACT** |

**我方錯誤/缺失**：GGUF-only checkpoint（本檔無 time_embedder）**根本跑不到 forward**：schedule builder 在缺 time_embedder 時直接 fail（h3_dit.c:290 鏈）。R5c「表化 AdaLN 接線」未完成——fold_row 實作與測試都在，缺的是 schedule 分支。

**移植建議**：
| 項目 | 我方目標 | 來源 | 預估行數 | 風險 |
|---|---|---|---|---|
| 4a. schedule 表化分支：偵測 registry 含 `adaln_t_table` → 逐 block 以 `h3_dit_gguf_adaln_fold_row`（每唯一 t 一次）產 [time_rows, 96768/10752] bf16 上傳，餵現有 `h3_gpu_adaln_bf16(...,modulation,...)`（`h3_dit.c:2953-2958` 形狀恰配）**FACT 對照** | `h3_dit_schedule.c::builder`（新增 table-mode 分支）、`h3_dit.c` 傳 gguf 句柄入 schedule | 我方自有 `h3_dit_gguf.c:420-460`；語義參照 `H3cApp h3_adaln_curve.c:237-256`、`sd.cpp minimax_h3.hpp:1075-1099` | +40~70（schedule）+15~25（dit 接線） | 中（記憶體：32 步 ×96768×2B×51 block ≈ 2.4 GiB 常駐 → 需 /admit 評估；可改逐 block 現摺不常駐） |
| 4b. fold 快取鍵（同 t 複用，避免每 block 重算 8 列內積×96768） | 同上 builder | 概念：H3cApp schedule 以唯一 timestep 去重駐留 | +10~20 | 低 |

---

## 區 5：時間映射 + prediction + Euler scheduler

| 行為面 | H3cApp `h3_dit_schedule.c` (1151 行) | sd.cpp | 我方 |
|---|---|---|---|
| 時間座標 | `video_time = 1.0 - sigmas[step]`、audio=shift（文件頭註解） | `sigma_v=clamp(ts/1000,1e-6,1); t_v=1-sigma_v; sigma_a=time_shift(sigma_v,shift_v,shift_a); audio_scale=shift_v/shift_a`（`minimax_h3.hpp:1041-1045`）**FACT** | 同式（主線 `h3_dit_schedule.c`：video_time=1−σv、音軌 shift）**FACT** |
| 曲線 t 軸 | 曲線表以 1−σ 域建（座標 API 餵 times） | `position=clamp(t,0,1)*(grid-1)`、lower=min(floor,grid-2)、frac=position-index（`minimax_h3.hpp:1076-1079`，與我方 `verify_adaln_taps.py` 契約一致）**FACT** | 同式（fold_row 內 clamp+lerp；R5a 對 sd.cpp 純量實作 bit-identical）**FACT** |
| prediction/步進 | 引擎內 Euler（flow prediction） | 模型回 prediction，Euler 迴圈在 `src/runtime/denoiser.hpp` 系列（檔案存在實證；步進式未逐行核）**FACT（存在）/INFERENCE（式同）** | 主線 Euler flow-pred 已 tap 對照（R0 系列證據） |

**我方錯誤/缺失**：時間映射本身**無誤**——三方式相同；GGUF arm 沿用主線 schedule，問題只在區 4 的餵養中斷。**INFERENCE（基於式同 + 接線 FACT）**

**移植建議**：無獨立項（隨 4a 完成即通）；建議驗證閘 G2 一併核 schedule 輸出。

---

## 區 6：Metal kernel 路徑

| 面 | H3cApp | sd.cpp | 我方 GGUF arm |
|---|---|---|---|
| 策略 | 載入/解量時 dequant→BF16 常駐（bf16 matmul 家族；Q4/Q8/QK… dequant 家族，qkv 條目 dequant 同期重排 `h3_shaders_blocks.metal:1948-2024`）**FACT** | ggml 融合 dequant×matmul（`ggml-metal/kernels/mul_mv.metal`，iq1_s 變體 N_R0=4/N_SG=2/ntx=32）**FACT（轉錄）** | 融合 iq1_s matmul 直吃 GGUF packed（`h3_shaders_iq1s.metal` 標頭註明 kernel_mul_mv_iq1_s 移植，碼字表 byte-for-byte @e239e4b）**FACT** |
| 數值 | BF16 常駐、f32 累加（自家 dequant 參考在 `h3_quant.c`） | f32 累加融合 | 同 sd.cpp 語義「verbatim, do not simplify」**FACT** |
| 精度代價 | dequant 先落地 bf16（一次捨入） | 融合、activations 捨入點少 | 融合 + activations bf16 化（`h3_dit.c:2849-2851` stage 轉 bf16）**FACT** |

**我方錯誤/缺失**：路徑架構正確（比 H3cApp 更省記憶體）；缺的是 3a 的 rowmap 與 4a 的 adaln 餵養——非 kernel 數學問題。**INFERENCE**
（附：H3cApp 無 iq1_s 等價物——其 GGUF 支援到自家 bf16/Q 系 dequant，我方 IQ1_S 鏈路是獨有優勢。**FACT**）

**移植建議**：見 3a（唯一 kernel 級改動）；無需移植 H3cApp dequant 家族。

---

## 區 7：INT8 ConvRot

| 面 | H3cApp | sd.cpp | 我方 |
|---|---|---|---|
| 來源 | safetensors int8_tensorwise + `.comfy_quant` JSON sidecar（`convrot:true, groupsize 256/64`）**FACT**（`h3_weights.c:681-688`） | 有自己的 int8 Linear 路徑（`minimax_h3.hpp` 內 INT32 累加註解 行 152）**FACT（存在）** | 主線同格式處理：`h3_weights.c:307-374` 解析 sidecar；`h3_dit.c:438-470` CPU/GPU Hadamard 還原 + qkv rowmap 給 dequant kernel **FACT** |
| 還原位置 | CPU 載入期 + SSD streaming GPU 端 `h3_gpu_comfy_int8_expand` 同算式（`h3_weights.c:687-688`）**FACT** | ggml 融合 int8 matmul（不還原） | 兩模式並存（int8 cache 建 + 直接還原） |
| 本檔適用性 | 不適用（本檔無 comfy_quant）**FACT** | 適用 int8 檔非本檔 | GGUF arm 無 int8 分支 = 對本檔無害 **FACT** |

**我方缺失**：int8-convrot 與 GGUF arm 兩世界未打通（若日後出現 int8 payload 的 GGUF）。屬未來項。
**移植建議**：如需 int8-GGUF 支援，移植 H3cApp `src/io/h3_quant.h:65-78`（ConvRot 算式參考）+ `h3_gpu_conv/h3_gpu_comfy_int8_expand` 概念至我方 `h3_weights.c:470+`（已有 Hadamard 構造，先做算式對拍測試）；預估 +80~150 行；風險中。**INFERENCE（優先序低）**

---

## 結論：最小修改移植清單（依優先序）

| # | 項目 | 目標（檔案/函數） | 預估 | 驗證閘 |
|---|---|---|---|---|
| P1 | **3a iq1_s Metal rowmap**（split→交錯，預設開） | `h3_shaders_iq1s.metal`、`h3_gguf_metal.m` | +50~85 行 | **G1**：先跑內容探測——`scripts/r5b_block0_forward.cpp` 對比 `h3_dit_gguf_expand_f32` 輸出行 {head,part,d}→file 行 vs 檔案行 vs R0 參考 q/k/v 能量（q_norm/k_norm 後 RMS）；探測定 layout 後開 flag。閘：identity flag 下對拍輸出必須與現行 bit-identical（無回歸），split flag 下 qkv 條目與 sd.cpp `ggml_get_rows` 抽段參考 rel-L2 < 1e-3 |
| P2 | **3b CPU 對照同構重排**（oracle 端同步） | `h3_dit_gguf.c::expand_f32` | +20~30 行 | 與 P1 同 G1；另 `tests/test_dit_gguf_wiring.c` 加 split/interleaved 雙態 case |
| P3 | **4a 表化 AdaLN 接 schedule**（GGUF-only 檔可 forward） | `h3_dit_schedule.c` 新 table-mode、`h3_dit.c` 傳句柄 | +55~95 行 | **G2**：`adaln_t_table` 直讀+lerp tap（既有 `scripts/verify_adaln_taps.py` t1）必須 PASS；逐 block mod 表 vs `h3_dit_gguf_adaln_fold_row` 逐行 bit-identical（既有 test_dit_gguf_wiring 延伸）；記憶體經 /admit 閘 |
| P4 | **3c layout 偵測/`H3_QKV_LAYOUT` 覆寫** | `h3_dit_gguf.c` scan | +25~40 行 | **G3**：env=split/interleaved/auto 三態輸出哈希可重現；auto 態記錄採用理由 |
| P5 | **3d fc1 gate/up 探測**（選做） | 同 3a/3c 機制 | +30~60 行 | **G4**：fc1 行探測 vs swiglu halves 語義（`h3_shaders.metal:465-476`）；探測不符才落地 |
| P6 | **1a metadata/provenance 記錄**（防呆） | `h3_gguf.c`/`h3_dit_gguf.c` scan 印警告、寫 sidecar JSON | +15~25 行 | **G5**：重跑 `tests/test_gguf_loader.c` 全綠；n_kv=0 警告出現 |
| P7 | （远期）int8-GGUF/ConvRot 支援或 H3cApp `language_model/visual` 別名表（僅當接入 LLM/clip GGUF） | 見區 1/7 | +80~150 | G6：對應元件端對拍 |

端到端閘 **G7**（全部落地後）：本檔 8 步低解析度生成，與主線 int8-convrot 同 prompt 對照——雜訊消失、結構一致；subtap（`H3_REFINE_SUBTAP`）逐層能量曲線無階梯式畸變。

### 我方錯誤總覽（判定的根因鏈）
1. **GGUF arm 無 qkv rowmap**（區 3 #1）：檔案行序（provenance=split，sd.cpp 語義）≠ 引擎交錯 contract；`h3_dit.c:443-446` 註解與 H3cApp 偵測式互證「此類 pruned 檔為 split」→ 直接綁定即 head/組件錯配 → 注意力錯配 = 雜訊。**INFERENCE（根因），FACT（缺重排本身）**
2. **表化 AdaLN 未接線**（區 4）：GGUF-only 檔在現行主線連 schedule 都建不起（time_embedder 硬需求 + adaln 2688 列契約），R5c 缺口。
3. 檔案無 metadata → layout/shift 不可偵測，需 env/sidecar 顯式宣告（區 1）。
4. 區 5/6/7 無獨立移植需求：時間映射三方一致；融合 iq1_s kernel 數學verbatim 移植自 sd.cpp @e239e4b 已對拍；convrot 與本檔無交集。

*本文檔為唯一寫入產出；未改動任何既有檔案、未 commit、未 build。*
