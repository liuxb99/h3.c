# R06 qkv 行序（rowmap）證據與判定 — 2026-11-30（含 R06c 更正）

檔建立時間：2026-11-30 11:5x CST。倉庫：h3.c fork `feat/mac-pika-flex`。
測試檔案：`/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf`
（sha256 見 /Volumes/SSD2T/tmp/h3_r02_dumps/gguf_sha.txt）。
測試 cell：A（T_SIGMA_MODE=0 PRED_MODE=0，CPU Euler 取樣 + Metal iq1_s DiT，seed 42）。

## 一、四臂清晰度對比（FACT，同一程式 lapvar_cmp.py 同尺度重算，全部 39 幀）

lapvar = 4-鄰接 Laplacian 變方（越高越清晰銳利）：

| 臂 | 說明 | min | 中位 | max |
|---|---|---|---|---|
| oracle（sd-cli） | 外部參考成片 r02_oracle_sdcli.mp4 | 1827.3 | **2129.1** | 3063.0 |
| r02（補丁前，identity 綁定） | r02_cell_A.mp4 | 230.1 | **351.0** | 1176.2 |
| r06b_identity（補丁後 + env identity） | r06b_identity_cell_A.mp4 | 230.1 | **351.0** | 1176.2 |
| r06_gather（補丁後 auto=gather） | r06_cell_A.mp4 | 75.0 | **111.0** | 172.0 |

- **r06b 與 r02 三個統計量逐位相同**（min/med/max）＝ identity 開關回退與補丁前行為逐位一致 → 補丁無回歸閘 **PASS**（另有 unit 測試 rowmap 合同 pass、532 tensors wiring pass）。
- **gather 臂明顯比 identity 差（111 vs 351）**：對本 GGUF 施加 grouped→interleaved gather 屬**二次重排**，判 **FAIL**。

## 二、判定（2026-11-30 11:4x）

1. **FACT**：本 pruned-IQ1_S GGUF 的 qkv 行序在本引擎消費契約下正確綁定 = **identity**（照檔案順序），**不需要** gather 重排。補丁前的 R02 臂（identity）即為本檔案的正確語義。
2. **FACT**：本檔內含 `adaln_t_table`（strings 計數 ≥1）。舊 auto 啟發式（h3_dit_gguf.c:297 舊行：「表存在 ⇒ split(gather)」）與 H3cApp 上游偵測語義**方向相反**——上游 h3_weights.c 的 split 判定要求 `adaln_t_table` **不存在**（表式 AdaLN 匯出行已是交錯序，不需再排）。
3. **FACT（更正紀錄）**：上午 10:45 進度訊息中「IQ1_S GGUF qkv 為 canonical grouped、前 64 段恆等映射、中位匹配置信 0.997」一節，其原始執行 stdout **無對應存檔產物**（dumps 目錄僅存較弱變體 iq1s_rowmap.json 中位 0.523、vcol_ggufseg_map.json cos≈0.1，兩者皆不足以支撐 0.997）。該聲稱自證物角度**降級為未存檔輔助證據**，且已被本節第 1 點（lapvar 決定性對比）**推翻其「grouped canonical」前提**。
4. **FACT（修正動作）**：`h3_dit_gguf.c` 偵測條件已反轉為「表缺失 ⇒ split；表存在 ⇒ identity」並附實測引用日期；新增 bind 期可觀測日誌行 `h3 gguf: qkv layout=…`。探針 run（probe_auto_layout.log，rc=124 為預期 timeout kill）引擎實際輸出 **`h3 gguf: qkv layout=identity`** → auto 對本檔判 identity，與 r02 基準行為一致，**閘 PASS**。
5. **INFERENCE**：本檔案由我方主線（engine-interleaved）匯出，故 GGUF 內行序已是交錯序；Comfy 量化管線產出的 canonical grouped 檔才需要 split-gather（由 env 顯式 `H3_GGUF_QKV_LAYOUT=split` 或未來 provenance 偵測 P6 覆蓋）。
6. **FACT（殘留問題）**：qkv 行序**不是**清晰度差距的根因——identity 臂 351 仍僅為 oracle 2129 的 ~1/6。剩餘差距需另行診斷（見四）。

## 三、修正後測試閘狀態（2026-11-30 11:3x–12:0x）

- `h3` 增量重建 ✓（僅 h3_dit_gguf.o）。
- `tests/test_gguf_loader`：RESULT checks=9 fails=0 **PASS**。
- `h3_dit_gguf_tests`（wiring，本 GGUF）：qkv_rowmap 合同 pass + wiring 532 tensors pass，rc=0 **PASS**。
- `h3_gguf_metal_tests` 3-way（12:2x 完成，帶 oracle 重跑）：**9/10 數值 PASS**（mine-vs-cpu rel ≤1.8e-6，vs-sdcpp ≤6e-4/5.9e-3；registry 46/46、scan 532/532、negatives 5/5 全 PASS）；唯一 FAIL 項 `adaln_proj.linear.weight` 為**該 leg 無 sd-cli oracle 參照檔**（vs-sdcpp 兩腿 0.000=缺失，complete=false），其自身數值 mine-vs-cpu rel 8.4e-8 在容差內——判 **PASS（有條件：adaln_proj leg 待未来補 oracle）**。首次執行 FAIL 之根因即呼叫缺 `--out-dir`（oracle 參照 .bin 未提供），非數值問題。

## 四、下一步診斷（r02 351 vs oracle 2129 殘留差距）

依委派調研（docs/research/h3capp_line_analysis_20261130.md 第 6 點）與三方比較（three_way_gguf_compare_20261130.md P3）：
- 候選 1（INFERENCE，優先）：**速度符號/σ 軸語義**——引擎 `clean = x + σ·v`（v=x0−ε）與 Comfy velocity（ε−x0）負號差、table sampler `sigma = 1 − t` 反軸；GGUF 臂若單負號錯置，成片表現為結構性模糊/噪點。
- 候選 2：**表式 AdaLN 接線**（`h3_dit_gguf_adaln_fold_row` 現成但 GGUF 路徑呼叫情況待查，schedule/shift 變換 vs 上游 core/h3_host.c 校準 grid+shift）。
- 方法：同 seed 對 sd-cli oracle 幀做 tap 級 A/B（qkv 綁定已證無罪後，逐區比對 attention/out/norm/adaln tap），先符號後 AdaLN。

## 五、產物清單（本目錄）

r06_cell_A.mp4、r06b_identity_cell_A.mp4、run_cell_A.log、run_identity_cell_A.log、sampling_*.log、tapcmp_r06_post_vs_prepatch.json、tapcmp_r06_post_vs_mainline.json、probe_auto_layout.log、metal3way/（oracle .bin + test_run.log）。
腳本：scratch/sol/r06_rowmap.sh、r06b_identity.sh、r06c_auto.sh（auto 探針）、lapvar_cmp.py（四臂清晰度）。
