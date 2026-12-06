# R02/R05 品質根因突破 — TE 64 層缺少 final RMSNorm（2026-12-06）

## 根因鏈（每一環皆有源碼/數值證據）

1. **sd.cpp 語義（oracle 端，FACT）**：`src/model/te/llm.hpp:425-431`
   ```cpp
   if (arch == LLMArch::QWEN3_VL && (num_layers == 50 || num_layers == 64)
       && hidden_size == 5120) {
       num_heads = 64;
       if (num_layers == 50) config.final_norm = false;   // 50 層 H3 配套 TE 才免 final norm
   }
   ```
   且 `forward_embeds` 末段 `normed_x = norm->forward(ctx, x)`（llm.hpp:2091）。
   → sd.cpp 對 64 層 Qwen3-VL **施加** `model.norm`；只有 50 層 H3 修剪版才跳過。
2. **h3c 引擎（FACT）**：`h3_text_encoder.c` 的層迴圈結束後直接
   `h3_gpu_tensor_read_bf16(hidden, …)` 讀**原始殘差**，從未載入/施加
   `model.language_model.norm.weight`（該張量實際存在：native shard 14 掃描確認；
   GGUF adapter h3_te_gguf.c:87 早已把 `output_norm.weight` 映射到同一名稱——載入進 store 但零消費）。
3. **為何以前「看起來對」**：引擎原版 TEXT_LAYERS=50（H3cApp 藍圖），50 層語義本來就不加 norm，
   與 sd.cpp 的 50 層分支一致。R06 把 TE 擴到 64 層時**只搬了層數、沒搬 norm 語義**。
4. **數值證據（cond 檔量級，FACT）**：
   | cond | absmean | absmax |
   |---|---|---|
   | 修復前 native 64L（English） | 18.64 | 1152 |
   | 修復前 GGUF q5 64L（Chinese, r06 Q5 FULL） | 15.97 | 187 |
   | **修復後 GGUF q5 64L（English）** | **1.37** | **57.7** |
   修復後量級 = RMS≈1 × norm 權重，與 sd.cpp normed hidden 一致。
5. **品質階梯與根因完全吻合（FACT）**：oracle(64L normed) lapvar 2129 ≫
   舊 cell A(50L un-normed，殘差累積較少) 351 ≫ 本輪 64L un-normed（殘差更多） 51–216。
   「層數越多反而越糊」這一反直覫現象即為本根因的直接指紋。

## 修復（lead commit，外科式）

`h3_text_encoder.c`：層迴圈後載入 `model.language_model.norm.weight`
（TEXT_HIDDEN 1D）、`h3_gpu_rms_norm_bf16(norm ← hidden, final_norm)`、改讀 norm 輸出；
`TEXT_DEFERRED_WEIGHTS` 705→706（embedding + final norm）。
兩條 TE 路徑（native store 與 GGUF adapter）同名供給，一次修復兩路。

## 附帶發現（本輪其他根因，均已有 commit）

- `h3_cond_io.c`：cond 重播/傾印路徑重哈希 66.7GB TE 目錄（兩處）→ `H3_R17_IDENTITY=off`
  （既有）+ 新 `H3_COND_MANIFEST_HASH=off`（對稱、fail-closed 保持）。
- cond loader 要求 `negative_prompt` 非空 vs writer 明文「空=無」→ reader 修正。
- （歷史，已由 R08 定案）256×256 rope 0.5 縮放：本輪 448×256 跑 1.0，與 oracle 同語義。

## 待驗證（進行中）

- F-fixed（native 路徑、256×256×2步、seed42、English）→ 與 51–159 對比；
- 448×256×22f 六步 knots 合約跑（修復後 cond）→ 對比 7–47 糊圖；
- 修復後 cond 需重新傾印（r06 舊 cond 檔為 un-normed 值，重播時不會被本修復追溯改正）。
