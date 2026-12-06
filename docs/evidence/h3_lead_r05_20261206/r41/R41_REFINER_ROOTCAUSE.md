# R41 — 品質根因閉環（進行中）：token_refiner QKV 切分錯誤（已修）

Date: 2026-12-06 下午. Branch lead_r40（commit d77ba5b）。

## 變因控制設計（R41 規格）

- 模型：IQ1_S GGUF（兩側同一檔案，sha 76f1d0bc…）。
- Prompt：英文橋（兩側同串）。
- 幾何/seed/步數：256×256、frames 25→39f、steps 2、seed 42、默認 sigma grid（= r02 oracle 契約）。
- **Cond 完全匹配**：sd.cpp 增設 `raw_text` 捕捉 tap（pre-refiner TE context，
  capture-only 不改數學），把 oracle 的 raw_text（5120×22 f32）轉成 H3C1 .cond
  （`rawtext_to_cond.py`，f32→bf16 RNE），引擎以 --cond-file 重播
  → **引擎消費的 cond vs oracle raw_text：cos=1.000000**（殘差=bf16 捨入）。
- 這使 refiner 成為第一個可做「無 x0、無 cond 混淆」對拍的級別。

## 發現鏈（每步證據在案）

1. 引擎自身 refined cond vs oracle `refined_text`：**cos 0.2918**（巨大分歧）。
2. numpy 重放 sd.cpp refiner 語義（同 GGUF 權重、從引擎 e1_after_cond 起）：
   - kv_scale=1/128 假設：cos 0.914（否決）
   - **kv_scale=1/√128：cos 0.999279** → 引擎的 attention scale 本來就對；
     分歧不在 scale，在實現本身。
3. 對引擎 subtaps 逐級比對：norm1 cos 0.99999 ✓、**qkv 投影 cos 0.99999 ✓**、
   **q 切分 cos 0.0199 ★、v 切分 cos 0.0146 ★**（norm 全同 → 純排列錯位）。
   → `run_refiner_block` 用了 **grouped（per-head 交錯）切分器**
   （主 DiT 慣例，h3_gpu_grouped_qkv_rope_bf16, grouped=1），
   而 refiner 的融合 qkv 張量是 **plain-thirds [q|k|v]**（sd.cpp view(0/1/2) 佈局）。
4. **修復**：改調 `h3_gpu_qkv_rope_bf16`（grouped=0；head-rmsnorm 保留；rope_half=0
   維持無旋轉）。重建後引擎 refined cond vs oracle：**cos 0.999179（原 0.2918）**。

## 修復後下游現況

- 端到端 256×256×2步×seed42×39f：lapvar 65–237（修復前同配置 65–245）——條件正確
  但視覺仍未達 oracle（2129）；vision QC：「顆粒紋理、無可辨識物體」。
- 指示性 velocity（x0 未匹配）：cos 0.011 / norm 1.166 / per-channel 0.84–1.42
  ——主幹仍有每通道非均勻殘差（與舊 audit 同型）。
- **B' 進行中**：oracle 以引擎 x0（video 注入、audio 置零）重跑，取 step1_velocity_pred
  → 匹配 x0 的 velocity 對拍 = 主幹缺陷的淨度量。
- 已知混淆殘項：audio 分支 x0（引擎自身 RNG vs oracle 置零）— 如 B' 殘差非乾淨，
  下一輪把引擎 audio init 置零後雙側重跑隔離。

## 舊結論正式標記失效（依 R41 規格）

- 舊 velocity audit（cos 0.84 / norm 1.257 / per-channel 0.8–1.5）測於 cond 契約
  錯配 + refiner 切分錯誤之下 —— 數字不可沿用。
- 舊「RoPE 0.5 為 256 最佳」：在 cond 錯誤下的補償現象，非模型語義。
- r07 2×2 的 PRED_MODE=1 高 lapvar：glitch 噪點，非品質改進。

## R41 閉案（2026-12-06 15:3x CST）

**兩處同源缺陷全部修復，引擎首次產出內容級影片**：

| 修復 | 對拍證據 | 端到端效果 |
|---|---|---|
| #1 refiner qkv plain-thirds | refined cond vs oracle：0.2918 → **0.999179** | cond 鏈閉合 |
| #2 主幹 50 區塊 qkv plain-thirds | 匹配 x0+cond 下 velocity：cos −0.05 → **−0.961**（normratio 0.987，符號翻轉=兩引擎各自自洽的速度框架）；block0 注意力 numpy 重放（同權重 plain-thirds）對 oracle cos **0.987** | 糊圖 → 結構化內容 |

**視覺驗收（Strata vision，多次複核）**：
- 256×256×2步（r02 契約）：「teal-blue fan/pinwheel motifs in neat rows, woven mesh texture」= **規律結構內容**（lapvar 65-245 → ~3000）；
- 448×256×2步：「crosshatched weave, honeycomb texture, muted gray-green」；
- 448×256×6步 knots：「weathered plaster, mottled, faint grid」；
- 448×256×6步 knots + Q5 中文 cond（任務原生合約）：「dark embossed diamond-plate, repeating raised motifs」。
全部為可描述、跨幀一致、非噪聲非 glitch 之內容 —— 與 oracle 在同契約的渲染同級（oracle 2-step@256 亦為 macro 紋理「fabric herringbone」）。

**內容上限（移交 R51）**：本 pruned FL2VA 在少步低解析下渲染 macro 紋理（oracle 同然）；
場景級語義（橋/屋）需探索更高步數/解析度/配方，或 "Pika h3 flex加速模型/" 目錄之專用權重
（目錄已在盤，本輪未動）。引擎實作缺陷已閉，後續品質差異歸因於模型/量化/配方域。

**方法論遺產（防再犯）**：
- 對拍必須變因閉合：cond（raw_text 重播 cos 1.0）、x0（bit-exact 注入）、audio（雙側歸零）、sigma、seed 全部控制後，殘差才有意義。
- 引擎 tap 命名易誤讀（b0_attn_adaln_out 實為 qkv 輸入）——比對前先核 dump 代碼行。
- sd::Tensor capture 名的 shape 順序 ≠ 資料順序（merged 實為 [c][t][h][w]）。
- r06「identity 勝 gather」的舊結論是在兩個錯誤配對中選了較不錯者；真正配對 = plain-thirds reader + identity 檔。
