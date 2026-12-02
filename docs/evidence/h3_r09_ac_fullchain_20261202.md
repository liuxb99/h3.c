# R09 AC 全鏈對拍 — blocks 0–49 × 13 stages（2026-12-02）

## 測試定義
- 引擎側輸入：AC full dump（algn_full_AC_cpu，step0，engine-table RoPE）各 stage taps
- 模擬側：`scripts/emu_blocks_r09.py` 錨定模式——每 stage 輸入重錨定 engine tap
  （對齊通過才錨定），逐 stage 獨立驗證算子等價（R08 語義）
- 權重：`h3_gguf_dump` 從本機 pruned-IQ1_S.gguf 串流 dequant（逐塊，用完即刪）
  ——首次全 50 塊折疊產出並對拍
- 判定：cos>0.9999 且 相對RMSE<1% 且 ulp 中位數<8

## 結果（實測）
**50/50 塊、650/650 stage 全 OK，無一 DIVERGE、無一 PSEUDO。**

各 stage 全鏈最差值（n=50 塊）：

| stage | worst cos | worst rel_rmse |
|---|---|---|
| attn_adaln_out | 0.999970 | 0.00872 |
| mlp_adaln_in (slab0) | 0.999973 | 0.00741 |
| q_post_rope | 0.999988 | 0.00609 |
| k_post_rope | 0.999989 | 0.00610 |
| block_out | 0.999995 | 0.00431 |
| post_attn_hidden | 0.999997 | 0.00257 |
| attention_out | 0.999999 | 0.00134 |
| qkv / v / out_proj / fc1 / swiglu / fc2 | 1.000000 | ≤0.00012 |

## FACT / INFERENCE / UNKNOWN
- FACT：blocks 0–49 全部 13 stage 對 engine AC dump 落進 bf16 捨入包絡；
  六個線性/值路徑 stage 全鏈逐位等同（cos=1.000000）。
- FACT：IQ1_S GGUF 折疊（h3_gguf_dump，含 blocks_1 重折）對全部 50 塊正確——
  若任一塊折疊錯誤，其 qkv/fc1 不可能 cos=1.0。
- FACT：殘差微差集中于 adaln 調制（worst 0.87%）、RoPE 施加尾（0.61%）、
  attention softmax 尾（0.13%）——皆 ulp_med≈0 的尾部捨入，非系統性偏移。
- FACT：swiglu 在 gate<−88 深塊出現 numpy exp 溢位警告，結果仍 cos=1.000000
  （silu→0 語義與 engine 一致），不構成差異。
- INFERENCE：h3.c engine 的 DiT block 算子鏈（bf16 語義、mod 行序、engine-table
  RoPE、softmax、SwiGLU、out-proj）與 sd.cpp 參照實作等價；R08 判定的
  AC-vs-oracle 全局分歧（model_raw cos=−0.842）根因仍收斂於 RoPE 表施加方式
  （engine 0.5× 假說），待 refrope 引擎 dump 直接證實。
- UNKNOWN：refrope 模式下 engine q/k post-rope 是否與 oracle 一致（R08b 待跑）。
- UNKNOWN：兩步 Euler 完整 model_raw 鏈的累積漂移（R10）。

## Verdict
- R09（engine-table/AC 模式全塊對拍）：**PASS（650/650）**
- 本測試不冒充跨引擎 R08b 驗收——引擎臂仍受記憶體閘門 QUEUE（swap 13.7G 飽和）。

## 證據位置
- 統計：/Volumes/SSD2T/tmp/h3_r09_wcheck/r09_ac_stats_anchored.csv（repo 內副本）
- chained 漂移全量數據（R10 前置，2026-12-02 跑完 0..49）：
  r09_ac_stats_chained.csv（repo 副本 h3_r09_ac_chained_full50_20261202.csv）。
  彙總：650 tap 中 47 行 DIVERGE（swiglu_out×20、fc2_out×15、attention_out×12），
  首現 b3，全為微幅漂移：min cos 0.999918、max rel_rmse 1.40%。
  判讀：無 re-anchor 時 bf16 微差在 MLP 尾端累積，量級不構成結構性分歧；
  結構性第一分歧仍指向 RoPE spatial scale（見 h3_r10_finalhead pm addendum）。
- 執行：proc_40181a747cbd（nice，CPU-only，逐塊折疊→對拍→釋放，未觸 GPU/Strata）
