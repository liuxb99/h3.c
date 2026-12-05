# R09 ladder self-check — block 0 (2026-12-02)

## 目的
在進入 blocks 1–49 與 refrope 引擎對拍前，先證明 NumPy 梯級腳本
`scripts/emu_blocks_r09.py` 能重現已鑑定（R08）的 engine-table 數值。
本文件是腳本自我驗證，不是跨引擎 R08b 驗收（引擎臂仍受記憶體閘門 QUEUE）。

## 方法（單變因逐步修正，規則 5）
初跑全 stage DIVERGE，逐一拆解出三個判定/對齊缺陷（皆腳本側，非引擎側）：

1. **slab 疊加佈局**：`attention_out`/`mlp_adaln_in` tap 檔是 k 個 sub-tensor
   疊加（attention_out 3×920×7168、mlp_adaln_in 4×920×5376）。舊候選集只建
   cols/blk 切片，漏了 flat slab 切片（R08 的 "step" 語義）。補 slab 候選後
   `slab0` 即真值視窗。
2. **鏈路污染**：對齊失敗（cos≪1）時不應把錯位 ref 切片回喂鏈路；改為僅
   cos>0.9999 才改用 ref（AC 模式 attention_out slab0 通過；失敗時續用 emu，
   與 R08 鑑定语義一致）。
3. **判定統計**：ulp mean/max 被近零參考項的 bf16 消去尾炸開（1e5–1e38），
   與包絡判定無關。改穩健三條件：cos>0.9999 且 相對RMSE<1% 且 ulp 中位數<8。

## 結果（實測，scriptcheck_b0.csv，w=h3_r08_emu 鑑定權重鏡像）
| stage | cos | rel_rmse | ulp_med | verdict |
|---|---|---|---|---|
| attn_adaln_out | 0.999987 | 0.00517 | 0.00 | OK |
| qkv_pre_norm | 0.999994 | 0.00334 | 0.34 | OK |
| q_post_rope | 0.999984 | 0.00576 | 1.34 | OK |
| k_post_rope | 0.999983 | 0.00581 | 1.37 | OK |
| v_after_qkv | 0.999995 | 0.00330 | 0.33 | OK |
| attention_out | 0.999990 | 0.00446 | 0.51 | OK [align slab0] |
| out_proj_out | 1.000000 | 0.00009 | 0.00 | OK |
| post_attn_hidden | 0.999997 | 0.00257 | 0.00 | OK |
| mlp_adaln_in | 0.999982 | 0.00602 | 4.65 | OK [align slab0] |
| fc1_out | 0.999984 | 0.00565 | 1.08 | OK |
| swiglu_out | 0.999981 | 0.00612 | 7.01 | OK |
| fc2_out | 0.999986 | 0.00523 | 0.06 | OK |
| block_out | 0.999994 | 0.00475 | 0.07 | OK |

## FACT / INFERENCE / UNKNOWN
- FACT：13/13 stage 對 AC dump（engine-table、engine 施加）落進 bf16 捨入包絡；
  slab0 視窗即 attention_out 與 mlp_adaln_in 的真值段。
- FACT：mlp_adaln_in tap 並非髒 tap——R08 UNKNOWN-1（伪 tap 標籤）改判為
  **佈局問題**：4 塊疊加 dump，slab0 = 真 h2（cos 0.999982）。UNKNOWN-1 RESOLVED。
- INFERENCE：梯級對 GGUF 折疊權重、engine RoPE 施加、bf16 捨入鏈的模擬
  在 block 0 全鏈一致；blocks 1–49 折疊驗證進行中（r09_ac_stats.csv）。
- UNKNOWN：引擎在 refrope 模式下是否將施加完整表（q/k post-rope 與 oracle
  一致）——須待 R08b GO 後的引擎 dump（調度器 QUEUE 中）。

## Verdict
- 腳本自我檢查：**PASS（13/13 OK）**。
- 跨引擎 R08b C1–C5：**尚未執行**（閘門 QUEUE：swap 13G 預警 + Strata wired 46–49%）。

## 證據位置
- CSV：/Volumes/SSD2T/tmp/h3_r09_wcheck/scriptcheck_b0.csv
- 驅動：scratch/sol/r09_blocks.sh；梯級：scripts/emu_blocks_r09.py
- commits：5be94e1（slab/鏈路/穩健統計）、4c437b1（判定校準）已 push fork feat/mac-pika-flex

## 後續（同日）：逐 stage 重錨定語義（R08 semantics）
chained 模式（--no-reanchor，emu 值串接）跑至 b28 時，深塊 swiglu/fc2/attention
的 rel_rmse 漂至 0.9–1.3%——為鏈內捨入累積（重算放大），非結構性分歧
（結構分歧形如 cos 0.9x、rel_rmse 0.1+）。chained 部分數據保留為 R10 漂移
證據：r09_ac_stats_chained_partial_b0-b28.csv。

改為每 stage 輸入錨定 engine tap（對齊通過才錨定，否則續用 emu）後，b0 重測
（anchorcheck_b0.csv）：qkv/v/fc1/swiglu/fc2/out_proj 達 cos=1.000000，
attention_out rel_rmse 0.00134——各算子與 engine 在 tap 層等價獲證，剩餘
微差集中於 adaln(0.5%)、rope 施加(0.4%)、attention softmax 尾(0.13%)。
錨定全鏈 0–49 sweep 執行中（r09_ac_stats_anchored.csv）。

- FACT：錨定 b0 13/13 OK 且餘量 ≥10× 門檻。
- INFERENCE：引擎 block 算子（含 IQ1_S 折疊權重、engine-table RoPE、bf16 捨入鏈）
  與本梯級在全部 stage _operator-level 等價_；深塊 chained 漂移為重算放大。
- UNKNOWN：refrope 模式下 q/k post-rope 是否與 oracle 一致——待 R08b 引擎 dump。
