# R08b forward prediction（CPU-emu）— legacy head 驗證完成、ref 鏈排队中（2026-12-02 夜）

委派子代理產出（已實跑，非推定）。本檔由主代理彙整並補 commit。

## FACT（真跑數字）
1. **head 語義定案**：`scripts/r08b_head_emu.py`（inv-RMS eps 1e-5、nw bf16、
   W(96,5376) f32 GEMM、patchify row 序 (t,hp,wp,dh·2+dw) → latent 序
   ((c·12+t)·16+h)·16+w，即 **velocity 輸出為 c-major、head 端反 patchify**）。
   以引擎 tap `b49_s0_block_out_920x5376_bf16.raw` 餵入：**velocity=−head_out
   vs engine s0_pred cos = +0.9777**（vs model_raw −0.9777，與 model_raw=−pred
   完全一致，再證）。
2. **0.9777<0.999 的成因（INFERENCE，帶旁證）**：final adaLN 調制引擎有、CPU-emu
   略（盲試 fold 候選退化为 cos 0.09/4.5×norm，未破解行選擇）+ bf16 GEMM 舍入。
   head 主鏈語義已被 legacy 譜複現支持：head-emu 輸出 vs oracle v1 cos +0.835、
   normratio 1.373、逐通道 0.475–0.966——與引擎 legacy 的 +0.8418/1.11–1.53 譜同形。
   → head-emu 足以做 **相對** 預測（legacy→ref 的增益），絕對 cos 錨在 ~0.978。
3. **ref-rope 50 塊鏈尚未跑成**：`scratch/sol/r08b_refrope_chain.sh`（可續跑、
   逐塊 checkpoint 於 refchain/、IQ1_S fold-then-release）21 次 admit 全 QUEUE
   （RAM free 0.7GB、swap 12.9GB、wired 59GB——Strata 受保護不動）。refchain/ 空。

## 預測判據（chain 完成後自動）
- refchain/b49.npy → head_emu → velocity_ref：
  - **cos(vs oracle v1) − cos_legacy(+0.835) ≥ +0.10 且絕對 ≥0.93** → (a) 強支持
    （head 盲點 ~0.978 天花板下，相對增益即訊號）。
  - 增益 <0.02 → (a) 被 CPU 侧否定 → 真機 GO 後若仍 0.84x，轉 (c) final-head 調制
    語義分支（把 final adaLN fold 破解列為 R10 前置）。
- 絕對值預測區間：ref-emu cos 預計 0.90–0.98（受調制盲點壓頂），真機 ref 臂
  預計高于 emu（引擎有調制）→ 真機附錄 A 門檻 0.99 仍以真機為準。

## 狀態與後續
- 鏈派发已重啟（本 session 常駐 pid 64222，CPU-tier 8GB 請求，checkpoint 支持）。
- 真機 R08b 閘門佇列不變（pid 43015），postwatch 閉環不變（pid 41526）。
- 產出檔：scripts/r08b_head_emu.py（重写驗證版）、scratch/sol/r08b_refrope_chain.sh、
  scratch/sol/r08b_signfix.py、/Volumes/SSD2T/tmp/h3_r08_emu/legacy_head_emu.json。
