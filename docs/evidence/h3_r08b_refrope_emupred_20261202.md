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

## Final-head 調制破解（2026-12-03 00:4x 主代理收尾，FACT）
- 源碼定案：final GEMM 為 fused `h3_adaln_linear_bf16`（h3_shaders.metal:3397，bf16_final 路徑）：
  `out=bf16(Σ₁₆tile fma(bf16(xn·(1+scale)+shift), Wf32)+bias_f32_seed)`——**單一 bf16 舍入
  發生在調制後狀態**（normed 不單獨舍入）；shift_slot=0、scale_slot=1；inverse_rms 為
  256-lane 跨距+半減樹（已複現）；調制表 = t=0.0 時間嵌入 → `final_layer.adaln_proj`
  （bf16 單輪 GEMM，h3_dit_schedule.c:381）。
- 此前失敗原因（FACT）：先舍入 xn 再調制 和/或 未對調制態 bf16 量化——該量化 ~0.1% RMS
  正是 0.9777 殘差尺度。仿射求解器獨立旁證：per-channel scale+shift 天花板 **0.9984**。
- 正式腳本 `scripts/r08b_head_emu.py`（已移植 v5 語義，--no-mod 留 legacy）實測：
  **cos(pred_emu, s0_model_raw) = −0.99796**（no-mod −0.97769 復現）→ head 對引擎保真
  99.8%，**R10 final-head 分支在 legacy 侧收斂**（殘差 = bf16 舍入地板）。
- head-emu velocity vs oracle v1 = **+0.8454**（引擎 +0.8418 同譜）→ 預測鏈校準誤差
  <0.4%，下方判據直接可用。
- `e1_after_finalnorm_22x5376` = token-refiner 的 final norm（22 文本行）——與視頻主
  head 無關，此前誤導源已排除。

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
