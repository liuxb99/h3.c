# R08b CPU 鏈閉環報告 2026-12-04（巡檢自動產出）

## 鏈狀態（FACT）
- r08b_refrope_chain：R08B_CHAIN_DONE blocks=1..49 已於 06:54 落盤（log 行 786）；本巡檢核對 refchain 50/50 npy、refrope_b49_out.npy 19,783,808B（=920x5376xf32）、csv 651 行。無存活進程、無需續跑（DONE 條件已滿足，未重掛、零 Strata 操作、零 kill）。
- ACref dump /Volumes/SSD2T/tmp/h3_r08b_fixrope_ACref 不存在 → 引擎 dump 判表項本輪 N/A（幽靈 postwatch 未掛）。

## 1. rope_expect 判表（FACT, docs/evidence/.../rope_expect_verdict_AC_20261204.json）
- 引擎 AC dump（920 rows，inv_freq 直接 seek FL2VA safetensors）：scale 0.5 → cos/sin ulp hits 0/0（absmax 0）；scale 1.0 → 13,579/22,544 hits（absmax 2.0/1.76）。
- 判：AC dump 表 == pos_AC x 0.5 x inv_freq（bitwise 級）；1.0 假設在该 AC 位置幀被拒。

## 2. head 閉環雙臂（同 v5-fused 語義，FACT, closure_head_emu_{engine,refrope}_arm json）
- 引擎 b49 臂：cos(pred, oracle_v1) 0.8454、normratio 1.2542、perch 0.633–0.973（0/24 通道 ≥0.99）。
- refrope 臂（oracle 1.0 表全鏈 b49）：cos 0.8470、normratio 1.213、perch 0.633–0.971（0/24）。
- 差分（closure_velocity_euler json）：cos(vel_refrope, vel_engine)=0.995464（表變因只移動 velocity 0.5% 角度）；引擎 Euler 自洽 x+(11/12)pred==after_euler cos 0.999985；(x0+(11/12)vel_ref) vs oracle after-euler cos 0.955006（<0.999 FAIL）。

## 3. latent 鏈逐塊對拍（FACT, latent_chain_traj csv + compare_taps json）
- 軌跡 cos：b0 0.99958 → b24 0.92041 → b49 0.980471（與 csv 650 行 q/k_post_rope 簽名互印）。nan=0。
- compare_taps 默認絕對門檻（mae≤0.02/max≤0.15）50/50 FAIL——tap 量級 10–11462（outlier 至 2^21，雙側共有、非誤讀），絕對門檻與 tap 尺度錯配屬門檻語義記錄，未降門檻；主判據用軌跡 cos/rel。

## 判定（按預註冊準則：velocity_final A_verdict 譜 + preaudit L35-36）
- refrope 臂 velocity cos_v1 = 0.847 < 0.90 → **候選 (a)「RoPE spatial scale 0.5-vs-1.0 單點修復」判否（REJECTED）**：換表後 velocity 距 oracle 的 0.15 角度缺口紋絲不動（0.8418→0.8470，Δ=換表微擾 0.5%）。
- INFERENCE：缺口定位至 (c) final-head/velocity 慣例層或 (b) cond 面——系統性量級差 fingerprint：引擎 velocity norm = 1.257x oracle（且引擎臂 pred vs s0_model_raw normratio 0.965 ≠ 舊記錄 0.998，提示 AC dump 已被後續 arm 覆寫，本輪全部判讀以同輪 dump 自洽為準）。下一步：(i) 1.257x 常因子/σ-scheduler 級審計（判 (c) 是否為符號+尺度慣例）；(ii) engine 表變因第二鏈 refchain_engine（待領閘）。

## 健康與保護
- Strata 8080 /health ok、/v1/models = qwen3.8-flash-next-gsq-rco-iq3_xxs = 主模型未變。本輪零 Strata 操作、零重啟、零 kill；全部閉環為 CPU-light（單 tap ≤20MB，無 Metal）。swap 14.3GB used / free pages ~158MB / wired ~60GB——CPU-light 判讀不觸 heavy 閘。
