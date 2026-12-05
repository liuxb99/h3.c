# R11 CPU-only 對拍報告（IQ1_S 算子 / RoPE / sigma / velocity）

日期：2026-12-05/06（CST）。範圍：全程 CPU-only、小張量 + 真實模型 dump；未動 hub 引擎源碼、未動 Metal、未排 governor。

## 1. IQ1_S 全模型 CPU 反量化對拍（scripts/iq1s_cpu_ref.c，獨立實作 vs ggml golden）

命令：`/tmp/iq1s_ref_cp minimax_h3_fl2va_pruned-IQ1_S.gguf iq1s_dequant_full.json`（連結 sd.cpp fork 之 libggml-base golden `dequantize_row_iq1_s` 為基準）。

```
RESULT tensors_tested=208/208 blocks=78,274,560 elements=20,038,287,360
global_max=0 global_mean=0 bad_tensors=0 PASS
```

逐 tensor 記錄於 `iq1s_dequant_full.json`（47KB，每 tensor：blocks、max_abs_diff、mean_abs_diff、n_bad）。
**結論：本機 CPU IQ1_S 反量化與 ggml golden 對 20.0 billion 元素逐位元完全一致（max=0）**。IQ1_S 數值路徑（本機 C 參考 vs ggml fork 算子）無任何偏差，非 0.842 差距之成因。
記憶體：視窗化 mmap 串流（h3_gguf_read_tensor_raw + 44MB bf16 暫存），無全模型常駐；peak RSS 未包 time 直接量測（設計上限 ≈ 視窗 + 反量化缓冲 <1.5GB）。

## 2. velocity 對拍 0.842 / normratio 1.257 —— 佈局與通道子集工件假設被拒

背景：engine s0_pred（AC cell, algn_full_AC_cpu dump）vs oracle step1_velocity_pred（sd-cli vid_gen tap dump，16_16_12_26_1 f32，= 第一次模型呼叫）歷來 cos=0.8418、normratio=1.257，其 c-major 截斷與「前 24ch=影片」假設為 FACT-carryover、從未驗證。

新審計 `scripts/r11_vel_perm_audit.py`（純 CPU）：掃描 3 種佈局假設（c-major (26,12,16,16)；c-last (12,16,16,26)；c-last (16,16,12,26)）× C(26,2)=325 種排除通道對 × ±符號 = **1950 組合**，對 engine s0_pred 全域搜尋：

- **全域最佳 = 繼承的對齊本身**：c-major、排除通道 (24,25)、+號，cos=**0.841833**、normratio=**1.257**（次佳 0.8240，明顯落差）。→ 佈局/通道對齊**不是** 0.842 的成因；0.842 為真實數值差距。
- 逐通道 cos 頻譜（最佳候選）：0.657–0.970（均值 ≈0.87），無單通道崩塌 → 非單一算子錯位，是全域性系統差異。
- 26 通道設計印證：FL2VA = ref2va（FLUX 式），26 = 24 影片 + 2 cond/mask 通道；掃描獨立選出排除 (24,25)，與設計語義互相印证（雙向確認截斷假設正確）。

## 3. 符號 / sigma / Euler 閉合腿（獨立複算，與 audit_velocity_convention 交叉印證）

- `cos(pred, model_raw) = -1.000000`（pred ≡ −model_raw，逐位元級）。
- 引擎 Euler step0：`after = x + dt0·pred`，dt0 = 1 − 0.0118694 = 0.9881306 → **resid_rel = 3.8e-8**（cos 1.0）。
- 引擎 Euler step1：`a1 = a0 + 0.0118694·p1` → **resid_rel = 4e-9**。
- Oracle 線上 Euler 定律（佈局無關）：x2 = x1 − dt0·v1 於 dump 前綴 residual_rel = **1.4e-7**。
- 去噪域（x0 = x − σ1·v, σ1=1）：engine x0 vs oracle denoised_scaled tap：cos = 0.149，normratio = 0.999——方向差距不在 σ 縮放（norm 比 1.0），純方向性分歧。
- σ 表兩側一致：[1.0, 0.0118694, 0.0]（audit json + 本次複算 dt 閉合相符）→ **sigma/scheduler 約定亦非成因**。

## 4. 差距殘餘候選（據本輪事實，屬後續 MI 範圍，僅記錄方向）

- oracle 權重同一性已核：sd-cli 載體即主線 `minimax_h3_fl2va_pruned-IQ1_S.gguf`（r02_oracle_aligned.sh:15）→ 權重量化非變因。
- TE 不对称：oracle 側 `qwen3vl_32b bf16 safetensors`，引擎 AC 臂側為 TE 量化/注入管線不同 → step0 conditioning 語義（cross-attn 直食 vs adaln 摺疊 + 量化差）為 0.842 首要殘餘候選；需 bf16-TE vs Q4-TE 的 cond dump 對拍閉環（62GB TE，本輪 governor 未准入，留待 MI 排程）。
- RoPE：refrope 臂（CLOSURE_20261204）對引擎 velocity 0.9955、對 oracle 0.847（+0.005）→ RoPE 空間尺度已測且僅 ~0.5%，排除為主因。

## 產出物

- `scripts/iq1s_cpu_ref.c`（standalone 編譯連結 ggml-base golden；未動 Makefile/引擎源碼）
- `scripts/r11_vel_perm_audit.py`（新增）
- `iq1s_dequant_full.json`、`iq1s_run.log`、`vel_perm_audit.json`
  
判定：**IQ1_S 算子 CPU 參考 PASS（逐位元）；sigma/Euler/符號 PASS（≤1.4e-7 閉合）；velocity 0.842 = 真實差距、工件假設 DENIED；成因指向 TE/cond 注入路徑（後續驗證）**。
