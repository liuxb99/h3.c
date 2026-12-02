# R08-emu：block0 step0 逐算子對拍（sd.cpp oracle vs h3.c engine）

日期：2026-12-02（分支 hub，repo `/Users/cyliu99/AI/h3c_mac_20261125/h3c`）
Model：`/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf`（FL2VA，DiT IQ1_S）
Engine dump（AC 臂，唯一保留的全量 dump；AD 全量已刪以省磁碟）：`/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/`
反量化權重：`/Volumes/SSD2T/tmp/h3_r08_emu/`（由 `tools/h3_gguf_dequant.c` 產出）
腳本：`scripts/emu_block0_r08.py`（端到端 V0–V4）、`scripts/r08_stage_table.py`（本表數據源）、`scripts/r08_probe_proof.py`（單變因證明）

## 結論一句話

**FIRST divergence = RoPE 角度表（q_post_rope / k_post_rope）**：engine 對 256×256 渲染把 h/w 軸角度乘 `spatial_rope_scale=0.5`（t 軸不乘），sd.cpp oracle 三軸皆不乘。其餘所有算子（input_norm、QKV、QK-norm、attention、out_proj、residual、FFN fc1/swiglu/fc2、gate）在 fp64 尺下全部落在 bf16 捨入包絡內。此點即先前觀測的 `model_raw` cos=−0.842 全局分歧的源頭。

## 逐算子對拍表（公式純淨式：每級以 engine 自己的 tap 作輸入，fp64 重算為尺）

判定門檻：|engine_bf16 − bf16(fp64_ref)| ≤ 2 ulp 於 ≥99% 元素 ⇒ 「純捨入」；否則「語義分歧」。
數據源：`/tmp/r08_stage_table.log`（`r08_stage_table.py` 輸出）。

| # | 算子級 | cos | rmse | maxabs | >2ulp 比例 | maxulp× | 判定 |
|---|--------|-----|------|--------|-----------|---------|------|
| S1 | input_norm+adaln（h0=rms(h)·w1·(1+sc)+sh） | 0.99998937 | 2.87e-3 | 3.13e-2 | 0 | 0 | 純捨入 |
| S2 | QKV proj（h0·Wqkvᵀ） | 0.99998905 | 2.56e-3 | 3.13e-2 | 0 | 0 | 純捨入 |
| S3 | QK-norm（de-rope 後對拍） | 0.99999277 | 3.6e-4 | 1.56e-2 | 0 | 0 | 純捨入 |
| S4a | RoPE **engine 表**喂入 → q | 0.99999311 | 4.1e-4 | 7.8e-3 | 0 | 0 | 純捨入 |
| **S4b** | **RoPE sd.cpp 表喂入 → q** | **0.79273747** | **7.18e-1** | **1.76e+1** | **88.1%** | **8482** | **語義分歧 ★FIRST** |
| S4c | RoPE engine 表喂入 → k | 0.99999274 | 4.4e-4 | 7.8e-3 | 0 | 0 | 純捨入 |
| **S4d** | **RoPE sd.cpp 表喂入 → k** | **0.81669874** | **6.67e-1** | **2.23e+1** | **84.7%** | **7180** | **語義分歧** |
| S5 | attention（engine q/k/v tap，softmax qk/√128） | 0.99989140 | 5.59e-3 | 7.81e-2 | 1.4% | 39.8 | 純捨入（bf16 score 連算） |
| S6 | out_proj+residual（hid+ao·Woutᵀ） | 0.99998510 | 1.40e-2 | 1.25e-1 | <1% | 2 | 純捨入 |
| S7 | FFN norm+modulate（h2） | 經 S8 餵入間接驗證（見 UNKNOWN-1） | — | — | — | — | 純捨入（間接） |
| S8 | fc1（h2·Wfc1ᵀ） | 0.99998900 | 2.52e-3 | 3.13e-2 | 0 | 0 | 純捨入 |
| S9 | swiglu（silu·u 前後兩式皆 0.99999x，見 UNKNOWN-2） | 0.99999444 | 3.8e-4 | 3.9e-3 | 0 | 0 | 純捨入 |
| S10 | fc2（swi·Wfc2ᵀ） | 0.99998748 | 1.37e-2 | 1.25e-1 | <1% | 1 | 純捨入 |
| S11 | gate+block_out（post + fc2·gate[chunk2]） | 0.99998989 | 1.71e-2 | 1.28e+2 | <1% | 1 | 純捨入 |

**S4 分段 relerr**（engine tap 為準）：oracle 表 txt=0.0035 / aud=0.3177 / vid=0.6922；engine 表 txt=0.0031 / aud=0.0032 / vid=0.0033。
txt 不變（text 行 h=w=0，0.5 只乘在 h/w 軸）；aud 部分行 w∈{28..0}、vid 全行受影響 —— 與「h/w 軸半角、t 軸原角」完全一致。

## Layout / RoPE 表比對（上游第一關）

- **[FACT] 3 軸 layout positions：engine 與 sd.cpp 逐位元全等（max|diff| = 0.0）**，含 vid 浮點 t（如 80.3333）、aud w 28→0 遞減、txt 22..0。engine 對 f32 網格做 f16 PE 量化（`h3_dit.c:1474-1478`），sd.cpp pe 亦 f16 存放 ⇒ 一致。
- **[FACT] RoPE cos/sin 表：engine vs sd.cpp 語義表 cos=0.916(cos)/0.589(sin)，maxabs=2.0** —— 語義分歧（非捨入）。
- **[FACT] 頻率/構造一致**：theta=500000、每軸 16 inv_freq、角度=position×inv_freq、pair (d, d+48) 半旋轉（sd.cpp `minimax_h3.hpp:585-602` + `rope.hpp`/ggml_rope CPU `build_rope`；engine `h3_dit.c:1299-1304, 1316-1327`）。互錯 pair 構造會得 cos≈0.43（V3 實測 0.4358），排除。
- **[FACT] 唯一表差 = 角度縮放**：engine `h3.c:1563-1564` `spatial_rope_scale = (!use_reference_rope && 256×256 渲染) ? 0.5 : 1.0`，套在 h/w 軸（`h3_dit.c:1317,1324`）；t 軸不套。sd.cpp `build_rope` 無任何 scale 節點（`minimax_h3.hpp:592` angle=position×inv_freq）。

## 端到端變因表（emu_block0_r08.py，mod 使用 engine dump 行：txt→1, aud→2, vid→0，row_map tap 佐證）

| 變因 | attn_adaln | q_post_rope | attention_out | block_out |
|------|-----------|-------------|---------------|-----------|
| V0 engine 表（現況再現） | 0.997584* | 0.998182 | 0.999266 | 0.999335 |
| **V1 只換 sd.cpp 表（修正後預測）** | 0.997584* | **0.791171** | 0.964261 | 0.998830 |
| V2 eng表+qfold 1/128 | 同上 | 0.998182 | 0.903100 | 0.997490 |
| V3 eng表+interleaved rope | 同上 | 0.435804 | 0.921540 | 0.996356 |
| V4 oracle表+qfold | 同上 | 0.791168 | 0.912451 | 0.997605 |

\* V0 attn_adaln=0.997584 是我的 GGUF-fold cols 與 engine bf16 fold GEMM 的連算差（捨入連算）；canonical 表 S1 用 engine dump 的 mod 行後 = 0.99998937 純捨入。
V1 顯示：把唯一變因換成 sd.cpp 表後，整條 block0 鏈與 engine 的殘差全程只剩 bf16 連算（block_out 0.9988，無任何級語義爆開）⇒ **RoPE 縮放是單因子充分解釋**。

## 關鍵線索對照（sd.cpp vs engine）

| 項目 | sd.cpp（oracle） | h3.c（engine） |
|------|-----------------|----------------|
| RMSNorm | `minimax_h3.hpp:222` rms(mean sq)，eps=1e-5，權重直接乘（非 1+w） | `h3_dit.c:928` norm_eps=1e-5 同式（實測 S1/S3 純捨入） |
| mod 切片 | `minimax_h3.hpp:479-494` 6 chunk（sh0,sc0,g0,sh1,sc1,g1）；`444-446` `add(v, mul(v,row[sc]))+row[sh]` = v·(1+sc)+sh | fold 表→(9,32256) 行、chunk 序相同（S1/S7/S11 純捨入佐證） |
| QKV split | `minimax_h3.hpp:183-192` view(0/1/2) per-head 交錯 (heads,3,dim) | per-head 交錯同構（S2/S3 純捨入佐證） |
| RoPE | `minimax_h3.hpp:585-602` angle=pos×inv_freq 三軸**無縮放**；CPU build_rope pair (i,i+48) | `h3_dit.c:1316-1327` 同構造，但 `h3.c:1563` 對 256×256 給 h/w 軸 **0.5** |
| attention | `ggml_extend.cpp:612-660` kv_scale=1/128 為**完全抵消**的溢位重參數（K,V×1/128、scores 乘回 √128 因子、out×128 ⇒ 淨 softmax(qk/√128)@V）；`minimax_h3.hpp:238-241` q/k-norm 無 fold | kernel 直接 softmax(qk/√128)@V（S5 純捨入佐證）⇒ 兩邊語義相同 |
| Linear scale | `ggml_extend.cpp:200` fc1/fc2 `scale=1/128`：x×(1/128)→matmul→out×128，淨恆等 | 直接 GEMM（S8/S10 純捨入佐證）⇒ 語義相同 |
| swiglu | `minimax_h3.hpp:252-256` split(up,gate)、gate=後半、silu(gate)·up（ggml_swiglu） | 同式（本步數據兩向皆 0.99999，見 UNKNOWN-2） |
| t embedding | adaln_t_table fold→mod（本輪直接用 engine dump 的 mod 表作輸入，隔離 DiT 內部） | 同 |

## 單因子修正提議（一次只動一個變因）

**修正：讓 FL2VA GGUF 執行時 `spatial_rope_scale=1.0`** —— 即啟用既有 `use_reference_rope=1`（`h3.h:185`，現預設 0，`h3.c:1563-1564` 因此走 0.5 分支），或直接把該處 0.5 分支改為 1.0。不動其他任何參數。

修正後立即對拍指令：
```bash
cd /Users/cyliu99/AI/h3c_mac_20261125/h3c && \
H3_T_SIGMA_MODE=1 H3_PRED_MODE=0 <原 AC 臂 cpu/sampler/2-step 參數> --block-dump-dir /Volumes/SSD2T/tmp/h3_r09_dump_fixed && \
/Users/cyliu99/.hermes/cache/scratch/nvenv/bin/python3 -c "
import numpy as np
D='/Volumes/SSD2T/tmp/h3_r09_dump_fixed/'; E='/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/'
for nm in ('b0_rope_cos_table_920x48_f32.raw','b0_rope_sin_table_920x48_f32.raw'):
    a=np.fromfile(D+nm,np.float32); b=np.fromfile(E+nm,np.float32)
    print(nm,'cos=',float(a.ravel()@b.ravel()/(np.linalg.norm(a)*np.linalg.norm(b))))"
```
預期：新 engine 表 = oracle 表（cos≈1.000000），並重跑 `scripts/r08_stage_table.py`（改指向新 dump）期望 S4b/S4d cos 0.7927/0.8167 → **0.99999**（本輪已在模擬端證明：S4a/S4c engine 表 0.99999311/0.99999274）。

證明數值摘要（非推測，皆為本輪實測）：
- 修正前（sd.cpp 表 vs engine tap）：q_post cos=**0.79274**、k_post cos=**0.81670**，88%/85% 元素逾 2ulp，maxulp≈8482/7180 ×ulp。
- 修正後（engine 自身慣用表，即 scale=0.5 還原）：q_post cos=**0.99999311**、k_post cos=**0.99999274**，0 元素逾 2ulp。
- 端到端單變因（V1）：block_out cos=0.998830，全鏈無二階語義分歧。

## 逐層統計摘要（dump 政策：不再產數十 GB）

| 檔 | 形狀 | rms | absmax |
|----|------|-----|--------|
| b0_s0_hidden_in | 920×5376 bf16 | 1.001 | 5.53 |
| b0_s0_q_post_qknorm_rope | 920×7168 bf16 | 0.999 | 14.4 |
| b0_s0_attention_out(3×) | 3×920×7168 bf16 | 0.963 | 11.8 |
| b0_s0_fc2_out | 920×5376 bf16 | 0.888 | 10.2 |
| b0_s0_block_out | 920×5376 bf16 | 0.941 | 11.1 |

完整 tensor 僅保留第一分歧點（q/k_post_rope 與其直接輸入 qkv_pre_norm、直接下游 attention_out step0 切片）。
注意：AC dump 為現存唯一全量 dump（AD 全量已刪）。

## FACT / INFERENCE / UNKNOWN

- **[FACT]** layout positions 全等（max diff 0.0）；S1,S2,S3,S5,S6,S8,S9,S10,S11 全在 bf16 捨入包絡內（上表）。
- **[FACT]** engine 與 oracle 的 RoPE 表差異 = h/w 軸 0.5 縮放（engine `h3.c:1563-1564` 條件 `!use_reference_rope && 256×256`；sd.cpp 無縮放），txt 段不受影響之分段實測與之吻合。
- **[FACT]** attention_ext 的 1/128 與 Linear 的 1/128 在 sd.cpp 源碼中皆為自我抵消的重參數化，對 fp32 淨數學無影響。
- **[INFERENCE]** 先前 AC 臂 `model_raw` vs oracle cos=−0.842 的全局分歧即由本分歧經 attention/FFN/50 block + Euler 兩步放大所致（block_out 單步已見 0.9988 漂移方向；符號反轉來自 softmax 角度错位）。
- **[INFERENCE]** mod slot 行對應 txt→1, aud→2, vid→0 由 engine row_map tap + 反證搜尋確認；sd.cpp 端等價於 per-segment row（未逐行核對 sd.cpp 對應程式碼）。
- **[UNKNOWN-1]** `b0_s0_mlp_adaln_in_920x5376_bf16.raw` 實際 920×21504（4× 寬），與 h2 任何列/塊對齊 cos≈0.01 —— 判為 dump 工具標籤/寬度錯誤的偽 tap；h2 公式改由 S8 fc1 餵入（0.999989）間接驗證為純捨入。
  - **2026-12-02 更新：RESOLVED（改判為佈局問題，非偽 tap）**——該檔為 4 塊疊加 sub-tensor，`slab0`（flat 前 920×5376）即真 h2，cos=0.999982、相對RMSE 0.6%，落進 bf16 包絡。見 h3_r09_ladder_selfcheck_b0_20261202.md。
- **[UNKNOWN-2]** swiglu 的 silu 前/後半取向在本步數據不可區分（兩式皆 0.999994）；語義採 sd.cpp 源碼（gate=後半）。engine 在兩種取向下皆過捨入包絡，不构成分歧。
- **[UNKNOWN-3]** oracle 執行是否確走 ggml CPU rope 路徑（Metal flash 路徑已從源碼證明縮放互相抵消，數值等價）。
- **[UNKNOWN-4]** 修正後多 block / 兩步 Euler 鏈的累積漂移尚未量測（下一輪）。

## 下一輪建議（block0 非 PASS，先修再擴）

本輪不是 BLOCK0_PASS（存在 S4 語義分歧）。修正落地後：
1. 重跑本表（期望全級「純捨入」，届时才寫 BLOCK0_PASS）；
2. 多 block：block0/block24/block49 + final layer taps，驗 spatial_rope_scale 修正對全網一致性；
3. Euler 鏈：step0→step1 latent（`s0_latent_after_euler`）與 `s1_model_raw`，對拍 oracle 兩步速度場，收斂目標 |cos(velocity)|≥0.999。
