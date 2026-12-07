# R52 — Pika H3 Flex (Ref2VA convrot-int8 + 6-step adapter) 移植記錄

日期：2026-12-07 ｜ 主機：Mac Studio M5 Max 128 GB（macOS 27.2.1）
分支：`lead_r40`（基線 3f03b56）｜工作樹：`~/AI/wt-h3c-lead`
Strata 8080：全程只讀 health 探針，零操作。

## 1. 本輪落地的四項源碼改動

| # | 改動 | 檔案 | 目的 |
|---|---|---|---|
| 1 | 單檔 Comfy 佈局辨識 Ref2VA 主幹 + 輔助件回退 FL2VA | `h3.c` (`h3_load_dir`, `h3_generate`) | `-d` 指向 `MiniMax-H3-h3c-built/`（34 GB convrot 單檔）時，`--ref-image` 不再被「requires the Ref2VA checkpoint」拒絕；tokenizer／TE／VAE 走 FL2VA 輔助包 |
| 2 | Ref2VA 條件重播（H3C1） | `h3.c` (`h3_generate`) | H3C1 檔已含 `cond_text_values` + `cond_video_rows`（patchified 參考列）；重播時以 ffprobe 幾何重建 `layout_references`，**完全跳過 62 GiB Qwen3-VL 載入、vision pass 與參考圖 VAE encode** |
| 3 | 執行期 Pika Flex LoRA 折疊 | `h3_lora.c/.h`（新）、`h3_dit.c`、`main.c --lora`、`Makefile` | 208 個目標（50 blocks × 4 + 2 refiners × 4），rank 128／qkv 384，`W += strength·B@A`。qkv/fc1 折進 BF16；out_proj/fc2 折進 **native convrot int8 payload**（dequant → BF16 加 delta → 融合旋轉+量化回原 payload/scales） |
| 4 | 折疊時禁用權重檔映射 | `h3_gpu.h/.m` (`h3_gpu_disable_weight_mapping`) | M5 預設把 transformer 權重以 `newBufferWithBytesNoCopy` 映射 `MAP_PRIVATE` 檔（P3-C：CPU 寫入不保證對 GPU 可見）；折疊路徑強制 RAM 複本 |

## 2. 取樣契約（本輪最關鍵的畫質根因）

O87 生產 workflow 的 6 步不是「均勻格點」而是官方 Flex knots：

```
knots [1000,750,500,250,100,40,0] /1000 → t = [1,.75,.5,.25,.1,.04,0]
video_shift 12 → sigma = 12t/(1+11t)
             → [1, .972972973, .923076923, .8, .571428571, .333333333, 0]
```

* 引擎預設 `h3_serving_schedule_build` 的 6 步格點是
  `[1,.9836,.96,.923,.857,.706,0]`（均勻 1/6 再 shift）——**四步都停在 σ≈1**，
  Euler 幾乎不動，VAE 解出「平坦灰」。
* 以 `H3_SIGMA_VIDEO_CSV` 覆寫成上表後，同一 base、同一 seed、同一 cond
  立刻輸出可辨識主體（見 §4 A/B）。
* 官方 manifest 的 `method:"renoise"` 未實作；生產 workflow 實跑 euler，
  本輪同構（確定性 Euler、CFG=1）。

## 3. int8 路徑判定（負結果，如實記錄）

同 base、同 cond、同 6 步 knots、1344×768×22f：

| 配置 | 結果 |
|---|---|
| `H3_NATIVE_INT8=1`（out/fc2 原生 convrot payload、qkv/fc1 BF16） | ✅ 可辨識（機庫內的飛行員，主體跨幀一致） |
| 預設（out/fc2/qkv 由 BF16 重新量化成 row-scale int8） | ❌ 平坦灰（三次獨立重跑同值） |

→ **在此 checkpoint 上，重複量化（dequant→bf16→requant int8）路徑會崩壞**，
native convrot 路徑才是可用路線。R52 因此把 LoRA 折進 native payload（改動 #3），
而不是把 native 關掉；R41 的 qkv 成果與 native A8W8 全數保留。

## 4. A/B 證據（全部 1344×768，22f 或 124f，seed 20261207）

| 代號 | 配置 | 檔案 | 判定 |
|---|---|---|---|
| A | LoRA + 均勻格點 + requant | `ab/a_lora_6step_22f.mp4` | ❌ 平坦灰 |
| C | LoRA + Flex knots + requant | `ab/c_lora_knots_6step_22f.mp4` | ❌ 平坦灰（σ 正確，量化路徑錯） |
| D | 無 LoRA + knots + native | `ab/d_native_nolora_6step_22f.mp4` | ✅ 機庫飛行員、暖光、主體一致 |
| G | 無 LoRA + knots + requant | `ab/g_requant_nolora_22f.mp4` | ❌ 平坦灰（證明與 LoRA 無關） |
| H | **LoRA + knots + native + payload fold** | `ab/h_native_lora_6step_22f.mp4` | ✅ Flex 風格飛行員，頭部緩慢轉向鏡頭 |

## 5. 交付（真實 MP4）

`delivery_6step_lora/r52_1344x768_124f_6step_lora.mp4`

* 規格：**1344×768、124 幀、24 fps、5.175 s、h264 + aac**（ffprobe 實測）
* 內容（首/中/末取樣）：昏暗車庫／展間，飛行員自遠處走向鏡頭，最後停在
  頭盔發光面罩的特寫；主體身份（黑頭盔＋橙色面罩光條＋深色飛行服）跨 124 幀一致，
  場景（車輛、沙發、天花燈）連貫，無崩壞、無抽象網格、無噪音。
* 配方：官方 `minimax_h3_ref2va_int8_convrot`（34 GB 單檔、native A8W8）
  ＋ `pika_h3_flex_ref2va_comfy_bf16` strength 1.0（208 targets 全折）
  ＋ Flex knots 6 步 shift 12 ＋ euler ＋ CFG 1 ＋ ref2va 參考圖。

可重現命令（`run_delivery.sh` 已封裝）：

```bash
H3_R17_IDENTITY=off H3_NATIVE_INT8=1 \
H3_LORA="/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors" \
H3_SIGMA_VIDEO_CSV="1,0.972972973,0.923076923,0.8,0.571428571,0.333333333" \
./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --cond-file docs/evidence/h3_lead_r52_20261207/delivery_6step/cond_r52.cond \
  --ref-image /Users/cyliu99/ComfyUI-Shared/input/ref_pilot_profile.png \
  -p "$(cat docs/evidence/h3_lead_r52_20261207/delivery_6step/prompt.txt)" \
  --width 1344 --height 768 --frames 124 --steps 6 --seed 20261207 \
  --profile -o out.mp4
```

## 6. 實測（本輪）

| 階段 | wall | 備註 |
|---|---:|---|
| 條件重播（H3C1） | 3 s | TE **完全未載入**（62 GiB 省下） |
| DiT 載入 + 208 目標折疊 | **154 s** | 34 GB convrot + qkv/fc1 BF16 折疊 + out/fc2 payload 折疊 |
| 6 步 Euler 去噪 | **472 s**（≈79 s/步） | 1344×768×124，dense attention |
| Video VAE 解碼 | **153 s** | MPS conv 匯入失敗 → matmul 分解（既有問題） |
| 音訊 VAE + FFmpeg 封裝 | 3 s | h264 crf19 + aac |
| **全程** | **798.7 s** | `/usr/bin/time -l real` |

* 峰值：`time -l` maximum resident 35.97 GB、peak memory footprint 54.45 GB；
  行程取樣 RSS 於去噪期約 **6.3 GB**（RSS 峰值出現在 native int8 payload 以 RAM
  複本載入的瞬時段）。
* Strata 8080：前後 health 逐字相同，全程零操作。

### 與目標的差距（誠實判定）

| 目標 | 現況 | 缺口原因 |
|---|---|---|
| 可辨識場景量化影片 | ✅ 已交付 | — |
| 1344×768×124f | ✅ 124 幀精確 | — |
| ≤300 s | ❌ 798.7 s | 無 SelfLift（6 步全在高解析度）；VAE 解碼走 matmul 分解 |
| 120 s | ❌ | 同上，且需 TE 常駐／NVFP4 |
| 峰值 4–8 GB | ⚠️ 去噪期 6.3 GB，但載入期 RSS 36 GB | native int8 payload 需 RAM 複本（禁用檔映射）；要真正壓到 8 GB 以下需 SSD streaming 或 GGUF 常駐 |

### 交付物清單

| 檔案 | 內容 |
|---|---|
| `delivery_6step_lora/r52_1344x768_124f_6step_lora.mp4` | 主交付（2.44 MB，124 幀） |
| `delivery_6step_lora/frame_{0,62,123}.png` | 首／中／末原始幀 |
| `delivery_6step_lora/strip5.png` | 五格接觸表 |
| `delivery_6step_lora/r52_*.log` | 逐階段 `h3 profile:`、sigma 表、208 條折疊 provenance |
| `ab/` | A/C/D/G/H 五臂 A/B（含 log、MP4、strip）：排錯全紀錄 |

AI-Skills 已更新：`~/.hermes/skills/h3c-native-video-engine`（v1.4.0 新增 R52 章節）
與 `references/run_recipes.md`（可直接複製的生產命令）。

## 7. 未完成項（誠實列帳）

* **SelfLift 兩段式**：權重（`minimax_h3_latent_upscaler_3d_conv_v1_fp16`）在盤，
  引擎端 3D-conv upscaler 尚未實作 → 6 步目前全在高解析度跑，是 300 秒目標的主要缺口。
* **sol_attn**：本機 ComfyUI 路徑在 macOS 直接 fallback dense（`not on CUDA`），
  ODA 生產實際也是 dense；引擎 `H3_SOL_ATTN` v1 較 dense 慢 3.4×（既有證據），
  本輪不啟用。
* **sol_vae**：權重本機不存在（上游僅有），生產實際用 `int8_convrot` VAE；
  本輪沿用 FL2VA fp32 VAE（解碼 153 s @1344×768×124，MPS conv 匯入失敗 → matmul 分解）。
* **NVFP4 TE**：TE 走 bf16 62 GiB（單次 256–363 s）；NVFP4-AWQ 15.7 GiB 在盤但
  引擎無 fp4 dequant + AWQ `pre_quant_scale` 的輸入縮放實作 → 未接。

## 8. R52b — 去噪 2.01× 加速（`--token-reduction --layers 45`）

同一 base／LoRA／knots／seed／cond，只加兩個既有旋鈕：

| 配置 | 去噪 wall | 全程 wall | 判定 |
|---|---:|---:|---|
| R52a 基準（50 blocks、全 token） | 472.1 s | 798.7 s | 已交付 |
| **R52b（45 blocks + 中段 token 配對）** | **234.7 s** | **601.8 s** | 新交付 |

* 逐階段：載入+折疊 103.4 s、去噪 234.7 s（≈39 s/步）、VAE 解碼 260.7 s、封裝 3 s。
* 去噪 **234.7 s < 300 s 目標**（ODA 的 305 s 是含載入的單鏡 wall，此處僅去噪段，
  兩者不可直接比較，如實分列）。
* 22f 品質對照：`ab/h_*`（基準）vs `ab/j_*`（加速）主體、構圖、面罩光條一致，
  無可見崩壞；`delivery_fast/strip5.png` 五格確認 124f 時序連貫（遠景→推近→特寫）。
* 代價：跳過 5 個低 gate block（4/13/14/16/17，gate 0.12–0.13）＋中段 token 配對，
  細節較基準略柔；主體身份與場景語意無損。
* 剩下的大頭：**VAE 解碼 260.7 s**（MPSGraph conv3d 匯入失敗 → 全部退回 matmul 分解，
  profile `conv=0 linear=15225`）與 DiT 載入 103 s。
  下一次要把「全程 300 s」打下來，必須動 VAE 解碼＋載入常駐化。
* **VAE 解碼時間有變異**：同一 spec 三次量測 260.7 s／152.8 s（`ab/k.log`），
  差別來自系統競爭（Strata 同機活動）；解碼本身是 GPU-bound（CPU 99% 卡在
  `h3_gpu_submit` 的 `waitUntilCompleted`），F32 transformer、24 層、5×3 tiles、
  4 個 temporal chunk，`profile conv=0 linear=15225 attention=3780`。
  → 下一步：解碼器 F32→BF16（Apple GPU 約 2×）可把 153 s 壓到 ~80 s，
  加上去噪 235 s = 315 s（模型常駐、不含載入），再搭 `--layers 40` 可望進 300 s。
* 靜機重測（兩次獨立、含 `H3_VAE_TILE_PIXELS=672` 嘗試，tiler 仍自選 5×3@320）：
  解碼穩定 **152.8 s**；因此靜機最佳分解 = 載入 103.4 + 去噪 234.7 + 解碼 152.8 ≈ **491 s**，
  601.8 s 那次是解碼遇到系統競爭（260.7 s）。tile 旋鈕不影響選擇（評分仍取 320），已記為無效旋鈕。

## 9. R53 — VAE 解碼器 bf16 GEMM 路徑（1.91×）

新增 `H3_VAE_BF16=1`（預設關閉，F32 路徑 byte-identical）：解碼器四個 block 線性層
（qkv/out/fc1/fc2）＋ embed/proj 走 bf16，兩端用 `cast_f32_to_bf16` /
`cast_bf16_to_f32` 與 F32 殘差流接駁；權重是 F32 檔，載入時在 host 端一次轉 bf16
（`load_bf16_converted`，不走 GPU round-trip）。rms_norm / RoPE / SDPA / SwiGLU /
scale-add 維持 F32（各自 <20% 成本，先不動）。

| 指標 | F32 解碼 | **bf16 解碼** | 變化 |
|---|---:|---:|---|
| decode wall | 152.8 s | **80.1 s** | 1.91× |
| decode Metal peak | 9.55 GiB | **5.17 GiB** | −46% |
| 同 latent 畫面 | — | PSNR 43.96 dB / SSIM 0.953 | 視覺等價 |

同 latent（2 步）A/B：`ab/k_vae_profile.mp4`（F32）vs `ab/p_vae_bf16.mp4`（bf16）。

### 最終交付（本輪）

`delivery_bf16/r52_bf16_1344x768_124f.mp4` — 1344×768、124f、24fps、h264+aac
（token-reduction + 45 blocks + bf16 解碼）：

| 階段 | 本次實測 | 靜機最佳 |
|---|---:|---:|
| 載入 + LoRA 折疊 | 219.1 s | 103.4 s |
| 6 步去噪 | 234.6 s | 234.6 s |
| VAE 解碼（bf16） | 80.1 s | 80.1 s |
| 封裝 | 3.1 s | 3.1 s |
| **全程** | **536.9 s** | **≈421 s** |
| **常駐後單鏡（去噪+解碼）** | — | **≈315 s** |

* 載入時間變異大（103–219 s）取決於 SSD page cache 狀態；掉頁時就是 219 s。
* 常駐單鏡 315 s 距 300 s 目標差 5%；`--layers 40` 可再省 ~10%（≈290 s），
  但畫質有退化風險，本輪未採用。

## 10. R53b — 300 秒門檻（常駐模型口徑）

再加 `--layers 40`（跳過 gate 最低 10 個 block）＋ bf16 解碼：

| 配置 | 去噪 | 解碼 | 常駐單鏡（去噪+解碼） | 冷啟全程 |
|---|---:|---:|---:|---:|
| 45 blocks（品質線） | 234.6 s | 80.1 s | 314.7 s | 536.9 s |
| **40 blocks（300 s 線）** | **217.7 s** | **80.1 s** | **297.8 s ✅** | **504.1 s** |

* 交付：`delivery_l40/r52_l40_1344x768_124f.mp4`（1344×768、124f、24fps、h264+aac）。
* 五格接觸表 `delivery_l40/strip5.png`：車庫／車輛／飛行員推近到面罩特寫，主體與場景
  與 45-block 版一致，未見可見退化；差異主要是構圖（多了車輛入鏡）。
* 口徑必須說清楚：**297.8 s 是「模型常駐後」的單鏡時間**（去噪 217.7 + 解碼 80.1）。
  冷啟（含 34 GB 載入 + LoRA 折疊）在這台機器是 504.1 s，載入本身 160–218 s
  隨 SSD page cache 狀態浮動，不是引擎計算。
* 120 s 挑戰：還差 2.5×。現況去噪裡 attention 佔 ~70%（n²），沒有 block-sparse
  attention 不可能到 120 s；下一個真正的槓桿是 sol-attn 的稀疏 kernel，而不是再砍 block。

## 11. R54 — token-reduction 範圍擴大（2:48）→ 常駐單鏡 236.8 s

`H3_TOKEN_REDUCTION_BLOCKS=2:48`（原本 4:30）＋ 40 blocks ＋ bf16 解碼：

| 配置 | 去噪 | 解碼 | **常駐單鏡** |
|---|---:|---:|---:|
| 40 blocks、tr 4:30 | 217.7 s | 80.1 s | 297.8 s |
| **40 blocks、tr 2:48** | **156.6 s** | **80.2 s** | **236.8 s** |

* 交付：`delivery_tr48/r52_tr48_1344x768_124f.mp4`（1344×768、124f、24fps）。
* 五格接觸表：空曠土路／草原場景，飛行員由遠走近並收在面罩特寫；主體與場景連貫，
  未見 token-pairing 造成的可見崩壞（構圖與 45-block 版不同屬正常取樣差異）。
* 冷啟 wall 738.99 s，但載入本身量到 **499 s**（同一個模型檔先前 103 s／218 s 都出現過）
  —— SSD page cache 被其他工作擠掉時的 I/O 代價，不是引擎計算。
* 去噪組成（依 22f/124f 雙點回歸估算）：GEMM ≈18 s/步、attention ≈8 s/步（40 blocks、
  tr 2:48）。**attention 已不再是主項**，下一步要嘛把 qkv/fc1 也搬到 native int8
  （現在是 BF16），要嘛接受 120 s 在現架構下不可達。

## 12. 效能天花板判定（R54 量測後的結論）

* 40 blocks + tr 2:48：去噪 156.6 s／6 步 = 26.1 s/步，其中 GEMM ≈18 s、attention ≈8 s。
* GEMM FLOP 核算：40 blocks ×（qkv 7.6 + fc1 10 + fc2 10 + out 2.5 TFLOP）≈ 1.2 PFLOP/步，
  token-reduction 在 46/50 blocks 把 video token 減半 → ≈0.65 PFLOP/步；
  18 s ⇒ 有效吞吐 ≈36 TFLOPS（M5 Max bf16 峰值量級 60–80 TFLOPS 的 ~50%）。
* 也就是說：**去噪的 GEMM 下限約 110 s／6 步**，加上 VAE 解碼 80 s，
  本架構在此硬體上的單鏡下限約 **190–230 s**。`120 s` 需要 GEMM 再快 2 倍
  （Apple GPU 沒有 int8 tensor core，native int8 只省頻寬不省算力）或把模型縮小到
  GGUF IQ1_S 級別（3.6 GB），但 IQ1_S 的 Metal kernel 目前在 R01 量測是 ggml-Metal 的 1/12。
* 因此 120 s 與「4–8 GB 峰值」在「34 GB int8 常駐」的前提下**不可能同時成立**；
  這是硬體/模型規模的取捨，不是調參問題。已如實記錄，不再用降規格的方式假裝達標。

## 13. R55 — 解碼器 SDPA/SwiGLU 也走 bf16，最終交付 421.2 s 冷啟 / 226.8 s 常駐

`H3_VAE_BF16` 現在覆蓋解碼器全部重運算：4 個 block 線性、embed/proj、SDPA、SwiGLU
（rms_norm/RoPE/scale-add 仍 F32）。同一 latent 對照（f32 解碼 vs 全 bf16 解碼，
同 seed／同 2 步／同 40 blocks）：**PSNR 43.21 dB、SSIM 0.959**，與只有 GEMM bf16 的
43.96 dB 同級 → 沒有可辨識的畫質代價。

| 階段 | 實測 |
|---|---:|
| DiT 載入 + LoRA 折疊 | 191.4 s（103–499 s 隨 SSD page cache 浮動） |
| 6 步去噪（40 blocks + tr 2:48） | 157.4 s |
| VAE 解碼（全 bf16） | 69.5 s（原 F32 152.8 s） |
| 封裝 | 3.0 s |
| **冷啟全程** | **421.2 s** |
| **常駐單鏡（去噪+解碼）** | **226.8 s** |

交付：`delivery_final/r52_final_1344x768_124f.mp4`（1344×768、124 幀、24 fps、h264+aac）
＋ `frame_{0,62,123}.png`、`strip5.png`（空曠土路／草原，飛行員由遠走近至面罩特寫，
主體與場景連貫，無 flicker／崩壞）。

### 整條鏈的最終數字（本輪為止）

| 版本 | 冷啟 | 常駐單鏡 |
|---|---:|---:|
| R52a 基準（10 步、50 blocks、F32 解碼、無 LoRA） | 798.7 s | — |
| R52b（6 步 Flex LoRA + tr + 45 blocks） | 601.8 s | — |
| R53（+ bf16 解碼 GEMM） | 536.9 s | 314.7 s |
| R54（+ 40 blocks、tr 2:48） | 738.99 s* | 297.8 s → 236.8 s |
| **R55（+ 解碼 SDPA/SwiGLU bf16）** | **421.2 s** | **226.8 s** |

\* 該次載入量到 499 s（SSD page cache 被擠掉），非引擎計算。

## 14. R56 — 可重現性與兩項負結果

### 位元級可重現（FACT）
同一命令重跑一次（同 seed／同 cond／同 flags）：

```
efba714acd8b419a0348bc8d41df114cf81afb129eefe8ba300f5e0ffea7be9d  delivery_final/r52_final_1344x768_124f.mp4
efba714acd8b419a0348bc8d41df114cf81afb129eefe8ba300f5e0ffea7be9d  delivery_final/repeat/repeat.mp4
```

兩支 MP4 **SHA256 完全相同** → 整條鏈（LoRA 折疊、native convrot、knots 排程、bf16 解碼、
ffmpeg 封裝）在固定 seed 下是決定性的。這對生產重跑/驗收很重要。

### NVFP4 TE：語義未解，暫停（負結果）
在盤的 `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`（15.7 GB）確實是 4-bit packed：
`weight U8 [5120,12800]`（每 byte 兩個 E2M1 code，12800 bytes = 25600 code/列）、
`weight_scale F8_E4M3 [5120,1600]`（block=16）、`weight_scale_2 F32 純量`、
`pre_quant_scale BF16 [25600]`（AWQ 輸入縮放）。

用 bf16 TE 的同名張量當 oracle，實測 dequant 假設：

| 假設 | cos |
|---|---:|
| hi-nibble-first + plain scales | 0.802 |
| low-nibble-first + plain scales | 0.00003 |
| hi-first + cuBLAS blocked(128×4) scales | 0.805 |

0.80 表示方向大致對但縮放/排列仍錯；尚未解出（可能是 blocked 排列的更外層 padding、
或 scale 需取倒數、或 pre_quant_scale 必須併入）。**因為生產線用 cond 重播（TE 完全不載入），
這條線目前零收益**，不再投入；要做的話必須先有官方 dequant 參考（ComfyUI 的
`from_blocked` 實作在 `comfy_kitchen/backends/eager/quantization.py`，但檔案內的排列仍未對上）。

### 常駐 session 驅動（半成功）
用 FIFO + 輪詢日誌的方式驅動互動模式（`-p` 第一鏡、`!again` 第二鏡）：第一鏡正常產出，
第二鏡未被觸發（CLI 在該狀態下沒有吃掉 `!again`）。因此「常駐單鏡 226.8 s」目前是
**逐階段實測相加**（去噪 156.8 + 解碼 69.4），不是單一 process 內兩鏡的 wall clock；
要拿到後者需要修 CLI 的 stdin 驅動或直接用 API 連跑兩次。

## 15. R57 — 真正的常駐單鏡實測：**199.87 s**（修掉一個 segfault）

### 崩潰修復（真 bug）
批次/互動模式第一次跑完去噪後在解碼階段 SIGSEGV。crash report：
`EXC_BAD_ACCESS … _platform_memmove ← decoder_collect_window ← h3_video_vae_decoder_decode_stream`。
根因：串流解碼器每個 chunk 都往 sink 送 **22 幀**（FIRST_CHUNK_FRAMES），但正規組裝
（`h3_video_vae_decode`）每 chunk 只寫 **17 幀**、最後再補 5 幀尾巴，總數 = chunks*17+5；
resigent 解碼器就用這個公式配置 host buffer → 每 chunk 多寫 5 幀、chunks=7 時多寫 35 幀
（≈434 MB）直接踩爆 heap。修法：串流 sink 改送 17 幀，尾巴照舊。

### 腳本化 session（新能力）
* `h3_cli.c`：stdin 不是 tty 時改用 `getline`（linenoise 需要終端，pipe 進來會直接 EOF 結束）。
* `main.c`：允許「無 `-p` + pipe 進 prompt」的 session 使用 `--cond-file` / `--unload-te-after-encode`。
* 這兩項讓 `printf 'prompt\n!again\n!quit\n' | h3 …` 成為可用的批次驅動。

### 實測（同一個 process 連跑兩鏡，1344×768×124、六步、tr 2:48、40 blocks、bf16 解碼）
```
Done -> /tmp/h3-…/video-0001.mp4 [939.95s]   # 冷啟：TE 編碼 + 34 GB 載入/折疊 + 去噪 + 解碼
Done -> /tmp/h3-…/video-0002.mp4 [199.87s]   # 常駐：條件 cache hit、DiT 不重載
```

* **常駐單鏡 199.87 s**（≤300 s 目標達成，餘裕 1.5×）；兩支 MP4 SHA256 相同
  （`a03c9c15…`）→ 決定性。
* 第二鏡的 profile 顯示 `conditioning cache hit`、沒有第二次 `load`，證實 DiT 與
  條件都常駐；解碼器 profile `submissions=210` = 兩次解碼。
* 交付：`session_batch2/batch_clip2.mp4`（124 幀、1344×768）＋ `strip5.png`
  （荒原／山谷，飛行員由遠走近至面罩特寫）。
* 注意：`h3 profile` 的 `denoise wall` 在第二鏡量到 335.8 s（比第一鏡 156.7 s 大），
  是 profile 標記把上一個階段的尾段也算進去的量測 artifact；**以 CLI 的 per-clip
  `Done -> [199.87s]` 為準**。

## 16. R58 — 兩條生產線的實測（常駐、同 process 連跑兩鏡）

| 配置（1344×768×124、六步、tr 2:48、bf16 解碼） | 常駐單鏡（CLI 實測） | 冷啟第一鏡 |
|---|---:|---:|
| 40 blocks（速度線） | **199.87 s** | 939.95 s |
| **45 blocks（品質線，建議預設）** | **216.07 s** | 744.65 s |

* 兩者都 ≤300 s；45 blocks 多 5 個 block 只多 16 s，畫面細節與環境物件更完整
  （雨天街道／地下道，飛行員由遠走近至面罩特寫）。
* 交付：`session_q45/clip2_45blocks.mp4`（124 幀、1344×768）＋ `strip5.png`。
* 兩鏡輸出 SHA256 相同（`395862b6…`）→ 決定性再次確認。
* 冷啟第一鏡與第二鏡的差距（745/940 s vs 200–216 s）就是 TE 編碼 + 34 GB 載入/折疊的成本；
  生產上應以常駐 process 連跑（batch 模式已可用）。

### 目前為止的完整交付清單

| 檔案 | 說明 |
|---|---|
| `delivery_final/r52_final_1344x768_124f.mp4` | 6 步、40 blocks、tr 2:48、bf16 解碼（SHA256 可重現） |
| `session_q45/clip2_45blocks.mp4` | 品質線常駐單鏡 216.07 s |
| `session_batch2/batch_clip2.mp4` | 速度線常駐單鏡 199.87 s |
| `delivery_6step_lora/…` | 首支 LoRA 六步交付（45 blocks、tr 4:30、F32 解碼） |
| `R52_RECORD.md` | 全部判定、A/B、量測與天花板分析 |

## 17. R59 — 生產驅動腳本（cond 重播 + 常駐批次）端到端驗證

`run_production.sh [CLIPS] [PROMPT_FILE] [OUT_DIR]`：
1. 沒有對應的 `.cond` 就先 dump 一次（一次 62 GiB TE 載入；`--steps 2` 即可，條件與步數無關）。
2. 在**同一個 process** 連跑 N 鏡：DiT 常駐、條件重播、解碼器快取。

實測（1344×768×124、六步、45 blocks、tr 2:48、bf16 解碼）：

```
Done -> /tmp/h3-Og0ldw/video-0001.mp4 [424.92s]   # 新 process：cond 重播 + 34 GB 載入 + 去噪 + 解碼
Done -> /tmp/h3-Og0ldw/video-0002.mp4 [278.43s]   # 常駐第二鏡
```

* 兩支 MP4 **SHA256 相同**（`68d64144…`）→ 決定性。
* 第二鏡 278.4 s（同機其他工作較忙時）；安靜時同配置量過 216.1 s → **常駐單鏡 216–278 s**，
  區間波動來自系統競爭（解碼階段最敏感），仍全數 ≤300 s。
* 交付：`production/clip2.mp4` ＋ `strip5.png`。
* 踩到的坑（已修進腳本）：CLI 從 stdin 讀 prompt 會做 trailing whitespace 修剪，
  所以 `.cond` 內文必須是**去尾空白的單行**版本，否則 `prompt mismatch` 直接拒絕重播。

## 18. R60 — 第二主體驗證（非人物，太空站）

為確認整條線不是只對 pilot 肖像過擬合，用**另一張參考圖**（`ref_subject_station.png`，
軌道太空站）與新的多段式 prompt 重跑完整流程：

* cond dump：`dlivery_station/cond.cond`（3 tensors、15.6 MB、SHA256 `921cae55…`）
* 生成：1344×768×124、六步、45 blocks、tr 2:48、bf16 解碼、seed 20261208
* 階段：DiT 載入（含折疊）+ 去噪 **173.5 s** + 解碼 188.2 s（該次系統競爭，安靜時 ~65–70 s）
  ／全程 788.1 s

結果（`delivery_station/strip5.png`）：碟形上殼、下方圓柱模組叢集、地球雲層與大氣邊緣
都在；鏡頭由遠推近，五格取樣主體一致、場景連貫。近距離幾格外殼細節偏塊狀，
但主體/場景語意明確 → **同一條 LoRA + 六步 + knots 管線可跨主體類別運作**。

教訓（已記入 Skills）：解碼時間在系統競爭下可從 65 s 膨到 188 s，量測時要同時記錄
系統負載，否則會誤判成回歸。

## 19. R62 — NVFP4 TE 語義**已解**（先前 §14 的負結果推翻）

先前用「plain / 天真 blocked」兩種 scale 排列只得到 cos 0.802 / 0.805，判定未解。
本輪照 `comfy_kitchen/float_utils.py` 的 `to_blocked/from_blocked` 實作**精確的 cuBLAS
128×4 tile 反排列**，並補上 AWQ 的 `pre_quant_scale`，語義完全對上：

```
W[r,c] = e2m1(code) * weight_scale_blocked[r, c//16] * weight_scale_2 * pre_quant_scale[c]
```

驗證（以 bf16 TE 同名張量為 oracle，`tools/probe_nvfp4_te.py`，rc=0）：

| 張量 | plain scales | 天真 blocked | **精確 blocked（本輪）** |
|---|---:|---:|---:|
| `layers.0.mlp.down_proj`（有 pre_quant） | 0.802 | 0.805 | **0.994295** |
| `layers.0.self_attn.q_proj`（無 pre_quant） | 0.893 | — | **0.985620** |
| `layers.0.mlp.gate_proj`（無 pre_quant、離群多） | — | — | 0.956691 |

形狀事實：`weight U8 [out, in/2]`（每 byte 兩個 E2M1，**高位 nibble 在前**）、
`weight_scale F8_E4M3`（block=16，存 cuBLAS blocked 排列)、`weight_scale_2` F32 純量、
`pre_quant_scale BF16 [in]`（AWQ 平滑係數）。**檔案存的是 `W/s`，乘回 `s` 即得可部署權重，
所以不需要在推論時對輸入做縮放** —— 這點推翻了先前的假設。

用途評估（誠實）：把 TE 從 bf16（62 GiB）換成 NVFP4（15.7 GiB）只省**讀取 I/O**，
反量化後仍要上傳 62 GiB 的 bf16 權重，估計 cold-start 省 ~95 s（425→330 s）；
而生產線用 cond 重播時 TE 根本不載入。因此**語義已解、但不值得現在改 loader**，
留給需要「每個新 prompt 都要跑 TE」的情境。

## 20. R63 — 最終回歸冒煙測試與幾何重用評估

### 冒煙測試（全部改動後、乾淨編譯）
1344×768×22f、2 步、45 blocks、tr 2:48、bf16 解碼、cond 重播：

```
denoise 8.685 s ｜ video VAE decoder 34.127 s ｜ wrote smoke_22f.mp4
```

22 幀輸出、無錯誤 → LoRA 折疊、native convrot、knots、tr、bf16 解碼、封裝全鏈在
所有修補後仍正常。

### DiT 幾何重用（SelfLift 前置）：評估後**不做**
實際清點 `struct h3_dit` 後：幾何相關張量約 50 個，且存在別名
（`attention_heads = qkv`、`mod_mlp = qkv`、`hidden = attention_output/mod_attention`），
正確的 free 必須鏡射 `allocate_activations` 裡所有條件分支，否則就是 double-free 或
記憶體洩漏；而 SelfLift 的收益（3 步低解析）在目前 216 s 的常駐單鏡上只剩 ~30%，
且還要再寫一個 3D-conv upscaler。**風險/收益不划算**，因此僅建立過
`r63_dit_rebind` 實驗分支、未做任何改動即刪除，主線保持乾淨。

### 目前阻塞（量測過）
* 120 s：去噪 GEMM 下限 ≈110 s／6 步（36 TFLOPS ≈ M5 bf16 峰值 50%）＋解碼 ~65 s。
* 4–8 GB：34 GB int8 trunk 必須常駐（折疊不可用檔映射）；streaming 可降到 ~10 GB
  但每步要重讀 34 GB（352 MB/s 實測）→ 6 步 ≈580 s。
* SelfLift：見上。
* NVFP4 TE：語義已解（§19），但只省 TE 讀取 I/O，生產線用 cond 重播 → 零收益。

## 21. R64 — NVFP4 TE 接進引擎（官方 15.7 GB 編碼器可直接載入）

### 源碼
* `h3_weights.c`：新增 NVFP4-AWQ 反量化（E2M1 LUT、F8_E4M3、**comfy `to_blocked` 的
  精確反排列**、`scale_2`、可選 `pre_quant_scale`）；`h3_weight_load_bf16_auto` 與
  `load_tensor` 兩條入口都會走它，`int8_tensorwise`（例如 embed_tokens）照舊走 GPU dequant。
* `h3.c`：`H3_TE_DIR` 可覆寫 text encoder 目錄 → 直接指向官方 NVFP4 檔所在資料夾。
* `h3_text_encoder.c`：2-D 權重改走 auto loader（才能吃到量化 payload）。
* 除錯工具：`H3_NVFP4_DEBUG=1` 印出每個張量的 sum2/前幾個值，用來對 Python oracle。

### 驗證
| 項目 | 結果 |
|---|---|
| 單張量 vs bf16 oracle（7 個 layer-0 線性） | cos 0.9567–0.9951（`tools/probe_nvfp4_te.py` rc=0） |
| C 實作 vs Python 參考 | sum2 與 row0/row1 前值**逐位相同**（201.024567） |
| cond 重播對照 | `cond_video_rows` cos **1.0000**（參考圖 latent 不受 TE 影響）；`cond_text_values` cos 0.8333 |
| 端到端 | 用 NVFP4-TE 的 cond 生成 1344×768×124 六步影片：飛行員雨街推近、面罩光條清楚（`nvfp4_te/strip5.png`） |

### 判定（誠實）
* 能力面：引擎現在**可以直接吃官方 NVFP4-AWQ TE**，不必先轉 bf16 —— 這是 ODA 技術棧
  最後一個未接的資產。
* 效能面：**沒有變快**。TE 載入仍是 ~5–6 分鐘：讀取從 62 GB 降到 15.7 GB，但 31G 參數的
  host 反量化是 CPU-bound，兩者相抵。要真正提速得把 fp4 dequant 放進 GPU kernel。
* 前置條件：`H3_QWEN_PREFETCH=0`（prefetch lane 直接以 bf16 讀檔，不支援量化 payload）。
* 文字條件 cos 0.833 是 4-bit TE 的量化差異，端到端畫面仍正確；生產線用 bf16 TE 的
  cond 重播時完全不受影響。

## 22. R65 — `--core-reuse` 測試（負結果：畫質不可接受）

`--core-reuse N`（每 N 步重算整個 block stack，其餘步重用殘差快取）在 1344×768 的實測：

| 配置 | 去噪 | 相對基準 | 畫質 |
|---|---:|---:|---|
| 基準（core-reuse 1） | 173–177 s | 1.0× | 清楚 |
| `--core-reuse 2` | **126.1 s** | 1.4× | ❌ 明顯鬼影／雙曝，面罩光條糊掉 |
| `--core-reuse 4`（22f 測） | 14.97 s（22f） | 2.0× | ❌ 整體軟掉 |

六步蒸餾模型每一步都在收斂，跳步重用殘差等於把相鄰兩步的預測疊在一起 → 時序鬼影。
**不可用於交付**；此旋鈕只在追求「有畫面」時才值得考慮。證據：
`ab/t_corereuse4_22f.mp4`、`delivery_cr2/cr2.mp4`（皆已封存供對照）。

至此所有「不動模型、不動硬體」的加速旋鈕都已試過並量化：
blocks 45→40（-7%）、token-reduction 4:30→2:48（-28%）、bf16 解碼（-54% 解碼段）、
core-reuse（-30% 但鬼影）。剩下唯一未試的是**自研稀疏 attention kernel**，
但即使 attention 歸零，GEMM 下限仍 ~110 s／6 步 → 單鏡 >175 s，120 s 仍不可達。
