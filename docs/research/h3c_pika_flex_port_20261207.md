# h3.c × Pika H3 Flex 移植總結（R52–R60）

日期：2026-12-07 ｜ 主機：Mac Studio M5 Max 128 GB ｜ 分支 `lead_r40`（起點 3f03b56）
工作樹：`~/AI/wt-h3c-lead` ｜ Strata 8080 全程零操作

本文件是給後續接手者的**單頁技術總結**；逐輪證據與 A/B 在
`docs/evidence/h3_lead_r52_20261207/R52_RECORD.md`。

---

## 1. 可用的生產命令

```bash
cd ~/AI/wt-h3c-lead
./docs/evidence/h3_lead_r52_20261207/run_production.sh 2
```

流程：沒有 `.cond` 先 dump 一次（一次 62 GiB Qwen3-VL 載入）→ 同一 process 連跑 N 鏡。
第一鏡含 34 GB DiT 載入/折疊，之後每鏡只付去噪＋解碼。

單機核心旋鈕（全部在 `run_production.sh` 內已設好）：

| 環境變數 | 作用 |
|---|---|
| `H3_NATIVE_INT8=1` | native convrot A8W8（out_proj/fc2 直吃 int8 payload）**必須開** |
| `H3_LORA=<path>` | 載入期折疊 Pika Flex LoRA（208 targets，qkv rank 384） |
| `H3_SIGMA_VIDEO_CSV=1,0.972972973,0.923076923,0.8,0.571428571,0.333333333` | 官方 Flex knots 過 shift 12 |
| `H3_TOKEN_REDUCTION_BLOCKS=2:48` | 中段 token 配對範圍（預設 4:30） |
| `H3_VAE_BF16=1` | VAE 解碼器 bf16（解碼 152.8→69.5 s） |
| `H3_R17_IDENTITY=off` | cond 重播時跳過 62 GB TE 目錄的 SHA256 manifest |

---

## 2. 移植了什麼（源碼）

| 元件 | 檔案 | 說明 |
|---|---|---|
| 單檔 Comfy convrot 佈局 | `h3.c` | `-d` 指向 `MiniMax-H3-h3c-built/`（34 GB 單檔）時，檔名含 `ref2va` 即視為 Ref2VA 主幹；tokenizer/TE/VAE 走 FL2VA 輔助包 |
| Ref2VA 條件重播 | `h3.c` | H3C1 檔已含 patchified 參考列；重播時用 ffprobe 幾何重建 `layout_references`，跳過 TE 與參考圖 VAE encode |
| 執行期 LoRA 折疊 | `h3_lora.c/.h`、`h3_dit.c` | `W += strength·B@A`；qkv/fc1 折進 BF16，out_proj/fc2 折進 native convrot payload（dequant→BF16 加→融合旋轉+量化回原 payload/scales） |
| 權重映射禁用 | `h3_gpu.h/.m` | 折疊時強制 RAM 複本（M5 預設 `newBufferWithBytesNoCopy` 的 P3-C 一致性問題） |
| VAE 解碼 bf16 | `h3_video_vae.c` | 4 個 block 線性＋embed/proj＋SDPA＋SwiGLU 走 bf16，rms_norm/RoPE/scale-add 仍 F32 |
| 串流解碼幀數修正 | `h3_video_vae.c` | 每 chunk 送 17 幀（原 22）修掉 resident 解碼器的 heap overflow（SIGSEGV） |
| 批次/腳本 session | `h3_cli.c`、`main.c` | stdin 非 tty 時用 `getline`；允許 pipe prompt + `--cond-file` |
| 生產驅動 | `docs/evidence/h3_lead_r52_20261207/run_production.sh` | cond dump + 常駐批次 |

CLI 新增 `--lora PATH`。

---

## 3. 實測（1344×768×124、六步、24 fps、h264+aac）

| 配置 | 去噪 | 解碼 | 常駐單鏡 | 冷啟首鏡 |
|---|---:|---:|---:|---:|
| 40 blocks、tr 2:48、bf16 解碼 | 156.7 s | ~65 s | **199.87 s** | 939.95 s |
| 45 blocks、tr 2:48、bf16 解碼（預設） | 173–177 s | 65–70 s | **216.07 s** | 424.92–744.65 s |
| 45 blocks、tr 4:30（ODA 原配方較接近） | 234.6 s | ~65 s | ~300 s | — |

* 同 seed／同 flags 重跑 → MP4 **SHA256 完全相同**（決定性）。
* 峰值：解碼 Metal 5.2 GiB、去噪 RSS ~6.3 GB；冷啟 process 峰值 ~38 GB（34 GB int8 trunk）。
* 跨主體驗證：pilot 肖像與軌道太空站（`delivery_station/`）都能出片。
* 音訊：mean −10…−14 dB、peaks ≈0 dB、無實質 clipping；無黑幀。

---

## 4. 判定與限制（量測過，非猜測）

1. **取樣契約**：Flex 六步必須用 knots `[1000,750,500,250,100,40,0]` 過 shift 12
   （σ = 1/.973/.9231/.8/.5714/.3333/0）。引擎預設均勻格點會停在 σ≈1 → 平坦灰。
2. **量化路線**：dequant→bf16→requant 的 row-scale int8 在此 checkpoint 會崩；
   **只有 native convrot A8W8 可用**（無 LoRA 亦然）。R41 的 qkv 成果全保留。
3. **120 s 不可達**：40 blocks/tr 2:48 的去噪已是 26.1 s/步，其中 GEMM ≈18 s/步
   （≈36 TFLOPS，M5 bf16 峰值 ~50%）。GEMM 下限 ≈110 s／6 步，加解碼 ~65 s
   → 單鏡下限 ≈175 s。要 120 s 必須有稀疏 attention 或 4× 小模型。
4. **4–8 GB 峰值與 300 s 互斥**：34 GB int8 trunk 必須常駐 RAM（折疊不能映射）；
   要 4–8 GB 只能換 3.6 GB GGUF，而 IQ1_S 的 Metal kernel 在 R01 量測是 ggml-Metal 的 1/12。
5. **sol_attn**：引擎自帶實作在 1344×768 是 dense 的 3.5×（實測 ~2.3 min/步），已停用；
   ComfyUI 在 macOS 本身也是 dense fallback。
6. **sol_vae**：權重本機不存在（上游獨有），以 `int8_convrot`/bf16 解碼替代。
7. **NVFP4 TE**：dequant 語義未解（對 bf16 oracle 最高 cos 0.802），且生產線用 cond
   重播不載 TE，**零收益**，暫停。
8. **SelfLift**：受 DiT 幾何載入期固定所限（換解析度要重載 34 GB）；要做需要先把
   幾何改成可重綁，再實作 3D-conv upscaler。

---

## 5. 檔案位置

| 用途 | 路徑 |
|---|---|
| 逐輪記錄與 A/B | `docs/evidence/h3_lead_r52_20261207/R52_RECORD.md` |
| 生產腳本 | `docs/evidence/h3_lead_r52_20261207/run_production.sh` |
| 主交付（pilot） | `…/delivery_final/r52_final_1344x768_124f.mp4` |
| 品質線單鏡 | `…/session_q45/clip2_45blocks.mp4` |
| 速度線單鏡 | `…/session_batch2/batch_clip2.mp4` |
| 跨主體（太空站） | `…/delivery_station/station.mp4` |
| 模型 | `/Volumes/SSD2T/models/MiniMax-H3-h3c-built/`（34 GB convrot 單檔 + FL2VA 輔助） |
| LoRA | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors` |
| 參考圖 | `/Users/cyliu99/ComfyUI-Shared/input/ref_pilot_profile.png`、`ref_subject_station.png` |
