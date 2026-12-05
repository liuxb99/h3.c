# R01 — 之前 Mac 在 Strata 常駐時成功生成 MV 圖片的技術棧（已核對實證）

Date: 2026-12-06 ~07:0x CST. Branch lead_r40 (worktree wt-h3c-lead, base mi04_h3unified 7a50668).
方法：本機歷史專案 + AI-Skills + 實際檔案 + 當場復現，不採信任何未驗證回報。

## 一、結論：當時成功的圖片技術棧（FACT，多源交叉）

| 項目 | 內容 | 證據 |
|---|---|---|
| 推理程式 | **Draw Things**（原生 Mac app）社群版 gRPC 服務 + `draw-things-cli`（`/opt/homebrew/bin/draw-things-cli`） | `~/.hermes/skills/media/song-to-mv/scripts/gen_keyframes.sh`、`references/imagegen-speed-modes.md` |
| 圖片模型 | **FLUX.3 Image Klein `flux_3_klein_q8p.ckpt`**（5.90 GB，q8 量化） | `~/models/drawthings/flux_3_klein_q8p.ckpt`（在盤） |
| 文字編碼器 | **Qwen3-VL-4B-Instruct `qwen_3_vl_4b_instruct_i8x.ckpt`**（4.42 GB，i8x） | 同上目錄（在盤） |
| VAE | flux_2 VAE f16（168 MB） | `flux_2_vae_f16.ckpt` |
| 取樣 | 16 步、1344×768、seed=base+i、負面提示詞防文字/手/克隆臉 | gen_keyframes.sh（QUALITY 模式） |
| 角色一致性 | `--image turnaround.png --image face.png`（Klein 參考圖編輯） | chihe-wanle kf_gen.sh |
| Metal 方式 | Draw Things 原生 Metal 引擎（量化權重駐 Metal，內建 kernel 內解量化；無整檔 FP16 展開） | imagegen-speed-modes.md 實測表 |
| 常駐服務 | gRPC daemon（port 7859，免開 GUI），首張 +19s 載入，之後 **15.1s/幀**；server 閒置 footprint ~0.7GB（Metal wired 另計） | 同文檔 |
| 載入/卸載 | load-once 常駐；冷啟動 fallback 17.1s/幀（每張重載 ~2s） | 同文檔 |
| 記憶體峰值（復現實測） | 模型常駐 ≈10.5 GB 量化權重（Metal）；系統 swap +2.06 GB（18.91→20.97 GB） transient，跑完釋放回 | 本輪 swap_before/after |
| Strata 調度 | Strata 8080 完全未動；健康檢查前/後逐字相同 | strata_before/after.json |

## 二、當場復現（R01 驗收）

命令（冷啟動 fallback 模式；原 gRPC daemon binary 已被清理，無需重下載任何模型）：

```
draw-things-cli generate --model flux_3_klein_q8p.ckpt \
  --models-dir ~/models/drawthings \
  --prompt "A graceful woman in white hanfu slowly turns her head to glance back over her shoulder under moonlight, a drifting cloud half hides the moon, serene poetic guofeng night mood, cinematic film still, dramatic light, no readable text" \
  --steps 16 --width 1344 --height 768 --seed 3001 \
  -o docs/evidence/h3_lead_r01_20261206/r01_repro_kf04.png
```

結果（FACT）：
- **PASS**：1344×768 PNG（1.42 MB）成功輸出，exit 0。
- 總耗時 24.90s（含模型載入；16 步取樣 avg 1.32s/步）→ 與 2026-11-08 實測表「FALLBACK 冷啟動 17.1s/幀+載入」同量級。
- Strata 8080 health 前後逐字相同；期間 `/health` 全程 200。
- swap used +2.06 GB（總量 20.48→21.50 GB，系統自動擴一個 swapfile）——生成完成後屬可回收穩態，Strata 零影響。

→ **現今環境仍可成功生成圖片；與當時唯一差異 = 記憶體水位更高（swap 19GB 常駐），
技術棧本身無退化。**

## 三、同時期「已成功」的影片棧（背景對照，R03 比較用）

1. **sd.cpp（`~/tools/stable-diffusion.cpp` @e239e4b, Metal build）**：
   - `minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf`(9.05GB) + `qwen3vl_32b-Q4_K_M` TE + video VAE f16。
   - Gate A 17/17 PASS（320×192→1024×576，t2v/i2va/fl2va/ref2va），**peak RSS ~34.5GB，Strata 常駐未停**。
   - 6步 euler、cfg 1.0、sigmas hyperflow-h3-flash-6。GGUF mmap + ggml Metal 量化 kernel（kernel 內解量化）。
2. **FastH3（h3-metal MIT 引擎 `~/AI/h3-metal/`）**：原生 C、int8 ConvRot、MPS/Metal；
   768×448×49→56f 4步 cold 59s、warm 18–27s；RSS ~10GB（Metal 配置不入 RSS）、vmmap TOTAL ~26.5GB；
   **已交付真實 MP4（fox_fasth3_cold.mp4 等 5 支，h264+aac）**。
3. **pi-H3（ComfyUI+piFlow, MPS）**：2-step DWD 864×480×81f 427s，swap 峰值 93–99GB 與 Strata 共存。

## 四、對 h3.c 的架構啟示（R02/R04 輸入）

成功引擎的共通點，逐一對 h3.c 檢查：
1. **量化權重原樣駐 Metal，kernel 內解量化**（DrawThings q8、sd.cpp ggml iq1_s、FastH3 int8）→ h3.c R01 GGUF Metal matmul 已同構（3.64 GiB packed resident）。
2. **TE 與 DiT 分離生命週期**（sd.cpp `--offload-to-cpu`；FastH3 模型載入一次）→ h3.c `--cond-file` 已提供（TE 永不載入）。
3. **VAE 分塊/串流** → h3.c R23 `H3_VAE_LOW_MEM` 已提供（本輪首次在 22f 首片實跑啟用）。
4. 成功引擎都「先能跑通再優化」→ 本輪直接以 22f 六步實跑推進。
