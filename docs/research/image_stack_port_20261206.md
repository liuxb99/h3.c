# 圖片技術棧審計＋實測基線（2026-12-06）

任務：查明過去「Strata 8080 常駐下成功生成 MV 圖片」的完整技術棧與記憶體機制；當下重建可重現基線；源碼級回答「為什麼圖片能跑、h3.c 影片跑不了」。READ-ONLY＋實測，未觸碰 Strata（pid 55912）。

## 0. TL;DR

- 歷史 MV 圖片主引擎**不是** sd-cli/mflux，而是 **Draw Things（gRPC 常駐服務）+ FLUX.3 klein q8p**，1344×768@16 步 15.1s/幀（skill 實測 2026-11-08）。mflux 為低解析度草稿備援，sd-cli 為批次備援/實驗工具。
- 那些圖片專案（2026-11-15～11-26）**全部早於 rgov 閘門立案（2026-11-28 panic 後）**——圖片從未经閘門，是「成功」的制度性原因之一。
- 閘門全歷史 **0 筆 ADMIT**（2672 gate events：2359 QUEUE + 313 DENY，本次普查）；R18 影片 4h 窗 89Q/8D/0A。當下穩態（Strata pinned wired ~47–49% + swap 卡 19–21GB + avail 8–16%）對 heavy 工作**恆 QUEUE**。
- 源碼結論：h3.c 的 `expand_f32` **不是駐留權重路徑**（IQ1_S 走零複製 packed 直吃 Metal bind，機制與 sd.cpp 的 ggml-metal fused-dequant 同族）。「影片跑不了」主因是**治理對稱性破缺**（圖片从不申報閘門、影片嚴格 wait_admit）＋**影片工作形狀**（多幀 12288-token 序列 × 60 塊 DiT + TE + fp16 VAE 5.2GB）＋系統無 admit 餘裕。

## 1. 歷史技術棧（Strata 常駐下的成功鏈路）

### 1a. 主產線：Draw Things + FLUX.3 klein q8p（FACT）

- 引擎：Draw Things 本機引擎。路徑 A（正式）：gRPC 常駐服務 `gRPCServerCLI-macOS`（`~/.hermes/cache/scratch/perf/`，127.0.0.1:7859，unix socket `/tmp/drawthingsrpc`）+ `draw-things-cli call/launch-server`；路徑 B（兜底）：冷啟動 `draw-things-cli generate --local`。
- 模型：`flux_3_klein_q8p.ckpt` 5.9GB（`~/models/drawthings/`，2026-11-08）；image encoder `qwen_3_4b_8bit_9p`（0.39GB+4.5GB data）；VAE `flux_2_vae` f16 168MB。草稿備援模型 `flux_2_klein_4b_q6p` 3.1GB。
- 參數：1344×768（直式 1080×1440）/16 步/guidance 3.5/seed 固定（跨幀復現）。
- 時測（本機，M5 Max 128GB，2026-11-08）：駐留 gRPC **15.1s/幀**、冷 CLI **17.1s/幀**；「20+ 張連續生成零抖動零 OOM」；idle footprint ~0.7GB（Metal wired 另計）。證據：`~/.hermes/skills/media/song-to-mv/references/imagegen-speed-modes.md`。
- 專案落地（證據路徑）：
  - `doueyuan-20261115-v2/qc/doue-recipe-v2.json` argv：`draw-things-cli generate --local --offline --no-download-missing`，1080×1440/24 步，`alt_engine`=mflux（832×480@50，冷 35s/駐留 30s，峰值 3.3GB，MLX）。
  - `tangshi-shanju-20261115-v1/keyframe-02.receipt.json`：engine `draw_things_flux3_klein_q8p` 1344×768/16。
  - `yuanqu-jihe-20261118-v1/kf_gen.sh`：draw-things-cli `--local`（預設 1440×1080/16 步）。
  - manzhusha（2026-11-26，最後一個圖片專案）。
- Strata 常駐起點：registry `strata` 條目「resident since 2026-11-06, never stopped」（`governor/registry.json`）。2026-10-30 dreamlike sd-cli 批次（25s/張）發生在 Strata 常駐**之前**。

### 1b. 備援與草稿（FACT）

- mflux（Python+Metal/MLX）：`~/models/mflux/FLUX.2-Klein-4B-4bit/`（transformer 2.0G + vae 157M，2026-11-13）；`xinfa951/kf_resident.py` 常駐進程（Flux2Klein quantize=4，1280×720@40，warmup 420s，`KF_RESIDENT=1` 路徑；=0 時退回 sd-cli 1440×1080/30 步）。
- **當下 mflux 未安裝**（本輪普查 depth-6 無 site-packages/venv bin）→ mflux-env 應為專案期臨時環境，已清除（UNKNOWN：確切去向）。
- sd-cli：`/opt/homebrew/bin/sd-cli -> ~/tools/sd-bin/sd-cli`（prebuilt 37bc88b，2026-10-30）；源碼樹 `~/tools/stable-diffusion.cpp/build/bin` 另存。rgov metrics 中 103 筆 sd-cli 進程樣本（11-28 起）皆為 h3c oracle 實驗觀測，非 MV 圖片。
- Draw Things/ComfyX 僅記錄：gRPC server 當下未運行（無 7859 監聽、無 socket）。

### 1c. 閘門判定（關鍵問題，FACT）

- rgov 立案 2026-11-28（kernel panic 後；`rgov.py` 頭註）；events.jsonl 首筆 gate event 2026-11-28 08:22。
- 普查（本輪）：gate 事件 2672 = QUEUE 2359 + DENY 313，**ADMIT 0**；圖片類命名的閘門事件 **0 筆**（唯一 sd-cli 事件是 12-06 06:33 h3c CPU oracle，DENY，committed 85.5GB）。
- 圖片專案腳本 grep `admit` = 0 命中 → 圖片從未向 rgov 申報。INFERENCE（強）：圖片「能跑」在治理面上＝**从未被閘門擋過**；在物理面上＝引擎佔用小（0.7–3.3GB 級）。
- 當時水位：UNKNOWN——rgov 11-28 才有 metrics，圖片專案（11-15～11-26）無樣本；panic 事件檔（11-25 watchdog）表明引擎時代無閘門跑法曾造成 panic，閘門因此而立。
- 補強證據（本輪實測 grep）：`tangshi-shanju-20261115-v1/keyframe-01/02.receipt.json` note 欄明載 `model=flux_3_klein_q8p.ckpt / Draw Things local`；`doueyuan-20261115-v2/qc/doue-recipe-v2.json` argv 含 `draw-things-cli`＋`flux_3_klein_q8p`×3。模型檔實存：`~/models/drawthings/flux_3_klein_q8p.ckpt` 5.94GB、`flux_2_klein_4b_q6p.ckpt` 3.1GB。

## 2. 當下實測基線（2026-12-06 07:07–07:19，證據 `docs/evidence/h3_image_baseline_20261206/`）

選路：**sd-cli + dreamshaper_8.safetensors 2.1GB**（mflux 當下未安裝，故取 sd-cli 最小既有模型；1024×576 ≤1024px，20 步，`-W` 大寫、`--batched-cfg off`，照 skill 已驗收 flag）。

- 誠實 admit 一次（`peak_ram 4 / peak_metal 2`）→ **QUEUE**（`predicted swap 20GB > warn 10GB`＋`WARN wired 47%`，committed 87.2GB）→ 不重試、照常跑＝**未經閘門放行**（與歷史圖片同待遇）。
- 命令：`/opt/homebrew/bin/sd-cli -m /Volumes/SSD2T/models/sd/dreamshaper_8.safetensors -W 1024 -H 576 -p "…" -n 1 --seed 42|43 --batched-cfg off -o baseline_0N.png`（`/usr/bin/time -l` 包裹）。
- 結果：兩張皆成功（`baseline_01.png` 846KB / `baseline_02.png` 996KB）。
  - run1：wall 174.1s（含模型載入＋Metal pipeline 編譯），`generate_image 169.53s`；max RSS 2,604,187,648 B＝**2.43GiB**，peak footprint 2.60GiB。
  - run2（暖）：wall 49.4s，`generate_image 49.06s`；max RSS 2.45GiB。（比 skill 歷史 25s/張慢一倍——當下 swap 凍結＋wired 飽和環境下的一致衰退，INFERENCE。）
- 系統反應（sampler.csv 35 樣本＋前後 snapshot）：swap used 18.93→20.93GB（總量 20480→21504MB＝**跑圖過程中新建了一個 swapfile**，macOS ratchet）；wired 60.9→**峰值 66.7GB**→exit 後回落 61.2GB（sd-cli 的 Metal 佔用是 wired 的主要增量，可完全釋放）。
- Strata 全程無擾（保護令合規）：`/v1/models` sha `f38e9802779e` pre/mid/post 三點恆定；probe tok/s 8.2→30.4→35.9、e2e 2.24→0.93→0.52s（mid 正值 denoise 高峰，解碼反而更快）；RSS 64.5→60.8GB（反降）。**單張圖片級 Metal 工作與 Strata 62.6GB pinned 共存無礙——當下即時重現了歷史可行性。**
- Metal 預算（run.err）：`recommendedMaxWorkingSetSize = 115448MB`、`use residency sets = true`（ggml MetalResidency，weights 駐留 GPU，keep_alive 180s）。

## 3. 源碼機制對比：sd.cpp vs h3.c（「展開 f32」真相）

**權重處理其實不是差異——兩邊都是 compressed-direct 駐留量化；差異在型別白名單、latent/activation 形狀、與閘門治理。**

| 機制面 | sd.cpp（圖片） | h3.c（影片） |
|---|---|---|
| 權重量化直吃 | GGUF tensor 帶 ggml type 直入計算圖；Metal backend 依 `src[0]->type` 選 fused-dequant matmul（`ggml/src/ggml-metal/ggml-metal-ops.cpp:2580/2635/2642/3038/3123` 對 Q8_0/Q4_K/… 分支；`kernels/dequantize.h` per-type GPU 反量化模板「simply fitting the template」＝tile 進 register 才展開，host 無 f32 全量展開）。run.log：僅 per-op `mul_mat_id scratch_size`。`--auto-fit`（default on）依量化佔用分佈 RAM/VRAM | 同族更極端：IQ1_S 大 matmul `H3_GGUF_DISP_IQ1S_METAL` 零複製 bind GGUF mmap（`h3_gguf_metal.h:30-34`「Weights stay in their packed quant layout…zero-copy…no staging, no copies」；kernel `:101`，type 19）；resident 僅 4.06GB（IQ1_S 檔實測 4.063GB） |
| 型別白名單 | 幾乎全開（q4_k/q5_k/q8_0/IQ 系皆 Metal 直吃，IQ4 須源碼版） | **fail-closed 單一型別**：dispatcher 表要求 DiT 四大 matmul 恰為 GGML_T_IQ1S（`h3_dit_gguf.c:61-64`），型別不符即拒載（`h3_dit_gguf.c:~220` `t->ggml_type != want_type` → fail）→ 既有 Q4_K 11.42GB / Q6_K 13.99GB 階梯檔**引擎根本載不入**，只跑 IQ1_S |
| expand_f32 定位 | 無此概念（無需展開） | `h3_dit_gguf_expand_f32`（`h3_dit_gguf.c:604-`）＝host 一次性 f32 展開，**只供**：(a) CPU correctness-oracle slot（`h3_gguf_metal.m:17-19`「correctness oracle slot…**not a perf path**」、`:455`「oracle expansion (host, fp32, temporary — **NOT resident**)」、`:476` malloc 展開）；(b) adaln 表 CPU per-step fold（`h3_dit_gguf.c:69, 629-641`）。**不是 Metal 主路的駐留機制**。「f32 展開爆記憶」的實際來源是 CPU oracle 實驗申報 committed 85.5GB→DENY（events 12-06 06:43），非生產路徑 |
| TE（文字編碼器） | text encoder 小（CLIP/T5 級）或走 Draw Things 內建 qwen_3_4b 量化 | `h3_te_gguf.c:4`「opened with mmap(PROT_READ)+MADV_RANDOM and **never fully expanded**」——TE 權重串流單值解碼（`te_f16/bf16_to_f32` `:123-155`），不展開驻留 |
| latent / scratch 體積 | 單圖 latent：1024×576→128×72×16ch fp16 ≈ 2.8MB，UNet batch1；VAE decode 6.67s；video VAE 已有 `temporal_tile_frames/size` 分塊 flag（help 實測）。實測 max RSS 2.43GiB（含 2.13GB 權重，無展開副本） | 多幀 3D latent：≥22 幀下限（`h3.c:1056`「requires at least one trained 22-frame decoder chunk」，aligned 上限 362f `:617`）；R18 時空規格 384×224 ≈ 12288 token 序列 × 3072 hidden × 60 blocks 逐層 activation/KV＋fp16 video VAE 5.2GB（skill 記錄；int8 convrot decoder Metal -1797 崩潰）→ e2e 申報 peak_ram 60 / peak_metal 110GB（`tools/verify_stream_e2e_queued.sh:43`）。量級差距屬 INFERENCE（引擎從未獲准入佇列，無 scratch 實測，R18 記 BLOCKED_OBSERVATION） |

## 4. 「為什麼圖片能跑、h3.c 影片跑不了」——判定

1. **治理不對稱（決定性，FACT）**：圖片棧從不在閘門管內——registry 無 drawthings/mflux/sd 圖片條目、圖片腳本零 `/admit`、全部圖片專案早於 rgov（11-28 立案）。影片 tools 全內建 wait_admit（`tools/verify_r18_first_mp4_queued.sh:60-77` 等），而閘門自 11-28 起 **2678 筆判定 0 筆 ALLOW**（實測普查：DENY 313 / QUEUE 2365，含本基線 1 筆 QUEUE 與 R18 97 筆）。
2. **准入數學已鎖死（FACT，rgov.py 源碼＋事件原因碼）**：`sp_pred = swap_used(凍結 19–21GB) + spill(0) > warn(10)` 對**一切**job 無條件降 QUEUE（rgov.py:189-192，與 size/class 無關）；`wired 47–49% > warn(45%)` 且 heavy class 或 peak_metal≥20 → heavy_wired_gate 恆 QUEUE（:206-213）；pressure-proxy `avail 8–16% < 10%` 紅線（:196-204）；stale-swap credit 要求 `avail_frac ≥ 20%` 而實際 11–13% 永不給（:140-151，R18 README 同因）。→ 縮小宣告無解（R18 3.5/2GB 唯讀探測亦 QUEUE），**要放行必須是全域 swap 回落 <10GB，不是工作縮小**——而 swap 受 macOS ratchet（本次跑圖都新造了 1 個 swapfile）＋Strata 62.6GB pinned 不可動，短期無解。
3. **物理面（FACT）**：圖片級工作（RSS 2.4–3.3GB、Metal wired 峰值 +5.8GB、exit 全釋放）與 Strata 共存無礙——本基線即時重現；strata sha 三點恆定、tok/s 不降反升。影片 IQ1_S 級（DiT resident 4.06GB）理論同級別可共存（INFERENCE），但被 1–2 鎖死在閘門外；且型別白名單（§3）使「拿既有 Q4_K/Q6_K 檔就跑」不可能，引擎只認 IQ1_S。
4. 歷史因果鏈（INFERENCE，強）：panic 時代（≤11-28）影片級無閘門跑法堆出 swap/compressor 高水位 → panic → 立閘門；圖片專案恰在立案前完成且從不申報 → 圍城內只剩影片被餓死（R18 4h 89Q/8D/0A，Iron Rule 收工）。

## 5. 可重現命令＋檔案清單＋tip

- 基線：`/opt/homebrew/bin/sd-cli -m /Volumes/SSD2T/models/sd/dreamshaper_8.safetensors -W 1024 -H 576 -p "<prompt>" -n 1 --seed 42 --batched-cfg off -o out.png`（`/usr/bin/time -l` 包跑；admit：POST `http://127.0.0.1:8095/admit`，token 由 `governor/rgov.json` JSON 解析，勿印）。
- 歷史引擎（當下可跑，本轮未重測 server 路徑）：`draw-things-cli generate --local --offline --no-download-missing --model-id flux_3_klein_q8p --width 1344 --height 768`（skill 冷啟 17.1s/幀）。
- 證據檔：`docs/evidence/h3_image_baseline_20261206/{snapshot0.json, snapshot_after.json, sampler.csv, run.time/run.log/run.err, run2.*, probes.jsonl, admit_response.json, baseline_01.png, baseline_02.png}`。
- 本文件 commit 前綴 `h3c IMG-AUDIT:` → fork `docs/evidence/h3_r08_emu`。
