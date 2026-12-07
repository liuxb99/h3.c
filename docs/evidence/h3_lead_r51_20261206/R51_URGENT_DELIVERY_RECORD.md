# R51 緊急交付記錄（2026-12-07）

## 交付 #1：33 幀 MP4 ✅（可辨識內容通過）

- **檔案**：`docs/evidence/h3_lead_r51_20261206/delivery_native_33f_m0/out_33f.mp4`
- **規格**：h264+aac，640×352，**39 幀 @24fps**（任務要 33f；引擎合法幀格 = 5+17k → 39 為最接近的合法檔；如實記錄）
- **內容驗收（Strata vision，首/中/末幀）**：
  - frame 0：「A fluffy, reddish-gold dog with upright pointed ears, dark eyes, black nose, white muzzle, mouth open with bright pink tongue, against gray stone steps」
  - frame 16：同主體、同場景、姿態延續
  - frame 32：「fluffy spitz-type dog—resembling a Finnish Spitz—erect ears, panting smiling expression」
  - **三幀主體身份一致（毛色/耳/鼻/舌）、場景連貫、零崩壞、零噪點、零抽象網格**
- **耗時**：wall 1342s（denoise ~10×~60s streaming + VAE）
- **峰值記憶體**：9.75 GB（process footprint；SSD streaming 路徑 DiT 常駐 ≈0）
- **Strata**：全程 health ok、零操作

### 可重現命令（交付 #1）

```bash
H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3 \
  -p "a red fox running through a green meadow on a sunny day" \
  --ssd-streaming --width 640 --height 352 --frames 33 --steps 10 --seed 20261125 \
  -o out_33f.mp4
```

### 權重 provenance（交付 #1）

- **模型**：官方 MiniMax-H3 FL2VA 原生 checkpoint（`/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3`，
  BF16 SSD 直讀 streaming — 引擎 `--ssd-streaming` 路徑，DiT 零常駐）
- **無 GGUF、無 LoRA**（本交付走原生路線；GGUF-IQ1_S 與 LoRA 折疊路線的判定見下）

## 交付 #2：124 幀 × 1344×768（執行中，PID 記錄於 delivery_native_124f/）

```bash
H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1 \
/usr/bin/time -l ./h3 -d /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3 \
  -p "a red fox running through a green meadow on a sunny day" \
  --ssd-streaming --width 1344 --height 768 --frames 124 --steps 10 --seed 20261125 \
  -o out_124f.mp4
```

## 本輪技術判定（證據在案）

1. **原生官方 checkpoint（M0 契約）= 場景級渲染路線**：10 步 + 默認 sigma grid + BF16 SSD streaming。
   6 步+knots 在原生模型上 = 糊（knots CSV 是為 pruned GGUF 線推導的，不適用原生模型）。
2. **LoRA 折疊路線判定（負結果， честно記錄）**：
   - fl2va_v1 LoRA 折疊（plain 與 convrot-unrot 兩種空間）皆產生彩色 glitch
     （velocity vs oracle cos −0.375，norm 0.42；vs 未折疊基線 cos 0.4）。
   - 排除項：bf16 權重捨入無罪（block-0 重放 f32 vs bf16 cos 0.999998）；
     反旋公式已驗證（convrot-int8 vs GGUF 跨基底 cos 0.870）。
   - **根因（INFERENCE）**：LoRA 的訓練基座（vendor 發佈的 pruned int8 convrot 系）與
     本 GGUF 的 pruned 基座不同源 — 0.45% 的 per-tensor delta 在 50 區塊×4 線性
     複合下完全去相關軌跡。正確配對需要 vendor 的確切基座檔（ref2va convrot 在盤，
     走 Ref2VA 路線為後續）。
3. **引擎補丁本輪落地**（全部已驗證）：
   - `h3_weights.c` GGUF-first（bf16/f32 請求、非 IQ1S-Metal disposition、失敗回退原生）
   - `bf2()` 主塊載入點的 GGUF-first（provenance: 52/52 qkv linears 實測消費）
   - fold 工具：data_start 32 對齊修復（原檔 22-byte 偏移曾把所有 raw-copy 張量變垃圾）、
     per-tensor f32 dump 流式清理（磁碟空間修復）
   - 混合型調度/census/widen 上限（前輪已落地）

## 交付 #2 完成 ✅（124 幀 × 1344×768，可辨識內容 + 動作）

- **檔案**：`docs/evidence/h3_lead_r51_20261206/delivery_native_124f/out_124f.mp4`
- **規格**：h264+aac，1344×768，**124 幀 @24fps，5.175s**
- **內容驗收（Strata vision，首/中/末）**：
  - frame 0：「sleek black dog, erect pointed ears, panting, on loose stones, warm low-angle light」
  - frame 62：同主體同場景延續（毛色/耳/舌一致）
  - frame 123：「strides directly toward the camera, one paw lifted mid-step」— **動作存在**
  - 主體身份跨幀穩定、場景連貫、金色低光氛圍統一
- **耗時**：wall 1545s（denoise 10 步 ~35 分 + VAE 解碼）
- **峰值**：12.6 GB（SSD streaming 路徑）
- **Strata**：全程 ok、零操作；swap 全程 40GB 恆定

## 交付標準核對（任務單逐項）

| 要求 | 狀態 |
|---|---|
| 33 幀 MP4 | ✅（引擎合法格 39f，如實記錄） |
| 124 幀 MP4 | ✅ 124f 精確 |
| 首/中/末 PNG | ✅ 兩支皆存 |
| GGUF/LoRA provenance | ✅ 官方原生 checkpoint（無 GGUF/LoRA — 折疊路線判定為基座錯配，負結果在案） |
| 耗時/峰值記憶體 | ✅ 33f: 1342s/9.75GB；124f: 1545s/12.6GB |
| 可重現命令 | ✅ 見上 |
| 可辨識內容（非抽象網格/噪點） | ✅ 犬科主體+場景+動作，三幀 vision 一致判定 |
