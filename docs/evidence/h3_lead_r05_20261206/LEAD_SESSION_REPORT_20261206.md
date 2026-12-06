# Lead 研發會話報告 — 2026-12-06（R01–R07 進度，h3.c 主線）

Branch lead_r40（worktree wt-h3c-lead，base mi04_h3unified 7a50668）。
全部結論以本輪實測或 sd.cpp 源碼原文為準；Strata 8080 全程未動、health 前後一致。

## 一、已交付里程碑

1. **R01 完成**：當年 MV 圖片技術棧查明並當場復現 PASS（DrawThings gRPC + FLUX.3 Klein q8 + Qwen3-VL 4B i8x；1344×768×16步 24.9s 含載入；Strata health 逐字一致；swap +2.06GB 瞬態）。文檔 `h3_lead_r01_20261206/R01_IMAGE_STACK_VERIFIED.md`。
2. **第一支合約形狀的真實 MP4 產出**：`r05_448x256x22f_6step.mp4`（h264+aac 22f@24fps；IQ1_S GGUF Metal 路徑完整六步 DiT 推理 + VAE 解碼 + ffmpeg 封裝；wall 228.5s；峰值 footprint 9.7GB；**swap 全程 0 增長**；Strata 零影響）。
3. **Governor 假陽性證偽**：R18 97/97 QUEUE 的「predicted swap 19GB」預測，被本輪實測推翻（引擎峰值 swap Δ0）——瓶頸不在資源，在閘門的 stale-swap 口徑（R06 待辦）。

## 二、本輪修復（全部源碼對照 sd.cpp 原文，git 已推 fork/lead_r40）

| # | 缺陷 | 修復 | commit |
|---|---|---|---|
| 1 | cond loader 要求 negative_prompt 非空，與 writer「空=無」契約矛盾 → 所有 prompt-only dump 被拒 | reader 改為 present-but-may-be-empty | 7fcca1f |
| 2 | cond 重播/傾印重哈希 66.7GB TE 目錄（兩處；純 IO 停滯 >4 分鐘） | `H3_R17_IDENTITY=off`（既有）+ 新 `H3_COND_MANIFEST_HASH=off`（對稱、fail-closed） | 1d11f4f |
| 3 | cond 契約錯置：sd.cpp H3 conditioner `out_layers={50}` 讀**第 50 層後原始 hidden**；引擎 r06 擴成 64 層讀 64 層 → cond 契約破壞 | forward 上限 50 層（少跑 14 層 = TE IO/時間 −22%）；中途的 final-norm 實驗已被本修復取代 | bdb2bb0 |
| 4 | knots 配方下 audio sigma 排程脫離 video：sd.cpp `time_shift_sigma(σv,12→3)` 逐步導出；引擎自建 base grid → 偏差 | audio row 改為從**最終** video row 導出；默認 grid 代數恆等（UT 驗證逐值相等） | bdb2bb0 |
| 5 | harness：AB_* 參數未達腳本 shell（被 byte-identical 輸出抓包） | export 迴圈 + AB_FLAGS/AB_PROMPT 透傳 | 7257176 |

## 三、品質矩陣（全部同 prompt「小橋流水人家」/ 英文橋prompt、可重現）

| 配置 | cond | lapvar | 視覺判定（Strata vision） |
|---|---|---|---|
| oracle sd-cli 256×256×2步 | 64L-bf16 TE（out_layers=50 → 實為 50 層 raw！） | **2129**（= r07_2x2/oracle_dump.mp4，勘誤已記） | 「紡織紋理表面」= 結構化內容 ✓ |
| 引擎 256×256×2步 rope0.5（cell-A 契約，修復後） | 50L raw | 65–245 | 「顆粒噪點、無可辨識物體」 |
| 引擎 256×256×2步 rope1.0 | 50L raw | 42–126 | — |
| 引擎 448×256×2步 | 50L raw | 29–68 | — |
| 引擎 448×256×6步 knots | 50L raw + audio-follow | 24–42 | 灰霧 |
| 引擎 PRED_MODE=1（任一配置） | — | 800–4200 | **彩色 glitch 噪點（視覺驗證為垃圾）** — 舊 2×2 的 AC/AD 高 lapvar 同屬此類，非「銳利」 |
| 引擎 T_SIGMA_MODE=1 | — | 51–122 | 顆粒、補償性偽影（sd.cpp 實為 t=1−σ，T1 是錯向） |

**結論**：引擎唯一非垃圾模式是 PRED_MODE=0 + t=1−σ + 50L-raw cond；2 步可見結構性紋理、6 步仍塌縮為灰霧；與 oracle 的 10–17× 銳度差**與 cond 契約無關**（已修）、與 rope 語義無關（已雙向驗證）、與 VAE 無關（bit-identical）。

## 四、根因狀態與下一輪的精確入口（交接重點）

**歷史 velocity audit（cos 0.84 / norm 1.257× / per-channel 0.8–1.5×）已被污染**：
當時引擎側 cond 是 64 層 un-normed（r06 檔），oracle 側是 50 層 raw —— 兩邊 cond 契約根本不同，
該殘差數字不可再用。**下一輪第一步 = 在本輪四項修復後重測 engine-vs-oracle velocity 對拍**
（工具鏈齊備：SD_INIT_LATENT_FILE 注入 + taps；oracle 需 bf16 TE 一次 56GB 載入，
現有記憶體態下建議在 swap 回落窗口跑，或以 --llm GGUF 變體先行）。
若重測後 cos → 0.99+：殘差已閉，直接爬階梯至 720p；仍 0.8x：按 per-channel 跡線查
joint audio-token 污染（sd.cpp 的 packed-carrier + 解析速度轉換 minimax_h3.hpp:1083-1091、
1167-1170 與引擎雙排程 Euler 的結構差異是唯一未對拍的算子）。

## 五、記憶體實測（R04 目標 8GB 級）

- 引擎全 pipeline 峰值：**footprint 9.7GB**（GGUF mmap + Metal 3.64GiB packed + VAE + activations）；
  swap Δ0；cond-file 路徑 TE 0GB。
- 對照：TE-GGUF 傾印峰值 3.2GB；R23 VAE_LOW_MEM 行帶串流已啟用（bit-identical 已證）。
- tela 決策（docs/research/tela_port_decision_20261205.md）P0 項（VAE chunk→ffmpeg 直管、預算仲裁）
  為下一輪把 9.7GB 壓向 8GB→4GB 的既定路線，機制級移植、無需整體移植 tela。

## 六、Ladder（448×256×2步×l50 cond，本輪收尾執行中）

22f ✓（多跑）；39f（對應任務單 33f）、73f（65f）、107f、124f 逐級實測中（對齊格 5+17k）；
每級記錄 wall/峰值/swap/ffprobe/幀位於 `ab_ladder_*`。9f 非法（22f 訓練解碼器下限）→ 以 22f 為最小真實輸出。
