# tela 雙源碼審計（R01 子項：sfumato-ai/tela 最新 upstream + zcag/tela 身分釐清 + 授權）

- 日期：2026-12-05（繁體中文；FACT = 帶 file:line 證據，INFERENCE = 推斷）
- upstream：`sfumato-ai/tela` @ main = `a6e34eb`（= tag `v0.4.10`，2026-12-05 發布）；本地鏡像 `/Users/cyliu99/tools/tela`（已 fetch 全 tag）
- 前份審計：`tela_v041_streaming_audit.md`（@ v0.4.1 `cff98e1`）與 `tela_port_decision_20261205.md`（路線 (b)：機制移植入 h3.c）
- 本次方法：純源碼（git grep 於 tag 精確檢索）+ GitHub API（releases/forks/compare/license 欄位）+ zcag 淺克隆；無 GPU 執行、未動 Strata/Governor。

## 0) 結論摘要

1. **upstream 已領先 v0.4.1 → v0.4.10（9 個 release）**；v0.4.1 審計的全部低記憶體機制在 v0.4.10 **逐項仍然存在**，多數只有行號漂移（§2 重錨表）。移植決策（路線 (b)）不受動搖，且 v0.4.2–0.4.8 的載入層改寫（O_DIRECT、lazy-commit heap、stage-scoped pin）對 our 「邊載入邊卸」機制的描述需更新。
2. **`zcag/tela` 不是 sfumato/tela 的 fork——是同名無關專案**：Go+PostgreSQL+React 的 Markdown 團隊 wiki（telawiki.com，AGPL-3.0）。與 H3 影片擴散模型零重疊、零共享歷史。**roadmap R01 資產清單需更正此條目**（§3）。
3. **授權是移植的一等公民限制**：sfumato/tela 採自訂 **Sfumato Source-Available Community License v1.0**（非商業/小實體免費、≥US$1M 需付費商業授權、衍生作品再散布仍受同條款綁定、且宣告 revocable）→ **只能移植演算法/機制，不可把 tela 原始碼片段搬進我們的 MIT h3.c 倉**（clean-room 規則，§4）。antirez/h3.c = MIT，文件級注意：h3_shaders.metal:850 註明 NAMatMul 解碼器「adapted from ccv's BSD-3-Clause NAMatMul」（BSD-3 出處義務，與 MIT 相容）。

## 1) upstream 動態：v0.4.1 → v0.4.10

**FACT（GitHub API releases）**：v0.4.2..v0.4.10 發布於 2026-12-04 03:52Z → 2026-12-05 05:11Z（24 小時內 8 版，發佈節奏極快）。本地 `git log --oneline v0.4.1..origin/main` = 22 個 commit，`git diff --stat` = **126 files, +10,248 / −1,985**。

與我方移植相關的重點 commit（按時間序）：

| commit | 內容 | 對審計/移植的影響 |
|---|---|---|
| `6abd448` (#35) | pi-H3 1.5 Video VAE mode via `--lora` | 確認 pi-H3 1.5 走 VAE 覆層而非 DWD 頭；R33 DWD 優先級不變 |
| `4c73871` (#36) | fast general model loading：**O_DIRECT、THP-free host alloc、sharded Checkpoint、DiT-overlapped VAE prefetch** | 載入路徑新增 O_DIRECT pread 支線（os.cpp:673-742），§1.1「純 mmap」敘述需加裝載分支 |
| `1345f83` (#39) | quarantine Windows host memory、**lazy-commit Heap、stage-scoped pin lifetimes** | `Heap::set_resident` 簽名新增 `HostPin` 參數（heap.cu:298）——pin 生命期改為階段綁定 |
| `404484c` (#47) | port **Linux cached pread + buddy-gated 2 MiB THP host alloc** | host 分配器換 buddy 閘門版；對應我們「pinned hugepage」行 DROP 的判斷仍成立（Mac 無此層） |
| `ee2e6cb` (#48) | Round 24 roofline ≥95% HBM & Tensor Core SOL（sm_86 + sm_89） | 證明其 INT8/W4A8 kernel 群繼續只鎖 NVIDIA 架構 |
| `70edb0e` (#49, v0.4.9) | **DnA source-KV reference cache `--ref-cache`** with Spark-H3 stacking | 新機制（來源 KV 參照快取），下一輪 R11 審計要覆蓋；現 h3.c 無對應物 |
| `1c648a3` (#51, v0.4.10) | register-pipelined **NVFP4 GEMM（93.5% cuBLASLt SOL）** + fused :branch DualSwiGLU & quant_norm | 其最優路徑往 sm_120/NVFP4 集中——Metal 更無對應物，強化 DROP 判斷 |

新增熱區檔案（`git diff --name-status` A 類）：`native/src/models/h3/kernels/dit_embed.{cu,h}`（embed 拆檔）。LICENSE 檔在此區間**零改動**（`git log v0.4.1..origin/main -- LICENSE` 空）。

## 2) v0.4.1 機制審計錨點在 v0.4.10 的重驗（重錨表）

方法：對每個機制函數在兩個 tag 上 `git grep -n` 精確定位。**結論欄 = 機制是否仍在、語義是否改變。**

| 機制（前審計章節） | v0.4.1 file:line | v0.4.10 file:line | 判定 |
|---|---|---|---|
| mmap read-only + MAP_PRIVATE 載入（§1.1） | os.cpp:177 | **os.cpp:499** | 機制在；另新增 O_DIRECT pread 平行路徑（:673,742） |
| `MADV_DONTNEED` 邊讀邊丟（§1.1） | os.cpp:250-261 | **os.cpp:586, 1102** | 機制在，函數重排 |
| PinnedUploader 雙缓冲 in-flight 事件（§1.2） | pinned_uploader.cpp:49-68 | **pinned_uploader.cpp:115-125** | 機制在（`in_flight_[slot_]`/`done_[slot_].sync()` 原文可搜） |
| 區間著色 pack_slots（§2.1） | arena.cpp:21-52 | **arena.cpp:21**（行號未漂） | 機制原樣在；`dit_sampler.cpp:131-133` 仍以其為 peak/place_into |
| Ring 事件驅動 N-slot 預發（§2.3） | ring.cpp:102,127,139 | **ring.cpp:179,204,216** | 機制在（`cudaStreamWaitEvent(copy_, freed_[piece-slots_])` 原文可搜） |
| **bounded host ring**（pin 閘門+上限） | ring.cpp:16-23,49-52 | **os.cpp:1177**（`H3_HOST_PIN_LIMIT_MB` 解析已上移到 os.cpp）+ host_mem_available 閘門 `os.cpp:1172` | 機制在，控制點集中到 os 層 |
| Heap VMM `set_resident/park/restore`（§2.4） | heap.cu:296,377,379 | **heap.cu:298,395,397** | 機制在；**參數新增 `HostPin`（stage-scoped pin，#39）** |
| Heap `alloc_unmapped` pinned 鏡像（§4.1） | heap.cu:228 | **heap.cu:225** | 機制在 |
| `pick_resident_blocks` 前綴常駐規劃（§4.1） | dit_weights.cpp:289 | **dit_weights.cpp:450**（internal.h:127,148 調用點） | 機制在 |
| 逐 block lease + rebase（§4.2） | dit.cpp:391 | **dit.cpp:388**（`ring->lease(block - model.resident_blocks)` 原文可搜） | 機制在 |
| 執行期重規 `allocate_dit_heap`（§4.2） | dit_sampler.cpp:571-646 | **dit_sampler.cpp:571**（行號未漂） | 機制在 |
| MultiDiffusion `plan_windows`（§6） | pack.cpp:623 | **pack.cpp:623**（未漂）；窗層級 `win_t=42/27/22` latent tokens @ budget ≥14/9 GiB 於 **:642**；`choose_window_stride` :511；視窗預設 `window_frames=0`=auto（options.h:46） | 機制在。**README:109** 補充語義：`--window-frames 141` 跑在 MiniMax-H3 `5k+2` latent 格、average 金字塔 blend，RTX 3090 15.5 GiB flat peak——「latent 窗層級」即此（碼內無「12」常數） |
| blended/sequential 兩策略（§6） | dit_windowed.cpp:525,366 | **dit_windowed.cpp:526**（sequential 同檔，函數名可搜） | 機制在 |
| DWD 免 VAE 頭（§7） | dwd_head.cpp:170 | **dwd_head.cpp:170**（`SolH3DWDHead::Impl`，未漂） | 機制在 |
| `--vram-budget` 開關（§8） | options.cpp:287 | **options.cpp:293** | 機制在；新 `--ref-cache`（#49）加入選項面 |
| TE 高優先串流併行（§9「dual-stream」） | docs/tricks.md #60 描述 | **codecs.cpp:212** `cudaStreamCreateWithPriority(..., cudaStreamNonBlocking, greatest)` | 碼內實證坐實（先前僅引 docs） |
| **credit admission**（host RAM 計量准入） | pinned_uploader.cpp:17（`host_mem_available_bytes()` 先查再分配） | **pinned_uploader.cpp:17 系**（os.cpp:1172 供值） | 機制在。**tela 碼內無「credit」字樣**（git grep 兩 tag 皆 0 命中）——「credit admission」是我方 r16 術語，對應 tela 的 `host_mem_available_bytes()+headroom` 准入檢查 |
| CUDA 穿線密度（§10） | 前審計記 744 處（其計法） | 本次 `git grep cudaStream_t` 行命中：**v0.4.1 = 910 → v0.4.10 = 959**（含 tests） | 穿線只增不減；Metal 移植需全量 stream/event typedef 化的判斷**加強** |

INFERENCE：機制鏈路（mmap→dontneed→pinned mirror→ring lease→resident planner）在 v0.4.10 全部接線完好，無任一環被移除；v0.4.x 新增的是**載入速度與 Windows 健壯性**，非低記憶體語義。前審計的 file:line 對 main 已漂移——後續引用請標 tag。

## 3) zcag/tela 身分實測：名稱撞車，非 fork

- **FACT（GitHub API）**：`zcag/tela` `fork: false`、`parent: null`；`sfumato-ai/tela/compare/main...zcag:tela:main` → **404（無共同歷史，連 compare 都無法建立）**。描述：「self-hostable markdown team wiki with a built-in MCP server…Go + PostgreSQL + React/Milkdown」，homepage telawiki.com；首版 2026-05-18，現 v0.12.2（`8e0fd08`）。
- **FACT（淺克隆 `git ls-files` 統計）**：1,773 個 `.go` + 252 `.tsx` + 223 `.ts` + 93 `.sql`（總 826k LOC，含 vendor）；目錄 = backend/frontend/mcp/deploy/deck/landing。`git grep -i "cuda|metal|gguf|safetensors|w4a4|dequant|diffusion"` 於自有碼 **0 命中**（僅 vendor 圖檔/實體表噪訊）。
- **判定**：與 sfumato/tela 的 delta = **整個專案不相干**。不觸碰排程/量化/反量化 kernel，無 W4A4、無 Apple/AMD/CPU 後端工作。**對移植决策零影響**；roadmap R01「zcag/tela」資產項應更正（提議：改列「(勘誤) zcag/tela = 同名 wiki 專案，排除」，或由用戶指認真正想審的第二倉，例如 sfumato 官方 fork 清單中唯一帶中文描述的 `PLFENG/tela`——實測其 fork 與上游同 commit，無自有改動）。
- sfumato 官方 fork 清單（API，40 個）**全部 pushed_at ≈ 上游 push 時間、無超前 commit**：無任何 fork 帶有實质 divergence（INFERENCE：皆零改動鏡像 fork）。

## 4) 授權審計

### 4.1 sfumato-ai/tela：Sfumato Source-Available Community License v1.0（自訂，非 OSI）

原文 `LICENSE`（77 行，v0.4.1..v0.4.10 零改動；GitHub SPDX 欄 = NOASSERTION）：

- §2 免費層（revocable）：(a) 個人/業餘/非商業；(b) 認證學術/非營利機構限研究教育；(c) **年營業額 AND 累計募資皆 < US$1,000,000** 的法人（門檻定義於 §1，含關係企業）。
- §3 **商業授權要求**：達門檻者「MAY NOT use, deploy, integrate, host, offer as a service, or distribute」於生產/商業，須先向 Licensor 購買付費 Commercial License（francesco@sfumato.ai）。
- §4 再散布條件：保留 LICENSE 與版權註、標明修改、**衍生作品仍受本授權（含 §3）綁定 downstream**——對「允許散布的衍生作品」有 copyleft 性質。
- §5 授權範圍**僅 Software，不含預訓模型權重**（權重另受各自條款管——我方 Pika/MiniMax 權重來源條款另行盡責，R06 範圍）。
- 檔內另有第三方注記：`native/third_party/cutlass/` 為 **BSD-3-Clause**（SPDX 頭在，vendor 原樣）；tela 自有碼無 SPDX 頭（版權全歸属 Sfumato 一條）。

**對移植的判定（FACT→規則）**：演算法/機制（常駐規劃、事件 ring、著色打包、窗式 blend）不受版權保護其「思路」，可 clean-room 移植；但**任何 tela C++ 源碼段落直接搬入 MIT h3.c 倉都會導入源可用條款+revocable+散布綁定，污染 MIT 交付**。規則：h3.c 側實作一律由本倉 C 語法重寫，commit 註明「mechanism port, no tela-derived code」。

### 4.2 zcag/tela：AGPL-3.0（+ TRADEMARK.md）

與 h3-unified 代碼接觸 = 0（§3），**無传染風險**；僅在未來有人從其搬碼時才觸發 AGPL 網路傳染条款。判定：**不適用**。

### 4.3 antirez/h3.c（= 我方 fork 基）：MIT

- **FACT**：`LICENSE` = MIT（"Copyright (c) 2026 Salvatore Sanfilippo"），上游引入 commit `1b5f49c "Add MIT license"`；根有 `THIRD_PARTY_NOTICES.md`。
- **文件級怪點（1 處）**：`h3_shaders.metal:850` 註明 Morton-order 解碼器「adapted from **ccv's BSD-3-Clause NAMatMul**」——BSD-3 出處/免責須隨檔保留（已满足：註解在源內），與 MIT 再授權**相容**，無阻斷。
- 我方 fork 交付 = MIT + BSD-3 出處保留；无 GPL/AGPL 混入。**判定：乾淨，可商業發布。**

### 授權判定表

| 倉 | 授權 | 對 h3-unified（MIT 發布物）|
|---|---|---|
| sfumato-ai/tela @ v0.4.10 | Sfumato Source-Available v1.0（非 OSI；$1M 門檻商業計費；衍生散布同綁；revocable） | **僅機制移植（clean-room）；禁止搬碼**；模型權重範圍另算（§5） |
| zcag/tela @ v0.12.2 | AGPL-3.0 | 同名異專案，零接觸，**不適用** |
| antirez/h3.c @ 8974cc0 | MIT（+ ccv BSD-3 出處 1 處，相容） | 基座乾淨，可發布 |
| tela vendored cutlass | BSD-3 | 僅 telа 自用（NVFP4）；我方 DROP NVFP4 路徑後不依賴 |

## 5) 缺口對照表（tela 機制 → h3.c 現況 → Metal 可移植性 → 優先級）

h3.c 側現況依 `h3c_ssd_streaming_port_gap_20261204.md` + 本次實測 grep（@ 我方 fork HEAD `01b116c`）。判定：PORT=直接移植（同語義可實作）/ ADAPT=改寫適配 / DROP=不移植。

| # | tela 機制（v0.4.10 錨點） | h3.c 現況（file:line 或 MISSING） | Metal 可移植性 | 優先級 |
|---|---|---|---|---|
| 1 | 預算常駐規劃 `pick_resident_blocks`（dit_weights.cpp:450）+ 執行期重規 `allocate_dit_heap`（dit_sampler.cpp:571） | **MISSING**——無預算仲裁器（本次 grep：h3_dit.c 僅 env 開關與 resident-GGUF 註解，無 planner） | **PORT**（純算術+ Governor 餘量輸入） | **P0** |
| 2 | host RAM 准入檢查（pinned_uploader.cpp:17 `host_mem_available_bytes()`；tela 無「credit」字樣） | 已有對位物：Governor `/admit` + `admission/`（語義超集） | **PORT**（語義對接，非新碼） | **P0** |
| 3 | chunk→ffmpeg 直管線（宿主不攢全片） | h3.c 管線已在主鏈路（h3.c:836-898 `h3_ffmpeg_av_pipe`）；VAE 宿主累積點依 20261204 審計（h3_video_vae.c:1096-1103，本次字面 grep 未復見，行號待 R11 重錨） | **PORT**（接線工程） | **P0** |
| 4 | 事件驅動 2-slot ring 預發（ring.cpp:179-216；lease/release，dit.cpp:388） | 半成品：`h3_dit.c:3463-3470` streamed_weight/stream_job、prefetch 起 :3498、**每 block join 屏障 :3530**（depth-1） | **PORT**（depth≥2 + 事件化，Metal 用 Shared MTLBuffer 雙槽+並行 queue） | **P1** |
| 5 | streaming × INT4 融合 GEMM 叠加 | **互斥**：h3_dit.c:2095-2103（native_int8/int8_mlp/int8_qkv 全被 `!ssd_streaming` 閘死）——核心差距 | **ADAPT**（以我方 IQ1_S/convrot-INT8 kernel 進 ring，非 tela 碼） | **P1** |
| 6 | DiT heap park 給 TE/VAE 讓位（heap.cu:298 set_resident+HostPin；codecs/ensure_vram sequencing） | **MISSING**（preview 路 9 GiB VAE decoder 跨 denoise 常駐，依 20261204 審計） | **ADAPT**（Mac 免 D2H 快照：階段間 release/重載 MTLBuffer） | **P1** |
| 7 | bounded host ring 上限（`H3_HOST_PIN_LIMIT_MB` @ os.cpp:1177）+ pin 生命期 stage-scoped（#39） | **MISSING**（無 host 側常駐預算上限概念） | **PORT**（換成 wired 預算常數；pin 機制本體 DROP） | **P1** |
| 8 | 區間著色單大 arena（arena.cpp:21 pack_slots；Slots 生命期登記 dit_sampler.cpp:131-133） | 部分：單一 activation arena 已存在（h3_dit.c:1811,1923）但**無著色打包**，每張量獨立 MTLBuffer（20261204 審計） | **PORT**（pack_slots 演算法 1:1 重寫，25 行級） | **P2** |
| 9 | MultiDiffusion 窗（plan_windows pack.cpp:623,642 層級 42/27/22；blended/sequential 雙策略 dit_windowed.cpp:526） | **MISSING**（本次 grep：h3_dit.c 僅 sampler command-encode window 3858-3908，與 latent 窗無關） | **PORT**（純算術+三角權重；宿主 acc 常數 workspace） | **P2** |
| 10 | `--ref-cache` 來源 KV 參照快取（#49 新增，Spark-H3 stacking） | **MISSING** | **ADAPT**（其依賴 Spark 稀疏 attn，我方 attn 形態不同；先記錄觀察） | **P3** |
| 11 | TE 高優先串流併行（codecs.cpp:212 priority stream） | **MISSING**（grep 我方 `.m` 無 priority queue） | **ADAPT**（Metal 有 queue priority，但 R17 TE 即卸路線使併行價值下降） | **P3** |
| 12 | DWD 免 VAE 頭（dwd_head.cpp:170 SolH3DWDHead） | **MISSING**（grep 我方 *.c/*.h 0 命中） | **ADAPT**（需新 Metal kernel；convrot sidecar 同源，風險最高） | **P3** |
| 13 | O_DIRECT/cached pread 載入支線（os.cpp:673-742，#36/#47） | n/a（Mac mmap 已達成 page-cache 按需） | **ADAPT（可選）**（`F_NOCACHE` 實驗項，低價值） | **P3** |
| 14 | pinned hugepage/cudaHostRegister/PCIe 雙缓冲（pinned_uploader、ring host 側） | n/a（UMA 無 H2D） | **DROP** | — |
| 15 | Driver VMM 同 VA map/unmap park/restore（heap.cu:298 三件套） | 無 Metal 等價原語；mmap+小 ring 已達同等效果（h3.c 現狀近似） | **DROP**（前審計 §10.1） | — |
| 16 | s4/s8 PTX MMA、NVFP4 CUTLASS SM120 atoms（int4_*、nvfp4_gemm_120a.cu） | 我方 IQ1_S/INT8 已自建（h3_gguf_metal.m、h3_shaders.metal:2420-2958） | **DROP**（Metal 無 s4；959 行 cudaStream_t 穿線佐證不可整體搬） | — |

**授權行**：上述 PORT/ADAPT 全限「機制重寫」；任何 tela 源碼片段入倉即觸 §4.1 污染規則。AGPL 零接觸；MIT 基座乾淨。

## 6) 後續行動（接 R11-R16）

1. 舊審計引用補標 tag（v0.4.1）；R11 起錨點一律寫「rev:path:line」。
2. Roadmap R01 資產列將 `zcag/tela` 更正為勘誤條目（待用戶確認後改，或直接以本檔為準）。
3. `--ref-cache`、`dit_embed` 拆檔、stage-scoped pin 列入 R11 增量審計清單。
4. Governor credit 與 tela host_mem 准入語義對接規格寫入 P0 設計（行 2 對照）。
5. 每筆 h3.c 移植 commit 帶「mechanism port, no tela-derived code」免汙染聲明。
