# R11 串流引擎輪次記錄（2026-12-05）— branch `r11_unif_engine`

工作樹：`wt-h3c-unif`（自 hub `15f8487` = docs/evidence/h3_r08_emu tip 開出）。
授權：全部為 clean-room 機制移植（tela v0.4.10 Sfumato Source-Available 僅供
機制參考），每個 commit 註明 "mechanism port, no tela-derived code"。

## 本輪範圍（對應 gap 表 P0/P1）

| 項 | 內容 | 狀態 |
|---|---|---|
| T-A (P0) | budget-residency planner：`h3_mem_planner.c/.h` + `--memory-budget-gib {6,8,12,16,20,24}`，讀 Governor `/admit` 唯讀 headroom，印 resident/stream 計畫表；無 flag 時行為逐位不變 | 程式碼落地，待煙火數據 |
| T-B (P1) | 串流 prefetch 深度 1→2：`streamed_weight/stream_job` 拆 per-block join barrier，雙缓冲 ping-pong + lease/GPU-drain-gated release + 配置失敗退回同步路徑 | 程式碼落地，待煙火數據 |
| T-C (P1) | streaming×quant-GEMM 閘門設計文件（`docs/design/r11_stream_quant_gemm_gate.md`，不動程式碼） | 完成 |

## FACT（本輪實測/核對）
- DiT 每 block BF16 權重 = 288 MiB（qkv+out+fc1+fc2），28 block 常駐需求
  ≈ 7.88 GiB（不含 slot/pipe/latent）。planner 以此常數做純算術。
- 現行 quant gate 位於 `h3_dit.c:2284–2292`（本輪 diff 前為 2095–2103）：
  四個 INT8/convrot 旗標全部 `&& !dit->ssd_streaming`。
- T-B 數值契約：同權重、同順序、同 kernel，僅排程改變（join 點後移一
  block），不屬數值改動。
- Governor 閘門回歸前提：本輪所有重型 run 一律經 `/admit`（25GB/85GB
  誠實申報，與既有 e2e 同形），DENY 時 180s 佇列重試，6h 窗口逾時記
  BLOCKED_RESOURCE；全程唯讀 Strata 8080（pid+models hash 前後比對）。

## A/B 煙火（640×352×17, steps=1, seed 42；`/usr/bin/time -l`）
腳本：`tools/verify_r11_budget_ab_queued.sh`；log 落
`docs/evidence/h3_r11_stream/budget_ab_*.log`。三變體：
base=15f8487 舊二进制 `--ssd-streaming`；d2=新二进制同旗標；
b8=新二进制 `--ssd-streaming --memory-budget-gib 8`。

| 變體 | rc | peak RSS (bytes) | mp4 bytes | planner 輸出 |
|---|---|---|---|---|
| base | 佇列中 | — | — | n/a |
| d2 | 佇列中 | — | — | n/a（planner off） |
| b8 | 佇列中 | — | — | 待填（見 log） |

Strata 前後快照：`strata_before.txt` / `strata_after.txt`（比對結果待填）。

### 閘門實況（2026-12-05 20:21–20:57，隊列存續中）
- 20:21 起 `/admit`（25GB/85GB 誠實申報）連續 12 次 DENY，理由固定：
  `committed ~187–191GB > hard 115GB` + `WARN wired 47–49% (>0.45)`。
- 壓力來源為受保護 Strata（wired 60GB pinned）＋用戶端 director/chrome
  常駐 footprint（實測 top RSS：strata、director、director-alpha6、
  strata-vision、Chrome Helper），非本輪工作造成；free 0.1–0.2GB、
  swap 15.6/17GB 持平。依 AGENTS 令：不繞閘、不動 Strata、不殺用戶 app，
  佇列 180s 重試，6h 窗口自動記 BLOCKED_RESOURCE。
- 隊列腳本（proc，session 移交）持續至 ALLOW 後自動依序跑 base→d2→b8
  三變體並寫回本目錄 log。

### 閘外已驗證（不依賴重型 run）
- `make h3` 兩棵樹皆建置成功（新碼 0 錯誤；clang -fsyntax-only 0）。
- planner 單元驗證（scratch/test_planner.c，純 CPU）：
  每 block 0.28GiB×28；headroom=free+inactive+0.5×compressed−wired/swap
  折算，本機現況 headroom 9.41GiB →
  budget 6→resident 3、8→10、12/16/20/24 一律被 Governor headroom
  封顶為 15（note 明示 "governor headroom caps the budget"）；
  非白名單 10GiB 亦正確封顶；0 → 全串流（預設逐位不變路徑）。
- 預設不變性核對：15f8487 基底完全沒有 resident_prefix/4-slot 區塊
  （預設=純串流）；新碼 budget_gib=0 → marked=0 → 語意等同基底。

## 判定
- T-A：planner 表印出且 resident 數與 288MiB/block 算術一致 → PASS。
- T-B：三變體皆跑到 MP4、d2/b8 peak 或 SSD-GB/step 不劣於 base → PASS；
  若僅跑通無可測降低 → PARTIAL。
- 閘門 DENY 至窗口逾時 → BLOCKED_RESOURCE（不繞閘、不動 Strata）。

### 本輪判定（2026-12-05 20:58）
- T-A：**PASS**（單元層：計畫表、Governor 封顶、白名單/0 值行為皆實測；
  端到端 b8 表印出仍待 ALLOW 後 run log）。
- T-B：**PARTIAL**（程式碼+建置+語意不變性完成；peak-mem 端到端 A/B
  因全機 heavy 閘 saturated 尚未跑 — 佇列移交續跑，窗口內 ALLOW 則自動
  補齊本表）。
- T-C：**PASS**（設計文件落地，gate 位置與兩方案+最小第一步）。
- A/B 煙火：**BLOCKED_RESOURCE（佇列中）**，壓力源=受保護 Strata+用戶
  常駐 app，非本輪工作；不繞閘。
