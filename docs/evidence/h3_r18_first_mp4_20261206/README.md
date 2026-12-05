# R18 第一支 IQ1_S 真實 MP4 — 驗收記錄（2026-12-06，誠實收官：BLOCKED_RESOURCE）

角色：R18 驗收員（sa 委派）。仲裁裁決：hub 引擎源碼修改權限屬 MI 迭代子代理，本輪**未動任何 .c/.h**，只新增證據與 tools 佇列腳本。

## 結論
Governor 誠實佇列 4 小時窗口（01:58 重新校準起跑，05:59:27 過窗）**無一次 ALLOW**，引擎從未獲准啟動 → 第一支 MP4 本輪未產出。依 Iron Rule「過窗記 BLOCKED_RESOURCE 轉做其他可執行研發」收工，不自動無限排隊。

## 佇列統計（queue.log + admit_responses.jsonl，97 筆 /admit 判定）
- 判定：89 QUEUE / 8 DENY / 0 ALLOW（01:12 起算含第一輪 12/8 校準）。
- 降階梯路徑：640×352×22f 宣告 12/8 → 8/5 →（DENY×3 自動降）512×288×22f 7/4.5 → 384×224×22f 6/4；另 04:48 唯讀 verdict 探測 3.5/2 亦 QUEUE（`verdict_probe_384.log`）。
- 拒絕原因（系統性飽和，與規格宣告基本無關）：`predicted swap 19GB > warn 10GB` ×94、`wired 47–49% Metal-pinned` ×97、`pressure-proxy red` ×7、`committed 103GB > warn 102GB` ×2。
- 5 小時趨勢：swap_used 18.98→18.70GB（緩降但遠高於 warn 10GB；`swap_stale_growth_gb_per_min=0.05` 的 stale credit 條件之「free 足以容納任務」未满足：free 僅 0.27–2.4GB < 最小宣告 6/3.5GB，故 warn 不豁免）。committed 100.4→83.8GB。

## 合法性基線（縮規格守住的底線）
引擎 `h3.c:1055-1057`：`h3_align_frame_count(frames) < 22` → 「generation requires at least one trained 22-frame decoder chunk」拒跑。**任務單的 4f 規格對現行引擎非法**，驗收階梯以 22f（訓練解碼器單 chunk）為時間維下限，空間維 640×352→512×288→384×224。→ 見 `issues_for_mi_agent.md`。

## Conditioning（R17 cond-file 路線，不等大 oracle）
`tools/cond_synth` 離線合成 22-token cond：`r18_cond24_seed7.cond`（249,275 B，sha256 前綴 `07bacb9de3ada3e7`，manifest 記 TE/tokenizer sha）。引擎 flag 實測齊備（`help.txt`：`--cond-file`/`--unload-te-after-encode` 在位）。下一輪可直接 `-f r18_cond24_seed7.cond` 跳過 TE 載入。

## Strata 8080 保護令證據
每輪 admit 前順帶 `/v1/models` 記錄：97/97 筆 `models_sha=f38e9802779e` **零變化**（models_watch.jsonl）。Strata 進程零觸碰。

## 卸載觀察（要求 #2/#3）
**BLOCKED_OBSERVATION**：引擎從未獲准入佇列、從未載入，無載入/卸載切換點可取 vmmap/footprint 樣本；`--unload-te-after-encode` 旗標存在性已記錄（help.txt），RSS 效果待首次放行後補測。不造假。

## 可重現命令
`tools/verify_r18_first_mp4_queued.sh`（repo 內）：token 由 governor `rgov.json` JSON 解析；`R18_EV=<dir> bash tools/verify_r18_first_mp4_queued.sh`。基線 `make -j4 h3` 後 binary sha 見 `binary_sha256.txt`，git 頭尾快照 `git_head.txt`/`git_status.txt`。

## 檔案清單
queue.log（215 行時間軸）｜admit_responses.jsonl（97 判定全量含 reasons/snapshot）｜models_watch.jsonl（97 Strata sha）｜verdict_probe_*.log/json（唯讀探測）｜cond_synth.log｜r18_cond24_seed7.cond｜binary_sha256.txt｜help.txt｜git_head.txt｜git_status.txt｜waiter_stdout.log｜issues_for_mi_agent.md。
