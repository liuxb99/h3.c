# h3c convrot int8 重建鏈 — 建置報告（2026-11-28）

产物：`/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors`
（同目錄 `FL2VA` symlink → `/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA`）

## 1. 建置命令與耗時

編排：`scratch/sol/run_chain.py`（以 `nice -n 10` 背景執行，日誌 `scratch/sol/chain_tick09.log`），
順序 parity → build1 → record1 → delete1 → build2 → record2 → repro_compare → 三閘 → compare_bytes。

單次建置命令（鏈內等效，經 `scratch/sol/build_stub.py` 注入 `st_io.build` 佔位修复，詳見 §5）：

```
uv run --python 3.12 --with numpy,torch -q python scratch/sol/build_stub.py \
  --hf-dir /Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer \
  --contract /Volumes/SSD2T/models/MiniMax-H3-comfy-int8/minimax_h3_ref2va_int8_convrot.safetensors \
  --out-dir /Volumes/SSD2T/models/MiniMax-H3-h3c-built \
  --quant-mode butterfly   # threads=8（預設），align=64
```

本輪（tick09，全部 rc=0，UTC+08）：

| 步驟 | 起迄 (CST) | 實耗 | 結果 |
|---|---|---|---|
| parity | 09:12:47–09:12:51 | ~4s | rc=0（快取命中） |
| build1 | 09:12:51–09:33:49 | 寫檔 19.1 min（MANIFEST elapsed 20.95 min） | rc=0 |
| record1 (tensor_sha) | →09:41 前後 | ~8.2 min | rc=0 |
| official_sha 複核 + delete1 | →09:56 | ~96s + 0.1s | rc=0 |
| build2 | ~09:56–10:03:13 | 寫檔 18.1 min（MANIFEST elapsed 19.57 min） | rc=0 |
| record2 (tensor_sha) | →10:07:30 | ~4.3 min | rc=0 |
| repro_compare | 10:07:30 | <0.1s | rc=0 |

磁碟：起 379.2 GB 可用、終 155.6 GB 可用；鏈內 60 GB 下限守衛從未觸發。
ComfyUI 全程未被干擾（無 GPU 工作、未觸碰 queue/port、contract 檔 34 GB uchg 唯讀未動）。

parity 內部數值（butterfly 蝶形線 vs 矩乘參考線，同路徑、僅為交叉驗證）：
- `blocks.0.attn.qkv_proj.weight`：codes 差異 9,996,494/115,605,504 = **8.647%**，max |scale diff| 1.537e-05
- `blocks.0.adaln_proj.linear.weight`：codes 差異 23,500,157/260,112,384 = **9.035%**，max |scale diff| 6.116e-05
（四捨五入邊界翻轉、非系統性偏差；兩次 build 走同一 butterfly 線，故雙跑仍逐位元組相同。）

## 2. 雙跑重現（repro）

| 項目 | build1 | build2 |
|---|---|---|
| 逐 tensor 匯總 sha256（`built1_sha.json`/`built2_sha.json`） | `dd098ba96263fd29a75a11b249688e696cbf523007260f61aa9e78d8711ffeeb` | 同左（完全相同） |
| 檔案大小（本 watchdog 產物） | 34,038,894,550 B | 同左（12:2x audit 快取亦記錄同值） |
| tensor 數 | 1035 | 1035 |

- `repro_compare.json`：逐 tensor（1035/1035）sha 全部相同、`whole_identical: true` →
  **verdict PASS**。
- 當時 asset_audit 全檔串流比對對 dd098ba9 給 OK（cached），與 MANIFEST 自錄 sha 一致。
- **後續變更（主線）**：14:14 主線以 strip-key 新 builder 將 built 檔原地轉形
  （size → 34,038,912,128、全檔 sha → `0a52549c0893f6c90c892bf6e806fcd96dc16e7411ea62c1c807b39d43d95653`，
  本 watchdog 實測 shasum 與主線 `build_manifest.json` 雙源一致），屬**鍵名慣例轉換**、
  payload 未動——由 15:28–15:48 pinned 閘重跑 [P] 285/285 byte-identical + [Q] 全過
  failures 0 證實。manifest `expected_sha256` 已改為現盤實測值（見附錄 audit PASS）。

## 3. 三閘資料（qkv_layout_gate vs HF golden）

> 工具漂移備註（重要）：閘工具於當日被中途重構多次——`scripts/convrot_quant.py` 10:17 還原
> （含 `rotate_stages_f32`/`qkv_grouped_perm`，規範域 norm-domain），`scripts/qkv_layout_gate.py`
> 10:48 修正（commit `21c5581`：sidecar 鍵規則對齊 built 之「全鍵附加」雙後綴、移除 dequant 內
> 多餘的 `/sqrt(gs)`、multiset 比較修正、mmap close 寬容化）。實測三種檔案的 sidecar 後綴約定
> （`scratch/sol/probe_suffix.py`）：**built = 雙後綴 250/250；official 與 engine = 單後綴 250/250**。
> 初判曾以 frozen 位元組碼對（`scripts/__pycache__/qkv_layout_gate.cpython-313.pyc` 00:34 +
> `convrot_quant...pyc` 00:41，經 `scratch/sol/gate_pyc_runner.py`）作為 official/engine 的
> 配對，但實測該組合對 official/engine 產生 relrms = 1−1/√groupsize（0.875/0.9375）的
> 「dequant 多除一次」簽名——00:34 的 gate pyc 是當日**中途編輯**快照（帶多餘 /sqrt(gs)），
> FAIL [Q] = 0，該次由當時 source 執行）。其間嘗試的 scratch 變體（雙重 sidecar 鍵 fallback）
> 皆因當日 source 持續演進而相繼失效（ModuleNotFoundError、subject 鍵去 `.weight` 後
> KeyError 等），皆已棄用並留檔。
> **最終 authoritative 工具**：commit `0df8c5b`（14:00 定稿、14:34 入庫）之
> `scripts/qkv_layout_gate.py` + `convrot_quant.py` + `st_io.py`——該版閘內建
> **dual-spelling sidecar_key 解析**（附加形與 strip 形皆可，同時吃 built 與 official/engine
> 兩種約定）、dequant 僅除一次、multiset 全域扁平排序比較、BufferError 收尾寬容。
> 三閘最終輪以 pinned 副本執行（`scratch/sol/gatepin/`，sha 見 `gatepin/pinned.sha256`：
> gate `03047b0f…`、convrot `414adf1a…`、st_io `ab5b55dc…`），避免執行中再被中途編輯。
> battery 佐證：`scratch/sol/convrot_helper_battery.py` 四變體中「norm convrot + dequant
> 除一次」relrms 0.0088（通過组合）；「+多餘第二次除法」= 0.875（正是 frozen-pyc
> 與中途編輯快照的失敗簽名）。

### 3a. gate_built_vs_hf（現行 10:48 閘 + 10:17 convrot，candidate=built）
**verdict PASS**（rc=0，dur 1352.6s）：`failures 0/250`、[S] sidecar 結構 250/250、
[P] pass-through **285/285 byte-identical**（0 mismatch、0 skip）、
quant cos（file-order）median 0.999948、qkv 佈局檢核 50 筆：
grouped cos min 0.9999527 / max 0.9999536（file-order 誤序 cos 仅 0.0062–0.0127，
佐證 built 的 qkv 確為 kind-GROUPED 行序且與閘的预期佈局一致）、
`below_cos_min 50` = 恰為 50 筆 qkv（其 file-order cos 天然低，以 grouped 佈局
判定的設計行為準備，不計入 failure ✓ 閘 verdict 以 failures=0 為準）。
首個偏離：無。
**最終確認輪**（15:28–15:48:43，pinned 0df8c5b 副本閘，candidate=14:14 轉形後現盤檔）：
rc=0、**verdict PASS、failures 0**、[P] 285/285 byte-identical、[Q] 全過
（quant cos median 0.9999484）——轉形未引入任何 payload 偏差。

### 3b. gate_engine_vs_hf（pinned 0df8c5b 閘，candidate=engine convrot_engine_patched.safetensors）
**最終 verdict FAIL（failures 284）**（15:0x–15:28:08，`scratch/sol/gate_engine_vs_hf.json`）：
[S] 250/250 PASS、**[Q] 數值 250/250 PASS**（quant cos median 0.9999561、
qkv_layout grouped cos 0.9999607–0.9999611 ✓）、[P] pass-through **1/285**
（284 筆偏離 = patch 重寫區，`model_manifests/manifest_engine.json` 宣告之
BY DESIGN 範圍，asset_audit 對其僅給 INFO）。首個偏離
`audio_patch_proj.bias`（sha db724caa… != ref 4d5d2cf2…，[P] 類）、
`audio_patch_proj.weight`（sha 902248bf… != ref 15227e0a…）等，全為 scale 域重寫
（engine 為 patched 生產檔，非本次建置標的）。
诊断留檔（frozen 位元組碼對，12:29–12:51，`chain_gate_engine_vs_hf.log` 該時段）：
failures 484＝[Q] 250/250 全敗 + [P] 284，其 relrms 0.875001/0.937500 恰為
1−1/√groupsize = frozen gate pyc（中途編輯快照）多餘 `/sqrt(gs)` 之簽名。
旁證控制輪 `gate_engine_vs_hf_curgate`（13:55，僅附加鍵解析的 21c5581 版跑單後綴 engine）：
rc=1、0.8s 即 `KeyError`（查不到 sidecar 鍵）→ 印證 engine 為單後綴約定、該版閘不兼容；
由 0df8c5b dual-spelling 版取代後 [Q] 全過。**結論：engine 的 [Q] 偏差純屬工具-era
錯配，engine 本身 codes/佈局與 HF 一致；其對 HF 之實際偏差僅 pass-through scale 域
（BY DESIGN 範圍）。**

### 3c. gate_official_vs_hf（pinned 0df8c5b 閘，candidate=official 合同檔）
**verdict FAIL（failures 2）**（14:36–15:08:51，`scratch/sol/chain_gate_official_vs_hf.log`、
`scratch/sol/gate_official_vs_hf.json`）：[S] 結構 250/250 PASS、[Q] 數值 **250/250 PASS**
（quant cos median 0.9999561；`below_cos_min 50` 全為 50 筆 qkv 的 file-order 天然低值，
qkv_layout 檢核 grouped cos min 0.9999607 / max 0.9999611 ✓ 佈局正確）、
[P] pass-through **283/285** byte-identical。僅存的 2 筆 failure 即 official 檔自身的
**已記載缺陷**（`model_manifests/manifest_official.json` known_defects：token_refiner
fused-qkv 以 grouped 存放、HF 規範為 per-head 交錯）：
`token_refiner.blocks.0.attn.qkv_proj.weight`（sha b9ef84c3… != ref ee06574c…）、
`token_refiner.blocks.1.attn.qkv_proj.weight`（sha 1600c49f… != ref f196814d…）。
→ 首個偏離即上述第一筆；偏離原因與數目**全部**可由官方 manifest 既有記載解釋，
無新增偏離。此前 frozen-era 配對對同一檔案給出 failures 202（[Q] 200 敗，
relrms 0.875/0.9375 多餘除法簽名），屬工具-era 誤判，已由 0df8c5b 內建 dual-spelling
解析 + 單一 dequant 除法排除（對照留檔：13:40 SUMMARY failures 202 vs 15:08 failures 2）。

### 3d. 10:34 時點的「未修正閘對 built」留檔（漂移事故證據，非正式閘）
10:34 曾以「10:34 快照」的 gate+convrot 配對跑 built：[S0] 250/250 ✓、[P] 285/285 byte-identical ✓、
qkv 佈局 grouped cos 0.99995 ✓，但 [Q] 200/250 FAIL（cos≈0.99994、relrms 0.875/0.9375 = 1−1/gs，
即後來 commit 21c5581 移除的多餘 `/sqrt(gs)`）；該 FAIL 屬工具側、非產物位元組（10:48 修正後
同檔案 [Q] 轉為 0 失敗）。細節留檔 `scratch/sol/gate_built_vs_hf.json`（最終內容以本輪為準）與
`scratch/sol/chain_gate_built_vs_hf.log` 11:06–11:11 時段。

## 4. compare_bytes（逐 tensor 交叉比對）

修正偵測邏輯（雙/單後綴皆可，門檻數值不變）之 `scratch/sol/compare_bytes_v2.py` 結果
（rc=0，dur 899s，`scratch/sol/compare_bytes_v2.json`）：

- **verdict：FAIL**（門檻照原，未放寬）
- **B（built pass-through 285 筆 vs HF golden）：mismatch 0** ✓✓（含 2 筆 qkv，
  逐位元組相同 — 與閘 [P] 285/285、audit 12/12 抽樣三方互證）。
- **C（built codes vs official codes）**：exact_frac **0.9132**、within1_frac
  **0.9999986**、worst subject `blocks.5.adaln_proj.linear.weight`
  exact 0.9084 / max_abs_dev 2。band 要求 `exact>=0.99 且 within1>=0.9999` →
  within1 通過、**exact 未過**（0.9132 < 0.99）。差異全為 ±1 邊界翻轉、
  比例恰與 parity 內部 butterfly-vs-矩乘 翻轉率（8.6–9.0%）吻合：
  官方 code 並非由本 butterfly 線產生（其产生線在邊界四捨五入上相差約 1 LSB）。
  首個偏離證據：C 最差 subject 清單見 JSON `C_per_subject_worst`。
- A（built vs backup＝engine 補丁前快照、即舊一代 build 產物）：in-backup 偏離 279 筆、
  out-of-backup 偏離 255 筆。注意此項基准為「舊 build/engine 血緣」，非 HF golden；
  與現行契約（pass-through 以 HF 為準、codes 以 butterfly 線重算）方向相反，
  標籤 `BUILDER_FAIL_CANDIDATE` 係 04:31 舊血緣語義（見 §6），僅供普查。
- E（engine 現檔 pass-through vs HF）：偏離 284/285（patch 重寫區，manifest_engine
  BY DESIGN 範圍）✓ 與 engine 閘 [P] 1/285 互證。
- 時間註：本輪（13:40–13:55）比對對象為轉形前（dd098ba9）built；14:14 主線轉形僅動
  鍵名，[P]/[Q] 重跑全過（§2/§3a），B/E 類結論不受影響。

## 5. EINTR 事故與 ei_retry 加固記錄

- 04:34 CST（前一轮）：build1 於 `os.listdir(out_dir)` 拋 `InterruptedError [Errno 4]`（SSD2T
  卷於 ComfyUI 重載期間的瞬斷），rc=1——當時 `ei_retry` 尚未存在。
- 加固：`scripts/build_int8_convrot.py` 加入 `ei_retry(fn, tries=10, delay=0.25)`（含 listdir /
  remove / st_create 呼叫點全包），註明「瞬斷、以重試驗證」。鏈側
  `scratch/sol/run_chain.py::delete1` 亦加同款 10 次退避重試。
- 本輪 build1/build2 於 ei_retry 之下完成，無殘留 `*.writing`（builder 啟動時自動清除舊
  `*.writing`，09:12:53 日誌有「removed stale leftover」記錄）。
- 另一插曲：09:03 時 `scripts/st_io.py` 正處重構中途，`st_create → build` 拋
  `NameError: name 'build' is not defined`（st_io 屬本 watchdog 唯讀範圍，不得修改）；
  故以 `scratch/sol/build_stub.py` 注入 `st_io.build` 佔位後照常建置（shim 記錄
  「[shim] st_io.build stub injected (mid-refactor NameError repair)」）。事後 st_io 已被
  主線補全（11:3x 實測 `st_create` 可用）。

## 6. 已知缺口

- **GPU tap 閉環未跑**：Metal/ComfyUI 端對本 built 檔的實際載入與 tap 比對尚未執行
  （本任務禁 GPU；屬後續閘）。
- engine 檔（01:02 產生）與 built 的血緣：engine 由 official 補丁而來、早於本 built；
  compare_bytes 的 A 類標籤（BUILDER_FAIL_CANDIDATE）係 04:31 時點「engine 應逐位元組等於
  built」之舊血緣假設，與現行 lineage（engine←official 補丁）不符，判讀時須留意。
- 10:48 閘的 groupsize/sidecar 註解斷言「shipped official 採附加式」與實測相反
  （official/engine 皆為單後綴）；已由 14:00/14:34 commit `0df8c5b` 解決——現行閘內建
  dual-spelling 解析、builder 自此改發 strip 鍵，主線並已於 14:14 將 built 檔原地轉為
  strip 慣例（sha 0a52549c…、size 34,038,912,128；見 §1/§2）。15:28–15:48 以 pin 副本
  閘對轉形後 built 重跑：**PASS、failures 0** ✓✓（`chain_gate_built_vs_hf.log` 15:48:43）。

## 7. 結論

| 閘 / 檢核 | 結果 | 關鍵數字 | 備註 |
|---|---|---|---|
| parity（內部，butterfly vs 矩乘） | PASS (rc0) | codes 翻轉 8.647% / 9.035%，max\|scale diff\| 1.54e-05 / 6.12e-05 | 邊界四捨五入，非系統性偏差 |
| repro_compare（雙跑重現） | **PASS** | 1035/1035 tensor 全同、whole_identical=true、匯總 sha `dd098ba9…` 相同 | 門檻未放寬 |
| gate_built_vs_hf | **PASS** | failures **0**；[P] 285/285 byte-identical；qkv grouped cos min 0.9999527（12:23 輪，轉形前檔）；15:48 pinned 重跑（轉形後現盤檔）同 PASS failures 0 | 兩世代工具皆過 |
| gate_engine_vs_hf | FAIL（by design） | failures 284（[Q] 250/250 全過；[P] 284 = patch 重寫區） | 首個偏離 `audio_patch_proj.bias` sha 對；manifest_engine 已宣告 BY DESIGN |
| gate_official_vs_hf | FAIL（記載缺陷） | failures **2**（[Q] 250/250 全過；[P] 283/285） | 恰為 manifest_official known_defects 兩筆 token_refiner qkv，無新增偏離 |
| compare_bytes_v2 | FAIL（門檻照原） | B mismatch 0/285 ✓；C codes exact 0.9132 < 0.99、within1 0.9999986 ✓；worst `blocks.5.adaln_proj.linear` max_abs_dev 2 | 差異全為 ±1 邊界翻轉，比例與 parity 翻轉率吻合——built codes 走 butterfly 線，與官方 code 產生線在邊界上差約 1 LSB |
| asset_audit（manifest 更新後） | **AUDIT_PASS** | problems=0；built 抽樣 12/12（含 2 筆 qkv）逐位元組同 HF | 見附錄 |

**整體 VERDICT = PARTIAL**：建置鏈完整跑完、雙跑逐位元組重現 PASS、built 檔對 HF golden
三項核心檢核（結構/數值/pass-through）全數 PASS 且經工具兩世代與檔案轉形後多重復核；
未滿項為 compare_bytes 的 C 類 exact-0.99 帶（butterfly 血緣 vs 官方 code 血緣的 LSB
邊界翻轉，±1 內 99.99986%）與官方/引擎兩檔自有的記載偏差（非本次 built 之過）；
GPU tap 閉環仍未跑。門檻全程未放寬。

## 附錄：asset_audit 更新後最後幾行

manifest `expected_sha256` 改為現盤實測 `0a52549c…` 後執行
`scripts/asset_audit.py`（完整輸出 `scratch/sol/asset_audit_after_manifest_fix.log`）：

```
OK manifest_h3c_built.json:minimax_h3_ref2va_int8_convrot_h3c: sha match (cached)
OK manifest_h3c_built.json:minimax_h3_ref2va_int8_convrot_h3c: 12 sampled passthrough tensors byte-identical to HF (incl 2 qkv)
INFO manifest_h3c_built.json:h3c_built_FL2VA_symlink: sha pending (recorded size/mtime checked)
INFO manifest_h3c_built.json:h3c_built_FL2VA_symlink: read_only declared but writable (uchg pending)
...
OK manifest_production.json:qwen3vl_32b_te_nvfp4_awq: sha match (cached)
AUDIT_SUMMARY assets_paths_checked=10 problems=0
AUDIT_PASS
AUDIT_EXIT=0
```

（中間行含 production 各檔 OK 與 official/engine 的 INFO freeze 提示，全長見留檔。）

