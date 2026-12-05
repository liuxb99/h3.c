# H3 R17 — TE 獨立生命週期與外部條件化檔（2026-12-05）

工作樹 `wt-h3c-te`，分支 `r17_te_lifecycle`（基線 docs/evidence/h3_r08_emu @ 21b33b4）。
Strata 8080 從頭到尾未觸碰；所有重型執行前先過 governor（:8095）。

## 0. 結論速記

- **H3C1 v2 條件化檔格式**落地（共享規範，供未來分散式 TE 服務用）：寫入端/讀取端
  皆於 `h3_cond_io.c`，讀取端 **fail-closed**（payload SHA、TE manifest SHA、
  tokenizer SHA、prompt 逐字比对，任一不符即拒絕載入）。
- 引擎三個旗標全部接線完成：`--dump-cond` / `--cond-file` / `--unload-te-after-encode`
  （main.c:293/347-350/510-513，參數守門 main.c:526-535；引擎端 h3.c:1596-1612 /
  1632-1646 / 1650-1676）。
- 合成 tokenizer UT **11/11 PASS**（含 tamper / 錯 tokenizer / 錯 prompt / v1 容器拒絕）。
- `tools/cond_diff.py` 純 stdlib 對拍工具：自比對 BIT-IDENTICAL (exit 0)，
  篡改檔 VERDICT 正確（cos=0.99464679、maxabs=7.56e-01、SHA 不符 exit 2）。
- **BLOCKED_RESOURCE（governor QUEUE/DENY）**：oracle bf16 TE（62.1GB）實跑 dump、
  quantized TE 對拍、e2e-lite 雙跑與 RSS 三方對照皆需 Metal；本輪系統 resident
  heavy（Strata 65.6GB 受保護 + director 14.5GB）+ wired 47–49% + swap 15.6GB，
  oracle-dump 宣告獲 **DENY**（committed 159GB > hard 115GB），e2e-condfile 獲
  **QUEUE**（連續 5 次嘗試，含 4×100s 重試）。未強行闖閘、未動任何生產服務。

## 1. 稽核事實（全部 file:line 實證）

| 事實 | 位置 |
|---|---|
| TE 載入點（原引擎）：`h3_text_encode_bf16` 於 prompt encode 時打開 TE safetensors | h3.c:1620-1627（調用點）、h3_text_encoder.c:812（函數定義） |
| TE 無獨立 free API：encode 函數自備 `cleanup:` 標籤，函數返回前即 `h3_gpu_free(gpu)` + `h3_weight_store_free(store)`（weights/activations 隨調用即釋） | h3_text_encoder.c:770-812（cleanup 區塊，實測 `h3_gpu_free`/`h3_weight_store_free` 於標籤內） |
| DiT 有 `h3_dit_free`（非 preview 路徑） | h3.c:1852（`if (!dit_is_cached) h3_dit_free(dit);`）；另 h3.c:59、h3.c:1147 |
| **TE 的對應函數不存在**（grep `h3_te_free` 全倉庫無匹配）；R17 以 `--unload-te-after-encode` 的語義＝「TE 本就在 encode 調用內釋放」，旗標輸出 RSS 實測行作為證據 | h3.c:1632-1646（log 行 `h3: TE lifecycle: ... resident now N MiB`，RSS 用 task_info 於 h3_cond_io.c:892） |
| 條件化消費端：denoise 讀 `ctx->conditioning_values/_tags`（bf16 hidden 緩衝） | h3.c:34-53（cache 結構/清除）、h3.c:79-84（尺寸計算）；cond-file 路徑把載入的 text 緩衝交還給同一結構 |
| 引擎目前無 negative-prompt 條件化（倉庫無 `negative` 參數）；檔格式已預留 `negative_*` 張量槽，待引擎支援時由 dump 端填入 | h3.c:1650-1676（dump 呼叫，negative 實參 NULL）、h3_cond_io.c dump meta `negative_prompt_present=yes/no` |

TE 目錄實證：`/Volumes/SSD2T/models/MiniMax-H3-h3c-built/FL2VA/text_encoder/` 內容為
`*.safetensors + tokenizer.json/tokenizer_config.json/vocab.json`（14 shards，62.1GB）。
註：目錄無 `merges.txt` → tokenizer 身分雜湊規範定義為 **tokenizer.json 檔的 SHA256**
（寫入端記錄、讀取端對本地目錄同名檔重算比對）。

## 2. H3C1 v2 檔格式（共享規範 — 分散式 TE 服務 contract）

```
header:  magic "H3C1" (4B) | u32 version=2 | u32 n_meta_keys
meta:    n_meta × { u32 key_len(含NUL) | key bytes | u32 val_len(含NUL) | val bytes }
  必含金額 11 個(UTF-8, NUL-terminated；寫入端 h3_cond_io.c:476-487、讀取端必要
  清單 h3_cond_io.c:655-658):
    engine                     — "h3c r17_te_lifecycle"
    format_note                — 格式註記（含「本修訂引擎無 negative 條件化分支，
                                 negative_prompt 逐字存放、空＝無」）
    prompt / negative_prompt   — 正/負 prompt 逐字
    tokenizer_id               — 自動偵測（本 TE = qwen3_vl）
    tokenizer_sha256           — tokenizer.json 檔 SHA256（hex）
    tokenizer_sha256_source    — "tokenizer_json"（目錄無 merges.txt 時的規範來源）
    te_model_sha256            — TE 目錄 manifest 的整體 SHA256（hex）
    te_manifest                — 逐檔清單 "name\tbytes\tsha256" 換行串接（身分离線可複驗）
    mask                       — mask 表示（"valid_token_range[0,tokens)" 或
                                 "span_marks(cond_text_tags)" 或 "none"）
    conditioned                — "1"/"0"（影像/音訊旁路條件是否存在）
tensor table: u32 n_tensors 後依序 × n_tensors:
    { u32 name_len(含NUL) | name | u32 dtype(1=bf16,2=f32,3=u8,4=u32)
      u32 n_dims | u64 dims[n_dims]
      u32 tap_len(含NUL) | tap字串（產出來源，如 "te.final_language_hidden"、
      "tokenizer.span_marks"、"span_marks(cond_text_tags)"）
      u64 nbytes }
attention-mask 表示: mask 張量以 cond_attention_mask(u8) 直接入檔；若 TE 輸出無顯式
    mask 則記錄 valid_token_range[0,tokens) 於 tap 欄（本引擎現狀）。
payload:  全部張量字節依 table 順序**連續**排列（table 完整在前、blob 在後）
trailer:  u8 integrity_flag=1 | sha256(payload) 32B
上限:     payload+headers ≤ 16 GiB（FILE_CAP）
```

讀取端 fail-closed 序列（任何一步失敗＝拒絕，絕不靜默載入）：
1. magic/version（v1 容器明確報 "unsupported version"）；2. 必要 meta 齊全；
3. tensor 必要名稱/上限（values/tags/token_ids）；4. 若本地 tokenizer 目錄可開 →
   重算 tokenizer.json SHA ≠ 檔值 → 拒；5. 本地 TE 目錄可掃 → manifest SHA ≠ 檔值 → 拒；
6. prompt meta ≠ 本次執行 prompt → 拒；7. 容器完整性：table+payload+33B==檔長、
   payload SHA==trailer==meta → 不符即拒（"payload SHA256 mismatch"）；
8. 值/標籤/token ids 維度與 element 數交叉一致性檢查。
本地模型檔不存在（分散式節點場景）→ 信任檔內 SHA（identity_note 註明 "assumed"）
——身分仍可被 cond_diff.py/離線稽核複驗。

## 3. 驗證結果（本輪實測）

### 3a. 合成 tokenizer 往返 UT（CPU，`tools/cond_roundtrip_test.c`）
以真 Qwen3VL tokenizer.json（vocab 151936）跑 UTF-8 prompt「測試 a horse」：
**ALL PASS（11 項）**：dump 寫檔→無 TE 載入回載→bf16 payload 位元全等→tags 精確→
token ids 經真 tokenizer 重播→同身分驗通行→錯 prompt 拒→**payload 篡改 SHA 拒**
(err: `cond-file: payload SHA256 mismatch (file corrupted)`)→**tokenizer SHA 不符拒**
(err 附重算 hex)→**v1 容器拒**（"unsupported cond format version"）。

### 3b. cond_diff.py（stdlib）自校
- clean vs clean：3 張量 cos=1.00000000 maxabs=0、meta 全等、SHA 相符 →
  **VERDICT: BIT-IDENTICAL (exit 0)**。
- clean vs tampered：values cos=0.99464679、maxabs=7.559e-01、SHA 不符 →
  **VERDICT: integrity check FAILED (exit 2)**。

### 3c. 引擎端 flag 語義（程式碼層驗證 + governor 記錄）
- `--cond-file` 路徑 **TE 完全不開**（h3.c:1596-1612：load 直接填 text，无
  `h3_text_encode_bf16` 調用）；`--dump-cond` 與 `--cond-file` 互斥（main.c:521-524）。
- RSS 三測（TE 常駐 vs unload vs cond-file 的執行期 ps/task_info 對照）與
  oracle/quant TE 的 C_oracle/C_quant 對拍表：**BLOCKED_RESOURCE — governor**：
  - `h3c-r17-oracle-dump`（12GB RAM+66GB Metal 宣告）→ **DENY**
    （"committed 159GB > hard 115GB", "WARN wired 47%"）。
  - `h3c-r17-e2e-condfile`（6+6GB）→ **QUEUE**（"predicted swap 16GB > warn 10GB"、
    wired 47→49%），100s×4 重試仍 QUEUE。Strata(65.6GB)/director(14.5GB) 常駐不動，
    free 僅 3GB——強跑會把機器的 swap 風險轉嫁給受保護服務，違反 AGENTS 保護令。
  - RSS 數值採集改用 `h3: TE lifecycle: ... resident now N MiB` log 行（task_info
    phys_footprint，h3_cond_io.c:892）——e2e 放行後即有實數。

## 4. 待辦（後續輪次）
1. governor 放行後：oracle bf16 TE `--dump-cond` 產 C_oracle（真 prompt 對），
   `--cond-file C_oracle` e2e-lite 短跑（--frames 4 --steps 2）與 TE 常駐基線對拍
   denoise loss（用 tools/cond_diff.py 引擎 latent dump 扩展）；記錄 RSS 三測。
2. quantized TE gguf（r07 線）dump 產 C_quant → cond_diff 出 cosine/maxabs 表。
3. 引擎加 negative-prompt encode 時，dump 端填 negative_* 槽（格式已備妥）。
4. 分散式 TE 服務直接以本格式 + meta SHA 欄作為跨機傳輸 contract（身分自驗證、
   載入端 fail-closed 已內建）。

## 5. 成品清單（本 worktree，commit 見 git log 'h3c R17:'）
- `h3_cond_io.c/.h`（~950 行，v2 格式編解碼 + manifest/tokenizer SHA + fail-closed）
- `h3.c`（cond-file 跳 TE、dump、unload 語義 log、互斥守門）、`main.c` 三旗標
- `tools/cond_roundtrip_test.c`（UT；建置：`make h3_cond_io.o` 後
  `cc -I. -o /tmp/cond_ut tools/cond_roundtrip_test.c h3_cond_io.o`）、
  `tools/cond_diff.py`
- 本證據文件 `docs/research/h3_r17_te_lifecycle_20261205.md`
