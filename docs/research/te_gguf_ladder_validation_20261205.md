# h3-unified R06 — TE GGUF ladder 驗證報告（2026-12-05）

Round 1 of R06（unified model layer）：TE 側 GGUF ladder 製作與數值驗證。來源審計見 `production_assets_audit_20261205.md`（TE 原本零 GGUF）。本報告配套設計文件：`docs/design/r06_te_gguf_engine_integration.md`；逐 tensor 全表：`docs/research/te_gguf_tensor_inventory_20261205.md`。

## 0. 判定摘要

| 項 | 判定 |
|---|---|
| Tensor 對拍（707 HF text tensors ↔ 3 檔 GGUF） | **PASS**：707/707 映射、0 缺、0 多、0 shape 不一致（逐行表見附檔，14-shard 非 visual 全部；vision 352 tensors 在 mmproj） |
| f16 GGUF 數值 vs 原 bf16 | **PASS**：93/93 cosine=1.000000、maxerr=0（bf16⊂f16 無損） |
| Q5_K_M cosine 門檻（≥0.995） | **PASS** 93/93（最低 0.999165） |
| Q4_K_M cosine 門檻（≥0.995） | **PASS** 93/93（最低 0.996765） |
| maxerr ≤ 2.5%×RMS 嚴門檻 | 兩量化檔各 **60/93 FAIL**（僅此門檻；原因見 §3 分析，未假 PASS） |
| Tokenizer 相容 | **PASS**（§4） |
| Tokenizer/hidden-states/conditioning 端到端 A/B（引擎 --dump-cond 對 GGUF） | **BLOCKED_INTEGRATION**：引擎 TE loader 目前只吃 HF safetensors，無 GGUF 載入路徑（§5）；數值對拍證據先行交付 |

## 1. 產物清單（/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/）

| 檔 | 位元組 | SHA256 |
|---|---|---|
| minimax_h3_te_qwen3vl-f16.gguf | 65,531,576,256 | 9dde63838752788b004d54a3ffdada9536b534b2b102490d01a1d1def0347efd |
| minimax_h3_te_qwen3vl-q5_k_m.gguf | 23,214,832,576 | ceb29b37e97cb4d181238813e826fa2d682df340ca8484b9603571bafd13e27c |
| minimax_h3_te_qwen3vl-q4_k_m.gguf | 19,762,150,336 | c7a4a484a6bc2ffb2467b76853302747be3a6fd8b5499ec13e09142fbc3fabc0 |
| mmproj-minimax_h3_te_qwen3vl-f16.gguf（vision 部分） | 1,196,794,848 | 3a5087db28eae8dae028098b8c858273c83f70a6b07633d2b33e6c97fb92bce7 |

工具鏈：llama.cpp release **b13005**（commit `0a069810e`，version 1.1.1-dev）macos-arm64 官方 prebuilt `llama-quantize`（未編譯）；`convert_hf_to_gguf.py` + gguf-py 取自同 tag 源碼 tarball。量化指令：`llama-quantize f16 out TIER 6`（positional nthreads=6，nice -n 10，峰值 RSS：Q5 6.6GB / Q4 5.4GB，無 imatrix → 無 KLD 輸出）。轉換輸入：HF farm（symlink，不複製資料）於 `TE/farm/`，來源 `MiniMaxAI/MiniMax-H3/FL2VA/text_encoder`（14 shards，oid 14/14 對過 index）。

## 2. 逐 tier 型別配方（實測，mapped=707）

- f16：f16×450 + f32×257（1D norm 保留 f32）
- Q4_K_M：Q4_K×385 + Q6_K×65 + f32×257；Q5_K_M：Q5_K×385 + Q6_K×65 + f32×257
- 兩量化檔同構配方：`attn_q/k/output`、`ffn_gate/up`、`token_embd`（HF [151936,5120]）走基數 tier；`attn_v` 與 `ffn_down` 半數（逐層交替，各 32 張）+ `output.weight` 升 **Q6_K**（65 張）；norm 保留 f32；無 Q8_0。
- 對拍驗證器 `scripts/te_gguf_validate.py`：clean-room numpy 移植 b13005 `dequantize_row_q4_K/q5_K/q6_K/q8_0`（q4_K 144B/256、q5_K 176B/256、q6_K 210B/256），對照原 safetensors bf16，抽樣 8 層 ×10 類 + embed head/tail 128 行 + lm_head head/tail + output_norm = 93 tensor。逐 tensor 核對表產生器：`scripts/te_gguf_tensor_table.py`。

## 3. 逐 tensor cosine 表（93 筆）

判讀：**q4 與 q5 同 tensor 的 maxerr 比 ≈1.96**（Q4_K 步長恰為 Q5_K 兩倍）且 q6_K tensor 誤差明顯更小、f16 全對拍 zero-error——反量化移植正確、誤差源于權重 outlier 尾部（bf16 真實權重 RMS 小、單點可达 10-50×RMS，K-quant 以 per-16 scales 保 outlier，絕對誤差集中在 outlier 上，故 max|err| 普遍落在 2-3×RMS，超出「2.5%×RMS」嚴苛門檻；此門檻對量化檔幾乎必然觸發，如實記錄，不假 PASS）。cosine 整體門檻（0.995）兩檔全過。

| label | ggml type (q4/q5) | cos f16 | cos Q5_K_M | maxerr/RMS Q5 | cos Q4_K_M | maxerr/RMS Q4 |
|---|---|---|---|---|---|---|
| L0.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L0.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L0.attn_q | q4_k/q5_k | 1.000000 | 0.999339 | 41.5% | 0.997421 | 88.2% |
| L0.attn_k | q4_k/q5_k | 1.000000 | 0.999329 | 28.6% | 0.997386 | 58.8% |
| L0.attn_v | q6_k/q6_k | 1.000000 | 0.999837 | 9.6% | 0.999837 | 9.6% |
| L0.attn_output | q4_k/q5_k | 1.000000 | 0.999329 | 111.4% | 0.997381 | 210.6% |
| L0.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L0.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L0.ffn_gate | q4_k/q5_k | 1.000000 | 0.999314 | 44.3% | 0.997323 | 92.3% |
| L0.ffn_up | q4_k/q5_k | 1.000000 | 0.999320 | 41.5% | 0.997347 | 74.2% |
| L0.ffn_down | q6_k/q6_k | 1.000000 | 0.999823 | 91.2% | 0.999823 | 91.2% |
| L3.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L3.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L3.attn_q | q4_k/q5_k | 1.000000 | 0.999279 | 32.6% | 0.997189 | 65.1% |
| L3.attn_k | q4_k/q5_k | 1.000000 | 0.999315 | 34.7% | 0.997329 | 70.1% |
| L3.attn_v | q6_k/q6_k | 1.000000 | 0.999834 | 13.4% | 0.999834 | 13.4% |
| L3.attn_output | q4_k/q5_k | 1.000000 | 0.999348 | 66.5% | 0.997457 | 130.3% |
| L3.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L3.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L3.ffn_gate | q4_k/q5_k | 1.000000 | 0.999298 | 39.7% | 0.997276 | 83.3% |
| L3.ffn_up | q4_k/q5_k | 1.000000 | 0.999329 | 61.7% | 0.997380 | 137.5% |
| L3.ffn_down | q6_k/q6_k | 1.000000 | 0.999769 | 123.3% | 0.999769 | 123.3% |
| L9.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L9.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L9.attn_q | q4_k/q5_k | 1.000000 | 0.999306 | 41.4% | 0.997293 | 78.2% |
| L9.attn_k | q4_k/q5_k | 1.000000 | 0.999320 | 56.2% | 0.997351 | 110.0% |
| L9.attn_v | q4_k/q5_k | 1.000000 | 0.999330 | 17.6% | 0.997385 | 38.0% |
| L9.attn_output | q4_k/q5_k | 1.000000 | 0.999347 | 113.2% | 0.997453 | 224.5% |
| L9.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L9.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L9.ffn_gate | q4_k/q5_k | 1.000000 | 0.999335 | 48.2% | 0.997407 | 108.8% |
| L9.ffn_up | q4_k/q5_k | 1.000000 | 0.999338 | 38.4% | 0.997416 | 71.6% |
| L9.ffn_down | q4_k/q5_k | 1.000000 | 0.999327 | 124.5% | 0.997373 | 262.0% |
| L15.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L15.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L15.attn_q | q4_k/q5_k | 1.000000 | 0.999321 | 32.5% | 0.997353 | 75.1% |
| L15.attn_k | q4_k/q5_k | 1.000000 | 0.999321 | 48.0% | 0.997354 | 97.6% |
| L15.attn_v | q4_k/q5_k | 1.000000 | 0.999330 | 18.9% | 0.997386 | 34.3% |
| L15.attn_output | q4_k/q5_k | 1.000000 | 0.999346 | 51.5% | 0.997449 | 100.2% |
| L15.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L15.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L15.ffn_gate | q4_k/q5_k | 1.000000 | 0.999339 | 55.0% | 0.997420 | 123.3% |
| L15.ffn_up | q4_k/q5_k | 1.000000 | 0.999338 | 33.5% | 0.997418 | 68.9% |
| L15.ffn_down | q4_k/q5_k | 1.000000 | 0.999337 | 121.5% | 0.997414 | 256.2% |
| L22.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L22.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L22.attn_q | q4_k/q5_k | 1.000000 | 0.999331 | 26.3% | 0.997392 | 64.1% |
| L22.attn_k | q4_k/q5_k | 1.000000 | 0.999329 | 33.5% | 0.997383 | 68.2% |
| L22.attn_v | q6_k/q6_k | 1.000000 | 0.999835 | 11.2% | 0.999835 | 11.2% |
| L22.attn_output | q4_k/q5_k | 1.000000 | 0.999345 | 56.5% | 0.997444 | 121.3% |
| L22.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L22.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L22.ffn_gate | q4_k/q5_k | 1.000000 | 0.999337 | 64.1% | 0.997412 | 138.9% |
| L22.ffn_up | q4_k/q5_k | 1.000000 | 0.999339 | 44.4% | 0.997421 | 92.5% |
| L22.ffn_down | q6_k/q6_k | 1.000000 | 0.999838 | 96.7% | 0.999838 | 96.7% |
| L31.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L31.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L31.attn_q | q4_k/q5_k | 1.000000 | 0.999326 | 34.4% | 0.997372 | 67.2% |
| L31.attn_k | q4_k/q5_k | 1.000000 | 0.999312 | 53.7% | 0.997317 | 94.3% |
| L31.attn_v | q6_k/q6_k | 1.000000 | 0.999836 | 11.1% | 0.999836 | 11.1% |
| L31.attn_output | q4_k/q5_k | 1.000000 | 0.999345 | 96.4% | 0.997447 | 176.2% |
| L31.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L31.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L31.ffn_gate | q4_k/q5_k | 1.000000 | 0.999328 | 44.8% | 0.997380 | 106.0% |
| L31.ffn_up | q4_k/q5_k | 1.000000 | 0.999339 | 38.8% | 0.997421 | 76.0% |
| L31.ffn_down | q6_k/q6_k | 1.000000 | 0.999835 | 106.2% | 0.999835 | 106.2% |
| L42.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L42.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L42.attn_q | q4_k/q5_k | 1.000000 | 0.999316 | 44.1% | 0.997334 | 80.0% |
| L42.attn_k | q4_k/q5_k | 1.000000 | 0.999304 | 28.3% | 0.997284 | 59.5% |
| L42.attn_v | q4_k/q5_k | 1.000000 | 0.999308 | 19.6% | 0.997301 | 35.7% |
| L42.attn_output | q4_k/q5_k | 1.000000 | 0.999340 | 109.5% | 0.997427 | 222.0% |
| L42.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L42.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L42.ffn_gate | q4_k/q5_k | 1.000000 | 0.999322 | 63.8% | 0.997355 | 139.7% |
| L42.ffn_up | q4_k/q5_k | 1.000000 | 0.999322 | 42.4% | 0.997354 | 84.6% |
| L42.ffn_down | q4_k/q5_k | 1.000000 | 0.999314 | 91.8% | 0.997325 | 199.3% |
| L63.attn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L63.ffn_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L63.attn_q | q4_k/q5_k | 1.000000 | 0.999335 | 43.2% | 0.997408 | 113.0% |
| L63.attn_k | q4_k/q5_k | 1.000000 | 0.999317 | 28.3% | 0.997335 | 61.0% |
| L63.attn_v | q6_k/q6_k | 1.000000 | 0.999829 | 24.4% | 0.999829 | 24.4% |
| L63.attn_output | q4_k/q5_k | 1.000000 | 0.999344 | 146.8% | 0.997442 | 297.6% |
| L63.attn_q_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L63.attn_k_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |
| L63.ffn_gate | q4_k/q5_k | 1.000000 | 0.999339 | 61.4% | 0.997420 | 127.0% |
| L63.ffn_up | q4_k/q5_k | 1.000000 | 0.999340 | 55.7% | 0.997426 | 127.3% |
| L63.ffn_down | q6_k/q6_k | 1.000000 | 0.999827 | 206.6% | 0.999827 | 206.6% |
| embd.head | q4_k/q5_k | 1.000000 | 0.999165 | 60.0% | 0.996765 | 84.0% |
| embd.tail | q4_k/q5_k | 1.000000 | 0.999356 | 16.3% | 0.997487 | 28.4% |
| lm_head.head | q6_k/q6_k | 1.000000 | 0.999860 | 12.4% | 0.999860 | 12.4% |
| lm_head.tail | q6_k/q6_k | 1.000000 | 0.999735 | 23.2% | 0.999735 | 23.2% |
| output_norm | f32/f32 | 1.000000 | 1.000000 | 0.0% | 1.000000 | 0.0% |

## 4. Tokenizer 驗證

- GGUF 內嵌：`tokenizer.ggml.tokens` **151936**（= embed 行數）、merges **151387**、`pre=qwen2`、model=gpt2（byte-level BPE + nfc normalizer）、bos=151643、eos=151645、add_bos=false、chat_template 5292 chars 完整內嵌。
- 與乾淨 `FL2VA/tokenizer/vocab.json`（151643 條）**逐 token 前綴完全一致**，GGUF 多出的 293 個（151643..151935 區間之後的 PAD 佔位對應 embed 保留行）為合法保留行。
- 檔 sha（核對用）：tokenizer.json `a5d85b6dcc53…`、乾淨 tokenizer/merges.txt `5648835c…`（143572 行）、text_encoder/merges.txt `599bab54…`（151387 行，GGUF 採用本版，較全）、text_encoder/vocab.json `a65a4725…`（本機副本截斷損毀，勿用；乾淨副本 ca10d7e9… 見審計文件）。
- hidden-states/conditioning 相容性：權重路徑與 token 表皆與現行引擎 `h3_tokenizer_load()`（讀 FL2VA/tokenizer/tokenizer.json）同源同值；引擎 conditioning 輸出本身不受容器格式影響（見 §5）。

## 5. 引擎整合需求（findings，本輪未改引擎）

詳見 `docs/design/r06_te_gguf_engine_integration.md`。重點：引擎 TE 端現行只讀 HF safetensors（`h3_text_encoder.c`/`h3_safetensors.c` 路徑），`h3_gguf.c`/Metal dispatcher 只覆蓋 DiT ladder；要吃本 ladder 需（a）名字映射層（SUF_MAP 現成清單，o_proj→`attn_output` 新名）、（b）Q4_K/Q5_K/Q6_K dequant dispatcher 擴充、（c）GGUF 反序 shape 慣例處理。**conditioning 端到端 A/B（引擎 --dump-cond 吃 TE GGUF）因 (a)-(c) 未实現而 BLOCKED_INTEGRATION**，待引擎支線完成後補測；R17 cond-file 生命週期（`r17_te_lifecycle`：`h3_cond_io.c` 新增、manifest 記 TE/tokenizer sha）與 GGUF 容器正交，只需換 manifest 檔清單。

## 6. 資源與保護合規

Governor 僅單次唯讀 `admit.py status`（無長輪詢）；全程 CPU/mmap、nice 10，未動 Metal；Strata 8080（pid 55853）前後核對未變、/v1/models 回應正常（見提交時附記）。量化/驗證皆非 Metal。

## 7. 復現指令

```
tools/te_gguf/farm_te_hf.sh                                   # HF farm（symlink）
tools/te_gguf/quantize_te_ladder.sh                            # f16→Q5→Q4 ladder
scripts/te_gguf_validate.py --gguf <tier.gguf> --orig-dir <te_src> --ref-vocab <clean vocab.json> --tier <t>
scripts/te_gguf_tensor_table.py --te-dir <TE dir> --orig-dir <te_src> --out-md ...
```
