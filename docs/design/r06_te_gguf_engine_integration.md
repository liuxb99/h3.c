# R06 — TE-side GGUF 引擎整合需求（findings only，未改引擎）

日期：2026-12-05（UTC+8）｜基準：hub `1d79d92`（docs/evidence/h3_r08_emu 分支）
工作分支：`r06_te_gguf`（worktree `wt-h3c-tegg`）｜R17 參考：`wt-h3c-te` 分支 `r17_te_lifecycle`（diff --stat 僅讀，未 merge）

## 0. 產出物（本輪建成）

來源：官方 `MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/`（14 shard，audit §2 14/14 oid 相符；arch `Qwen3VLForConditionalGeneration`，model_type `qwen3_vl`）。farm 純 symlink（`tools/te_gguf/farm_te_hf.sh`）。

工具鏈：llama.cpp 官方 prebuilt release **b13005**（macos-arm64 tarball；`llama-quantize` 與 `convert_hf_to_gguf.py` + `gguf-py` 取自同名 tag codeload 源碼 tar，torch 2.15.0/numpy 2.5.5 uv venv）。

| 檔（/Volumes/SSD2T/models/MiniMax-H3-gguf/TE/） | tier | bytes | sha256 |
|---|---|---|---|
| minimax_h3_te_qwen3vl-f16.gguf | f16 | 65,531,576,256 | 見 te_gguf_sha256.txt |
| minimax_h3_te_qwen3vl-q5_k_m.gguf | Q5_K_M | 見驗證報告 | 見 te_gguf_sha256.txt |
| minimax_h3_te_qwen3vl-q4_k_m.gguf | Q4_K_M | 見驗證報告 | 見 te_gguf_sha256.txt |
| mmproj-minimax_h3_te_qwen3vl-f16.gguf | vision 伴隨 | 1,196,794,848 | 見 te_gguf_sha256.txt |

Convert 峰值 RSS：text 5.9GB / mmproj 0.5GB（`/usr/bin/time -l` 記錄）；quantize 走 `--max-buffer-size` 預設 8192 rows、6 threads、nice 10。Strata 8080 全程未觸碰（前后 pid 55853、`/v1/models` sha `f38e9802…` 不變）。

## 1. GGUF 內容（已核）

- text GGUF：**707 tensors**（= 14 shard 中非 `model.visual.*` 全部權重；vision 352 tensors 在 mmproj）。dims 為 ggml 反序（HF `[rows, cols]` ↔ GGUF `[cols, rows]`）。
- 本 build 转换器（b13005）TE 名字后缀实测：`attn_q/attn_k/attn_v/**attn_output**/attn_norm/attn_q_norm/attn_k_norm/ffn_gate/ffn_up/ffn_down/ffn_norm` + 顶层 `token_embd/output/output_norm`（o_proj → **attn_output**，非旧名 attn_out）。1D norm 保留 **F32**（type 0，实测 257 张）。
- 量化配方實測（逐 tensor 表核對）：兩量化檔同構——`attn_q/attn_k/attn_output/ffn_gate/ffn_up`+`token_embd` = Q4_K（Q4 檔，385 張）或 Q5_K（Q5 檔）；`attn_v` 與 `ffn_down` 逐層交替一半升 Q6_K（各 32 張）；`output.weight` = Q6_K；norm 皆 f32 保留。Q6_K 共 65 張 = attn_v×32 + ffn_down×32 + output.weight。`token_embd` dims HF [151936,5120]。無 Q8_0。
- tokenizer KV（clean-room GGUF  reader 核對）：`tokenizer.ggml.model=gpt2`、`pre=qwen2`、tokens **151936**（0..151642 標準 Qwen base + 26 added specials 151643..151669：`<|endoftext|>`=151643、`<|im_start|>`=151644、`<|im_end|>`=151645、vision/tool/think specials 續、其餘到 151935 為 `[PADxxxxx]` 佔位，對應 embed 151936 行中 151670..151935 的無效保留行）、merges 151387、bos 151643（add_bos=false）、eos 151645、pad 151643、normalizer nfc、chat_template 完整寫入。
- **Tokenizer 相容性判定：相容。** 引擎 `h3_tokenizer_load()` 讀 `FL2VA/tokenizer/tokenizer.json`（sha `a5d85b6dcc53…`，與 GGUF token 表同源同值）；GGUF 內嵌 token/merge/special id 與 HF `tokenizer_config` special map 逐一相符。注意 `text_encoder/vocab.json` 本機副本**截斷損毀**（2,776,833B，NUL 填充，char 2,310,658 後斷 JSON）且 sha `a65a4725…` ≠ audit 記錄的乾淨版 `ca10d7e9…`（乾淨副本在 `FL2VA/tokenizer/vocab.json`，151643 條完整）；`text_encoder/merges.txt`（151387 行，sha `599bab54…`）與 `tokenizer/merges.txt`（143572 行，`5648835c…`）不同檔——GGUF 用 text_encoder 版（較全）✔。驗證器 `--ref-vocab` 指乾淨副本。

## 2. 引擎 TE 現況（讀碼證據）

- `h3_text_encoder.c`（864 行）：只經 `h3_weight_store_open(dir)`（`h3_weights.h`）讀 **safetensors**，按 HF 名逐張載入：`model.language_model.embed_tokens.weight`（TEXT_VOCAB×5120）、`model.language_model.layers.%d.{input_layernorm,self_attn.q/k/v/o_proj,q_norm,k_norm,post_attention_layernorm,mlp.gate/up/down_proj}.weight`（HIDDEN=5120）。dtype 路徑：`h3_weight_load_bf16/_f32/_i8/_u8( comfy_quant sidecar)`/`_bf16_auto`。TE 目前**零 GGUF 引用**。
- DiT 側已有 R01 unified-loader fallback：`h3_weights_set_gguf_fallback()` 註冊 `h3_dit_gguf` binding，查不到的名字自 GGUF 補（`h3_weights.c`）。dispatcher（`h3_dit_gguf.h`）目前僅认：`IQ1S_METAL`（resident Metal matmul）、`BF16_UPLOAD`、`F32_UPLOAD`、adaln/rope meta；**任何其它 ggml_type 明確報錯**。
- TE 权重目錄由 `h3.c` inventory（`FL2VA/text_encoder` 目錄掃描 .safetensors）決定。

## 3. 要吃掉本 ladder GGUF，引擎需要（依依賴順序）

1. **名字映射層**：GGUF 名（`token_embd.weight`、`blk.N.attn_q.weight`、`output.weight`…）↔ 引擎 HF 名。最小改動：TE 端也走 `h3_weights_set_gguf_fallback()` + binding 前做雙名註冊（converter 同時寫 `aliased` 索引，或引擎加 12 條後綴映射表，見驗證器 `SUF_MAP` 即現成清單）。
2. **type dispatcher 擴充**：新增 `DISP_Q4K_METAL`/`DISP_Q5K_METAL`/`DISP_Q6K_METAL`（k-quant dequant Metal kernel；Q4_K 塊格式與 DiT ladder Q4_K 同種，可複用 `h3_gguf_metal` 基礎，Q5_K/Q6_K 需新 kernel——本 ladder 的 ffn_down/output 走 Q6_K，無法繞過）。實測配方不含 Q8_0，`token_embd` 分別為 Q4_K/Q5_K，引擎 embedding stream 現行吃 bf16/f32——要嘛加對應 dequant kernel，要嘛 quantize 時加 `--token-embedding-type f16` 重出。
3. **轉置慣例**：GGUF `[cols, rows]` 即 HF 權重的轉置；引擎 matmul 鍵已按 GGUF 原生 layout 吃 DiT ladder，TE kernel 路徑需同樣按反序 shape 驗證（`h3_weight_load_bf16` 的 shape 斷言是 HF 序，GGUF 路徑需放開或經映射換序）。
4. **R17 生命週期接點**（`r17_te_lifecycle` diff：新增 `h3_cond_io.c/h` 899+91 行、`h3.c` +61、`main.c` ±33、tools/cond_diff.py、cond_roundtrip_test.c）：cond-file manifest 目前記錄 TE 檔 sha 與 tokenizer sha。GGUF 化後只需把 manifest 的檔清單換成本表四檔（+farm sha），**hidden-state 語義與 cond-file 內容不受權重容器格式影響**；`--dump-cond/--cond-file` 流程零改動。獨立 TE 服務（分布式路徑）若改 llama.cpp/Metal 載 GGUF，本輪 Q4_K_M/Q5_K_M cosine 表（驗證報告）即其權重保真度憑證。
5. **不需要**：動 Strata、動 tokenizer 檔、動 cond 二进制格式。

## 4. 風險/未解

- Q5_K kernel 不存在（僅 Q4_K 同源可借）→ 若先上 Q4_K_M 可繞過。
- `output.weight`（lm_head）在 llama-quantize 預設被 quantize；引擎 TE 側是否用 lm_head 取 cond hidden state（R17 用法：cond 取 hidden states，不需 logits）——若是，`--leave-output-tensor` 或忽略 output 皆可，尺寸非問題。
- mmproj token/merge 來源是 `tokenizer/` 目錄（143572 merges 較少版），與 text GGUF 的 151387 版不同源；vision 塔不用 tokenizer，僅為元資料噪音，記錄在案。
