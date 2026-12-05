# R16 審計：h3.c 共用 Strata 文字編碼器可行性（2026-12-05）

結論：**直接共用 Strata 權重做 H3 conditioning = 架構不相容（FACT，三項獨立證據）**。
正確路徑 = 外部 conditioning 輸入模式保留（給未來真正相容的 engine 用），近期以
「TE 生命週期化 + conditioning 落盤 + 低位元 TE」達成 62.1GB TE 非常駐。

## FACT（逐項核對）

| 項目 | H3 官方 TE（原版 oracle） | Strata 8080 現行模型 | 相容? |
|---|---|---|---|
| 來源 | `MiniMax-H3-h3c-built/FL2VA/text_encoder`（14 safetensors, bf16, 62.1GB） | pack `gsq-rco-iq3_xxs-v339` ← `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_XXS`（76GB GGUF） | — |
| 架構 | `Qwen3VLForConditionalGeneration`（text: qwen3_vl，64 層、GQA kv=8、head_dim 128、MoE 無、hyperconn 無） | Qwen3.8-Flash-Next：**hybrid**（`ffn_gate_inp_shexp`/`ffn_*_shexp` shared-expert、`attn_gate`、`output_hc_down/up/norm` hyper-connections；index.txt 1079 tensors 實證） | ✗ |
| hidden_size | **5120**（config.json text_config） | **2560**（index.txt token_embd 2560×248320） | ✗（DiT cross-attn 維度對不上） |
| vocab/BPE | vocab 151936；merges.txt 1,671,839B（sha256[:16] 599bab5407508877）；vocab.json 2,776,833B | vocab 248320；merges.txt 3,353,258B；vocab.json 5,737,005B | ✗（token 序列都不相同，逐 id 對拍無基礎） |
| 量化 | bf16 原版（另有 r07 nvfp4 GGUF 24.3GB 路） | IQ3_XXS + GSQ-RCO + abliterated 微調 | ✗（權重數值不同源） |
| API 能力 | —（本地 safetensors 推理） | server 路由僅 /v1/chat/completions、/v1/messages、/v1/models、/slots、/props、/health、/mcp、/v1/status、/v1/vram（opt-in vram_elastic）；`/v1/embeddings`、hidden-taps 端點 **404 不存在**（實測） | ✗（無 conditioning 出口；新增端點=RDC 改動+另行批准） |

## INFERENCE
- 即使未來 Strata 加 taps 出口，2560→5120 需 adapter 且 Flash 與 Qwen3VL 語義空間
  不同（abliterated 微調過），「一般文字 embedding 冒充 H3 conditioning」為用戶明令禁止。
- Strata 是 MoE/hybrid+hyperconn，深層 hidden 對 prompt 語義的表徵與 Qwen3VL dense
  不同源——adapter 訓練需原版 TE 作 teacher，成本高、收益未證明 → 列 P2 研究項，
  不入本期 P0 產線。
- 本期最大可實現收益（不動 Strata）：
  1. **TE 生命週期化**（R7-R8 方向）：conditioning 編碼完成即卸載 TE；正/負 prompt
     conditioning 落盤 + SHA256 cache，同 prompt 不重編碼 → TE 從「常駐 62.1GB」變
     「僅編碼窗口占用」。
  2. **低位元 TE**：r07 nvfp4 GGUF（24.3GB）對拍原版 oracle 通過後作編碼窗口預設。
  3. **外部 conditioning 輸入模式**（h3.c 新功能）：`--cond-file`（落盤張量+元資料），
     提供時完全跳過內建 TE 載入 → 為未來相容 engine（含 Strata 系適配器）預留接口。

## UNKNOWN / 待辦
- nvfp4 TE 與 bf16 oracle 的 conditioning 誤差界（cosine、固定 latent 去噪對拍）——待 R17 實測。
- conditioning 落盤檔大小/寫入延遲（prompt tokens × 5120 × layers 選擇策略）——待設計實作。
- 若日後要做 Strata adapter：teacher=原版 TE 逐層輸出，trainer 離線，不動 8080。
