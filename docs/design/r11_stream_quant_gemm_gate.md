# R11 設計：streaming × quant-GEMM 閘門（T-C，僅設計，不改程式碼）

日期：2026-12-05。依據：`h3_dit.c` 現行 gate（本轮 diff 後位於
2284–2292；audit 時位於 2095–2103）+ R4 IQ1_S port spec + R5b/R5c GGUF
engine 證據。授權基線：本檔僅描述機制（mechanism），tela 同名機制
（Sfumato source-available）屬 clean-room 參考，未複製任何 tela 程式碼。

## 1. 現行 gate 語意

```c
dit->native_int8       = !dit->ssd_streaming && getenv("H3_NATIVE_INT8");
dit->int8_mlp          = !dit->ssd_streaming && ... fused_mlp && Metal4 ...;
dit->int8_qkv          = !dit->ssd_streaming && ...;
dit->int8_attention_out= !dit->ssd_streaming && ...;
```

即：`--ssd-streaming` 一律退回「BF16 slot + 通用 kernel」路徑，四個
INT8/convrot 快速路徑全關。原因不是正確性衝突，而是三個實作耦合：

| # | 耦合 | 位置 | 為何與串流相衝 |
|---|---|---|---|
| G1 | quantize-at-load：`quantize_block_mlp`/`load_native_int8` 在載入時對 `dit->blocks[]` 就地量化、產出常駐 scale/bias 緩衝 | `h3_dit.c` 800–870、load_core | slot 的 weight tensor 每 block 替換；block 常駐假設寫死在 quant 載入器 |
| G2 | fused-MPSGraph 綁定快取：convrot-INT8 fused MLP/QKV 在 graph capture 時把 weight MTLBuffer 指標烘進 graph（row-map binding cache） | `h3_metal.m` fused 路徑 | slot buffer 位址逐 block 輪換 → 綁定失效或指到已釋放 buffer |
| G3 | scale/bias 與 weight 同生命週期假設（per-block 常駐，無 per-slot scale 欄位） | `h3_dit_block` 結構 | 4-slot 環需每 slot 自帶 scales；目前只有 resident block 有 |

## 2. 兩條可行「准入」架構

### 方案 A：block-granular dequant-to-staging（保守、低风险）

IQ1_S / convrot-INT8 GGUF 權重經 SSD 串流 → **host 端逐 block 反量化成
BF16 staging**（repo 已有 `scripts/iq1s_cpu_ref.c` 純 C 反量化 +
`load_native_int8_pair` 的 convrot 逆向旋轉可反向复用）→ 上傳到 ring slot
的既有 BF16 buffer → 執行與現行串流路徑**完全相同**的 BF16 kernel。

- 改動面：僅 loader（GGUF tensor → host staging → upload）+ gate 不動。
  streaming/forward 零改動 → 數值路徑 = 現行已驗證串流路徑。
- 成本：每 block host dequant CPU（IQ1_S ~10MB → BF16 ~40MB 輸出，
  M 系列估 <1s/block，與 SSD read 並行於 prefetch ring depth-2，可掩蔽）；
  GPU 端帶寬不變（仍 BF16），記憶體收益 = 不再常駐 BF16 全量。
- 適用：safetensors 引擎（現行 `--ssd-streaming`）加 GGUF 輸入格式。

### 方案 B：fused GEMM directly on streamed INT8（激進、高收益）

IQ1_S/convrot INT8 原樣進 GPU slot，直接跑 INT8 kernel。關鍵發現：
**R5c GGUF engine（`h3_gguf_metal.m`）已是 per-GEMM-call 模式**——每次
呼叫帶 weight buffer 引數，不在 capture 時烘 weight 指標。因此 G2 耦合
只存在於 safetensors fused-MLP 路徑，GGUF engine 天然相容串流。

- GGUF engine 側：加 4-slot weight 環 + lease（本轮 T-B 同款機制）即可
  把 IQ1_S 权重串流化；無需拆 gate（它沒有這些 gate）。
- safetensors fused 側：需把 convrot graph binding 改 per-call 或每 block
  重 capture（capture 成本 ~ms 級，需實測），加 per-slot scale buffer。
  建議延後，先由 GGUF engine 吃掉這個收益。

## 3. 建議的最小第一步（下一輪 R11b）

1. **GGUF engine × T-B ring**：在 `h3_dit_gguf.c` 載入路徑套本轮已落地
   的 depth-2 slot/lease 機制，跑 640×352×17 steps=1 smoke，對拍
   R5c 已驗收 golden（同 GGUF、全常駐）逐 tap 最大絕對差。
2. Gate 保留原樣（不拆任何一行）；方案 A 僅在「需要 safetensors 引擎吃
   GGUF」时才啟動。
3. 度量：峰值 RSS/GPU-alloc（`/usr/bin/time -l` + Governor 全域取樣）、
   SSD read GB/step（IQ1_S ≈ 1.5GB/step vs BF16 2.9GB/step，
   與 low_memory_tiers_20261205.md 8GB tier 預算表對表）。

## 4. 數值契約

- 方案 A 落地後：串流 BF16 路徑逐位與現行 golden kernel 相同（dequant
  輸出喂給同一 kernel），IQ1_S 本身的量化誤差屬「新引擎+新量化儲存」
  契約（roadmap §引擎取換），不得宣稱與 BF16 golden 逐位相同。
- 方案 B：INT8 kernel 現行已用於 resident 路徑，語意不變；串流只換
  weight 供給來源。

## 5. 風險清單

- slot buffer 與 Metal command queue 的生命週期：lease 必須等 GPU drain
  （本轮 T-B 已以 GPU-drain-gated release 解決 host 端）。
- MPSGraph capture 成本若 >10ms/block，方案 B 的 safetensors 分支永久
  放棄，改推 GGUF engine（記錄此決策點）。
- Governor：IQ1_S 串流 peak 估算仍按 heavy_wired_gate 申報，不得繞閘。
