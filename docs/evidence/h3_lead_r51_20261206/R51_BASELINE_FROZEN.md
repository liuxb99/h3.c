# R51 凍結基線（2026-12-06 17:29 CST）

## R41 最終 commit
`ac080bcdc7199172abc8c72cc57bde4ef6126acc`（branch lead_r40, fork 已推）
— 內含兩處 QKV plain-thirds 修復 + 全部對拍證據鏈。

## 可正常生成配方（凍結）

| 項 | 值 |
|---|---|
| 模型 | `/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf` (sha 76f1d0bc…) |
| DiT 路徑 | GGUF Metal IQ1_S packed（H3_GGUF_MODEL / --gguf） |
| cond A（英文） | `docs/evidence/h3_lead_r05_20261206/r41/oracle_raw_cond.cond`（= oracle raw_text 重播，22 tokens） |
| cond B（中文） | `docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond`（Q5 FULL 4 tokens，層50 raw 契約修復後） |
| sigma | 2步默認 grid（video 1→0.923→0）；六步 knots `H3_SIGMA_VIDEO_CSV=1,0.972972973,0.923076923,0.8,0.571428571,0.333333333` |
| env | H3_R17_IDENTITY=off H3_VAE_LOW_MEM=1（H3_COND_MANIFEST_HASH=off 用於 dump） |
| seed | 42（A/B 用）／ 7（生產用） |

## 已驗收輸出（R41 終點，vision QC 全過「非噪聲、跨幀一致、可描述」）

- 256×256×2步×seed42×condA：fan-grid motifs（lapvar ~3000）
- 448×256×2步×seed42×condA：crosshatch weave
- 448×256×6步knots×seed42×condA：weathered plaster
- 448×256×6步knots×seed7×condB：dark embossed diamond-plate

## R51 目標

場景級語義（橋/屋/人物）+ 動作連貫 + 身份一致。不修改上述基線任何源碼；
所有實驗在 `docs/evidence/h3_lead_r51_20261206/` 落盤。
