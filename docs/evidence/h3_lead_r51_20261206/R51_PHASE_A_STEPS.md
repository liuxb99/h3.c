# R51 Phase A — 步數階梯（閉案）

凍結基線（R41 @ ac080bc）之上，448×256×22f、seed 42、condA（oracle raw_text 重播）、
默認 sigma grid、IQ1_S GGUF Metal：

| steps | lapvar (首/中/末) | luma | 視覺判定（Strata vision） | wall |
|---|---|---|---|---|
| 2 (R41) | ~90–250 | ~100 | crosshatch weave 宏紋理 | ~250s |
| 6 knots (R41) | 137–150 | ~94 | weathered plaster 宏紋理 | ~240s |
| 8 | 212–229 | ~95 | woven fabric / corrugated 宏紋理 | ~310s |
| 12 | 335–347 | ~98 | ribbed fabric 宏紋理 | ~370s |
| 16 | 325–359 | ~99 | corrugated 宏紋理 | ~420s |
| 20 | 348–391 | ~99 | rippled ridges 宏紋理 | 477s |

**結論**：步數提升只細化紋理（lapvar 229→391），**全部步數皆無橋/水/屋場景語義** —
vision 一律回報 "no bridge, water, or houses"。此 pruned 基座的 T2V 在該 conditioning 下
就是宏紋理渲染器（oracle 同契約亦然）。

**判定**：Phase A 否決「步數可達場景級」假設。**Pika H3 Flex LoRA 折疊升為 R51 主線**
（Phase C/D：官方工作流 = 基座 + flex LoRA strength 1.0 + SelfLift 漸進解析度 → 1344×768）。
折疊工具 `build_flex_gguf.py`：208 目標張量以位元級金標 C 反量化 → LoRA delta (B@A) 疊加
→ F16 寫入新混合型 GGUF（其餘 324 張量原樣 IQ1_S/BF16/F16/F32 位元組級複製）。
