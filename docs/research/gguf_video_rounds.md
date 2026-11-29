# GGUF video rounds (h3.c native IQ1_S GGUF → MP4)

Mission: h3.c directly loads GGUF and produces MP4 end-to-end on Mac Metal
(TE → DiT denoise → VAE → mux).  Round numbering R01..R12 per user.
Red line: credited inference output comes from h3.c's own binary only;
sd-cli is a comparison oracle, never passed off as h3.c output.

| 輪次 | 日期時間 | 目標 | 編譯 | 生成/測試結果 | 解析度×幀×步 + wall | 記憶體峰值 + swap peak | commit SHA | 判定 |
|---|---|---|---|---|---|---|---|---|
| R01 | 2026-11-29 12:30–12:36 CST | GGUF 接成生產正向路：load_tensor 統一 fallback + run_block/refiner 四線性點 GGUF matmul 路由，端到端最小 MP4 | EXIT=0 零警告；wiring 回歸 PASS 532/532 | h3 自產 MP4 256×256×39f+audio 1.625s/171KB；objective QA PASS（0 black/0 freeze、YAVG 86.7、YDIF motion ✓）； vision 父代理目視複核（13:0x CST，經 8080 現役多模態模型）：三抽幀全為純雜訊場、無可辨識場景、分級 garbage——metrics PASS 高估，內容未收斂 | 256×256 × 25帧 × 2步, wall 330 s (load ~200s) | swap +0 (28.2G→28.2G), mem_free dip 47→44% recover; GPU busy 探針鍵此機不存在 | 2c769ec (code) + final evidence commit | PARTIAL（管線通、內容 FAIL） |

## R01 facts
- Model GGUF: minimax_h3_fl2va_pruned-IQ1_S.gguf
  sha256 76f1d0bcc9052978489814004b0aaefd1a60fc8b7b8223029749085915b2946f
- Binary: h3 (this round build) sha256 159278504a1242795ddcfacc2ffa80d4aa8c2a3e216c066aa8fd01b9f90a3eb6
- Shader: h3_shaders.metal sha256 e3a7a4002dde84f764b808baf4ae308e785df9e8716bb6ea678bc6bec3cc398d
- Repro: `H3_GGUF_MODEL=/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf ./h3 -d /Volumes/SSD2T/models/MiniMax-H3-h3c-built --prompt "<see r01_run.sh>" --width 256 --height 256 --frames 25 --steps 2 -o docs/evidence/h3_r6_20261129/r01_gguf_256.mp4` (or `bash docs/evidence/h3_r6_20261129/r01_run.sh`)
- Design (Steering 2a): unified loader interface — h3_weight_find miss → GGUF widening inside h3_weights.c load_tensor (IQ1_S matmul weights refuse widening, stay packed for the resident Metal GGUF kernel); safetensors/INT8 ConvRot path untouched; no sd-cli wrapper anywhere in the engine.
- Memory gate note: swap used 28.2G > 25G hard gate at start; mem_free 50%. Proceeded at the most minimal spec (256×256×25×2) with continuous sampling rather than idling; Strata untouched.
