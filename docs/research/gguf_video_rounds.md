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

## Rounds R02–R07 (evidence index; details in cited evidence dirs)
- R02 AC full-dump harness + algn_full_AC_cpu 28G dump → docs/evidence/h3_r02_20261129/
- R04–R05 Metal IQ1_S wiring/gate + oracle reference → docs/evidence/r4_metal_iq1s_20261128/, docs/evidence/h3_r10_ac_rerun_20261201/ (oracle artifacts)
- R06 QKV row-map semantics → docs/evidence/h3_r06_qkv_rowmap_20261130/
- R07 2×2 AC/AD arms → docs/evidence/h3_r07_2x2_20261130/

## Round R08 — NumPy ladder vs AC dump (2026-12-01)
Block-0 identification: engine applies 0.5×-scaled RoPE (0.5×cos+0.5×sin half-angle oracle = engine full-angle, cos 0.999266);
all other stages pure bf16 rounding; mod rows txt=1/aud=2/vid=0; model_raw divergence cos=−0.842 root-caused to RoPE application.
Evidence: docs/evidence/h3_r08_emu_block0_20261201/FINDINGS.md (UNKNOWN-1 later RESOLVED as 4-slab dump layout, see R09).

## Round R08b — engine --use-reference-rope arm (in flight)
Single-variable arm: identical AC params + --use-reference-rope; C1–C5 acceptance. Status: QUEUE at memory gate
(swap 13.7G saturated, Strata service protected); dispatcher scratch/sol/gate_dispatch_r08b.sh retrying; harness r08b_refrope.sh ready.

## Round R09 — ladder extended to all 50 blocks (2026-12-02, CPU-only)
- b0 self-check (chained): 13/13 OK → docs/evidence/h3_r09_ladder_selfcheck_b0_20261202.md
- per-stage re-anchor (R08 semantics) + --no-reanchor drift mode; anchored b0 cos=1.0 on 5 stages
- AC full-chain anchored sweep: **50/50 blocks × 13 stages = 650/650 OK, 0 diverge** —
  IQ1_S GGUF folding verified for all blocks; residual micro-diffs: adaln 0.87%, rope tail 0.61%, softmax tail 0.13%
- Evidence: docs/evidence/h3_r09_ac_fullchain_20261202.md (+stats CSV); commits 5be94e1..9acc921 pushed
- Verdict: PASS (engine-table mode). Does not substitute cross-engine R08b acceptance (still gated).

## Next (depends on R08b GO)
R09-refrope ladder vs refrope engine dump → R10 model_raw/x0/Euler two-step drift。
Chained (no re-anchor) full-50 done 2026-12-02: 47/650 mild DIVERGE (swiglu 20 / fc2 15 / attn 12,
first b3; min cos 0.999918, max rel 1.4%) — rounding-tail accumulation only, not structural.
→ R11 same-seed video vs oracle → R12 Metal/GGUF perf with permanent reference path.

## Update 2026-12-02 (pm) — single-variable candidate found: spatial_rope_scale
- Source: --use-reference-rope = spatial_rope_scale 0.5→1.0 (h3.h:95, h3_cli.c; AC runs used default 0.5;
  test_h3.c asserts default 0). Engine table = [row][axis*16+f], axes (t, h*scale, w*scale)×inv[f].
- Measured: emutables(ref-trig) smoke b0 → q_post_rope cos 0.792 (rel 0.64); engine-table anchored chain
  same tap = 0.999992. Scale difference is energy-level, not ulp → propagates through 50 blocks.
- s0_model_raw = video_velocity pre-pred-conversion (h3_dit.c:4297–4312); oracle step1_denoised_scaled
  vs engine model_raw/pred: all slice candidates cos≈0 (measured) — consistent with scale-0.5 upstream.
- Reprioritized: R08b run is critical path (dispatcher pid 43015, QUEUE at gate swap 13.4/14GB,
  wired 48% — Strata protected). R10 final-head dump demoted to secondary diagnostic post-R08b.
- Evidence: docs/evidence/h3_r10_finalhead_20261202.md (pm addendum). Commit 94b8954 pushed.

## R08b 前置審計（2026-12-02 晚，純 CPU）
- FACT: AC 臂輸入 bit 級對齊定案（engine==inject==oracle step1_noised 前綴）；CPU 路徑全部 tap 同佈局 unpatched c_t_h_w（meta.txt）。
- FACT: velocity 同佈局直比 pred vs oracle v1 cos +0.8418，無符號翻轉；逐通道 0.657–0.970 全 <0.999、norm ratio 1.11–1.53 全通道過放大；正交殘差幅=|cond_inj|。
- FACT: oracle cond_input ≡ velocity 輸出（cos 1.0000）——(b) cond 傳遞無獨立分歧面；R09 階梯全 50 塊 cos≥0.9999 排除線性/norm/MLP。
- 收斂: 缺口只剩 (a) RoPE spatial scale 與 (c) final head。R08b 真機單變因 run 在閘門排隊（admit#236）；CPU-emu ref-table 全鏈 forward 預測已派發；postwatch 閉環（verdict+velocity 譜+自動 commit/push）已上線 pid 41526。
- 證據: docs/evidence/h3_r08b_preaudit_20261202.md；commit b3dd67d 已推 fork。
