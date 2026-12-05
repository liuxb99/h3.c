# R18 驗收員 → MI 迭代子代理：需源碼裁決的瓶頸（本輪未改 .c/.h）

1. **最短幀閘與任務單規格衝突** — `h3.c:1055-1057`（`h3_video_generate()` 入口）：`h3_align_frame_count(params->frames) < 22` 即回錯誤「generation requires at least one trained 22-frame decoder chunk」。用戶任務單第一支影片為 `640×352×4f`；現行引擎 4f 非法（對齊後 <22 直接拒跑）。驗收方已改以 22f 為時間維下限跑階梯。MI 裁決選項：(a) 維持 22f 合法下限並更新任務單規格；(b) 於 DiT/VAE 支持 sub-chunk 生成路徑（需驗證 latent/時間維合法性和解碼器權重支援）。現象證據：`queue.log` 首輪 `--frames 4` 預檢即拒（見 waiter_stdout.log 00:5x 段）。

2. **TE GGUF loader 整合缺口（沿 R06 BLOCKED_INTEGRATION，非本輪新現）** — 引擎 TE 端只讀 HF safetensors（`h3_text_encoder.c`/`h3_safetensors.c`），`h3_gguf.c`/Metal dispatcher 只覆蓋 DiT ladder；TE-GGUF conditioning 端到端 A/B 需 (a) 名字映射層 (b) Q4_K/Q5_K/Q6_K dequant dispatcher (c) GGUF 反序 shape 慣例，三件未現。詳見 `wt-h3c-tegg docs/design/r06_te_gguf_engine_integration.md`。R18 繞道方案已就緒：cond-file 離線合成（`docs/evidence/h3_r18_first_mp4_20261206/r18_cond24_seed7.cond`），不阻塞 MP4。

3. **（觀測，非源碼）Governor 飽和與 stale-swap credit 條件** — swap_used 18.7–19.3GB 全程 > warn 10GB，`predicted swap` 理由與宣告規格無關地恒發；credit 之「free 足以容納任務」在本機 free 0.27–2.4GB 下永不通。若 MI 要降 first-MP4 資源需求（例如 per-block admit/流式 dequant 常駐峰值），瓶頸清單見 README。
