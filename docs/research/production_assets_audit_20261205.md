# Production Assets Audit — h3-unified R01（2026-12-05）

> 交付目的：為 h3-unified（roadmap：`docs/research/h3_unified_roadmap_20261205.md`）固化 **ODA 驗證過的 Pika H3 Flex 6-step 生產配方**與**全部資產的逐檔 SHA256 實測清單**，並列出 R06 統一模型層前的缺口。本文件所有參數皆附實證（file:line 或 workflow JSON 欄位），無一項憑記憶。除本文件外未改動任何資產（唯讀稽核）。

## 0. 方法與上游來源

- 本機哈希：`shasum -a 256` 於 2026-12-05 逐檔實測（SSD2T 本地讀取，無網路依賴），清單見附錄 A/B。
- 上游基準（当日即時抓取，存 `/Users/cyliu99/.hermes/cache/scratch/r01assets/`）：
  - `Pika-Labs/Pika-H3-Flex`：`comfy/SHA256SUMS` + recursive tree（LFS oid）+ `ref2va/manifest.json`
  - `Comfy-Org/MiniMax-H3`：recursive tree（LFS oid）
  - `MiniMaxAI/MiniMax-H3`：recursive tree（LFS oid）+ `?blobs=true`（tokenizer 為一般檔，無 LFS oid）
- 「對撞」判定＝本機 sha 與上游 LFS oid 逐字相等；大小相符但 sha 異者標 ❌ 並記血統。

## 1. 生產配方真值表（Pika H3 Flex 6-step，Mac/Comfy Desktop 實戰版）

生產 workflow：`/Volumes/SSD2T/models/Pika h3 flex加速模型/models/mac工作流/参考生视频加速_Mac_MPS兼容版.json`（ComfyUI lite-graph；節點欄位直接讀自 JSON）。原生等價實作：`h3.c` repo `h3_host.c/h3_host.h/h3_dit.c`。

| # | 參數 | 配方值 | 實證 | 判定 |
|---|---|---|---|---|
| 1 | 基底 DiT | `minimax_h3_ref2va_int8_convrot.safetensors`（未剪枝 34,038,894,550 B） | workflow 節點 159 `UNETLoader`；檔 sha `9eef9340…`＝Comfy-Org 官方 oid（見 §2、資產溯源文件:39-42 早已對撞 PASS） | ✅ 生產走未剪枝 convrot，非 pruned |
| 2 | LoRA | `pika_h3_flex_ref2va_comfy_bf16.safetensors` strength=1.0 | 節點 160 `LoraLoaderModelOnly`；檔 sha `e4d058fb…`＝Pika-Labs `comfy/loras` 官方值 | ✅ |
| 2a | LoRA 本檔血统 | base repo `MiniMaxAI/MiniMax-H3` @ revision `42ed227e…`，rank/alpha 128，trunk `transformer_ref`，numerics `fp32_conditioning_v1` | LoRA safetensors 檔內 metadata（`base_revision`、`comfy_kitchen_patch.comfyui-minimax-h3.base_revision`）即時讀取；Pika `ref2va/manifest.json` 同值 | ✅ 與設計文件 §2 相符 |
| 3 | steps=6 | `BasicScheduler ["simple", 6, 1]` | 節點 157；Pika `ref2va/manifest.json` sampling.knots `[1000,750,500,250,100,40,0]`（6 段） | ✅ 雙源一致 |
| 4 | CFG=1.0 | `BasicScheduler` cfg=1＋`ConditioningZeroOut`＋`SelfLiftH3Sampler` cfg 欄=1 | 節點 157/158/156；負提示被 ZeroOut 置零（CFG=1 語意） | ✅ |
| 5 | sigma schedule | 官方：shift video 12.0 / audio 3.0（manifest `video_shift`/`audio_shift`）。原生：`h3_shifted_sigma(index,steps,shift)=shift·base/(1+(shift−1)·base)`，`H3_VIDEO_SIGMA_SHIFT 12.0`、`H3_AUDIO_SIGMA_SHIFT 3.0`，末端 sigma=0；R02 覆寫旋钮 `H3_SIGMA_VIDEO_CSV` | workflow 內**無** ModelSampling/SigmaShift 節點（shift 為 comfy-minimax-h3 節點套件內建，App 內建 Python 未能於本机取源碼佐證→此環節標 **半實證**）；原生 `h3_host.h:12-13`、`h3_host.c:129-146`（shifted-sigma+schedule build）、`h3_host.c:150-154`（CSV knob） | ✅ 數值雙源；Comfy 內建 shift 之程式源 **UNKNOWN（未取到節點套件源碼）** |
| 6 | sol_attn τ=1.3 | `BlockSparseAttention ["sol-attn", 1.3, γ0.2, top_p 1, window 12288, block 256, "exact_kv_and_rows", false]` | 節點 155；原生 `h3_dit.c:2144-2146` `H3_SOL_ATTN` 預設 `1.3f`；A/B 實測記錄 `docs/evidence/2026-11-25_資產溯源與折疊事故.md:23-27`（語義接通、v1 慢 3.4×） | ✅ 接線實證；效能註記：原生 v1 路徑速度 FAIL，生產化前需過速度關卡 |
| 7 | SelfLift 0.4→upscale | `SelfLiftH3Sampler` cfg=1, transition_step=3, **lowres_scale=0.4**, **rho=0.0**, w_min=0.5, w_max=1.0, upscaler=`minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`, tiling=false, unload=true | 節點 156 欄位順序以官方節點定義 `docs/upstream_refs/selflift/nodes.py:230`（函數簽名欄序 transition_step→lowres_scale→rho→w_min→w_max；`:235` 限定 lowres_scale∈[0.25,1]）為準 | ✅ **勘誤**：設計文件 §4（`2026-11-25_h3c_Pika_Flex_移植設計.md`:82）寫「rho 0.4」為誤；0.4 是 lowres_scale，rho=0 |
| 8 | sol_vae | 生產**未使用**；vae 走 `minimax_h3_video_vae_int8_convrot`（節點 119）＋audio `fp32`（120）。solvae 僅存在於上游 Comfy-Org（`vae/minimax_h3_sol_vae_fp16/int8_convrot`），本機無檔 | 節點 119/120；上游 tree 有 solvae 兩檔；本機全盘搜尋無 solvae 檔 | ⚠️ 配方真值＝int8-convrot VAE；solvae 屬未採用選項＋資產缺口（§3 G-4） |
| 9 | 參考圖條件 | `MiniMaxH3ReferenceToVideo ["",1344,768,124,"match"]`＋`LoadImage`（picture-1）＋`subject_definitions` 多行提示（節點 138，「<Subject 1> exclusive defined by <Picture 1>」） | 節點 136/149/138；原生 CLI `!ref-image`：`h3_cli.c:168`（命令說明；`:317` 明示需 Ref2VA checkpoint） | ✅ Comfy＋原生雙路 |
| 10 | 解析度/幀數公式 | 參考圖讀入→768 邊 resize（節點 800x536 hint）→輸出 1344×768；幀數 `max(5,round(sec·24)) + (5 − mod(…,17)) % 17`（=5+17n） | 節點 131 `ComfyMathExpression`；golden 實測 39=17*2+5 並註明「%17==5 官方節點契約」（`golden_comfy_official/NOTE.md:3,6`） | ✅ |
| 11 | 音訊 | 音訊支鏈存在（audio VAE fp32→`VAEDecodeAudio` 節點 120/121）但**生產 workflow 未接輸入音訊**；原生 reference-audio 通道 `h3_host.h:32-33,45`（`H3_SEG_REF_AUDIO`/`H3_LAYOUT_REF_AUDIO`）、`h3_host.c:405`（reference `audio_t` grid 編排） | 上列 JSON 節點與程式行 | ✅ 雙引擎通道在；工作流端僅輸出端接音訊解碼 |
| 12 | 動作/主體條件 | 純 prompt 結構（subject_definitions＋detailed_description 含動作語）；**無** controlnet 節點 | 節點 138 文字內容 | ⚠️ 配方不含 Fun-ControlNet（上游有 pruned int8 4.53G 檔，本機無＝缺口 §3 G-5） |
| 13 | 取樣器 | `KSamplerSelect euler`（節點 123）；官方 manifest 另宣 `method:"renoise"`（dpmpp_2m_sde 系）為 LoRA 出廠建議 | 節點 123 vs Pika manifest sampling.method | ⚠️ 生產實跑 euler；renoise 變體僅為上游建議（設計文件 §7 已註 M1 待 A/B） |
| 14 | 封裝 | 24 fps、H.264 `yuv420p`、CRF 19、faststart | 節點 VHS_VideoCombine widgets `[24,"auto","mp4/h264-crf-19",true,"yuv420p",…]` | ✅ |
| 15 | golden 對照 | `golden_comfy_official/workflow_flat.json` 是 **piH3 lane（FL2VA+pi_h3_4step、4 步、MiniMaxH3SigmaShift 12/3 顯式節點）**，非 Pika-6step 片 | 該檔全節點＋`NOTE.md:2-3` | ⚠️ 證據缺口：Pika-6step 無獨立 golden 封存件（僅有本配方＋歷史 A/B 記錄） |

**原生引擎對應要點**（供 h3-unified 直接沿用）：schedule build `h3_host.c:135-146`；CSV 覆寫 `:150-154`；reference 型別 `:242-243`；sol-attn env `h3_dit.c:2144`。Comfy 特有依賴（SelfLift 兩段＋外置 latent upscaler）於原生等價設計見設計文件 §4 末段（rho=0＝外部 upscaler 語意）。

## 2. 資產盤點（SHA256 逐檔實測）

| 類別 | 路徑 | 大小 (B) | SHA256（本機實測） | 上游對撞 | |
|---|---|---:|---|---|---|
| DiT GGUF Q4_K | `/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-Q4_K.gguf` | 11,420,663,904 | `dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10` | 本地旁註 Q4_K_sha256.txt dd948e08… 相符；上游無 GGUF（自行轉換產物） |
| DiT GGUF IQ1_S | `/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf` | 4,062,866,976 | `76f1d0bcc9052978489814004b0aaefd1a60fc8b7b8223029749085915b2946f` | 無上游 GGUF 可比（自行轉換產物；roadmap 已錄 sha） |
| DiT 未剪枝 int8-convrot（生產 UNET） | `/Volumes/SSD2T/models/MiniMax-H3-comfy-int8/minimax_h3_ref2va_int8_convrot.safetensors` | 34,038,894,550 | `9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9` | ✅ 對撞官方 oid |
| TE NVFP4-AWQ | `/Volumes/SSD2T/models/MiniMax-H3-comfy-int8/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` | ✅ 對撞官方 oid |
| DiT 剪枝 int8-convrot（ pristine ） | `/Users/cyliu99/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20,970,379,616 | `9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779` | ✅ 對撞官方 oid |
| DiT FL2VA 剪枝 int8-convrot | `/Users/cyliu99/ComfyUI-Shared/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 | `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a` | ✅ 對撞官方 oid |
| TE int8-convrot | `/Users/cyliu99/ComfyUI-Shared/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` | ✅ 對撞官方 oid |
| TE NVFP4-AWQ（Comfy 執行份） | `/Users/cyliu99/ComfyUI-Shared/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` | ✅ 對撞官方 oid |
| Video VAE int8-convrot | `/Users/cyliu99/ComfyUI-Shared/models/vae/minimax_h3_video_vae_int8_convrot.safetensors` | 2,811,065,184 | `52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e` | ✅ 對撞官方 oid |
| Video VAE fp16 | `/Users/cyliu99/ComfyUI-Shared/models/vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` | ✅ 對撞官方 oid |
| Audio VAE fp32 | `/Users/cyliu99/ComfyUI-Shared/models/vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` | ✅ 對撞官方 oid |
| minimax_h3_ref2va_pruned_int8_convrot_fused_flex_lora_v1.safetensors | `/Users/cyliu99/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot_fused_flex_lora_v1.safetensors` | 20,970,379,720 | `717b6a29358c7c53549333acd66dff787c662c672b459c10c4ce819df6ec26cf` | 本地折疊產物（merge-then-quantize 先例，metadata 為證；旁註 sha 相符） |
| minimax_h3_ref2va_pruned_int8_convrot_requant_roundtrip.safetensors | `/Users/cyliu99/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot_requant_roundtrip.safetensors` | 20,970,379,720 | `ff55709f5349987f9bb4d3012ba49b0baffa17b9043a74e5e189d73448214306` | 本地 requant 往返產物（旁註 sha 相符） |
| O87 份 pruned convrot | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` | 20,970,379,616 | `37e77dece967ebd140b6080f4e0104f9f0e9a2aebb97b0b7e270fd944b2b6942` | ❌ 異於官方 (9255f52b6677…) |
| 社群 pruned int8 | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/diffusion_models/Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors` | 20,967,647,456 | `77784a4b43035e6df7b2c992323f91a32cabb3eb353a112c903925b160826691` | 社群 SULPHUR AI 版，上游兩 repo 無此檔（LOCAL-ONLY） |
| Pika Flex comfy 版 LoRA（生產掛載） | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors` | 1,956,172,176 | `e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1` | ✅ 對撞官方 oid |
| Flex FL2VA v1 | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors` | 1,956,172,304 | `cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7` | ✅ 對撞官方 oid |
| Flex Ref2VA v1（折疊輸入） | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_v1_bf16.safetensors` | 1,956,172,304 | `de3745ceb7d8d5c20898dd8fa3a05f1c0b00089ccd55297b2a8bab95c766b0e0` | ✅ 對撞官方 oid |
| 社群 turbo 8step | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_turbo_8step_hd_ref2va.safetensors` | 3,912,311,400 | `dfe46d972408d1094053ff1f30c720bf16176ec334962009767ab0fff29e6de2` | 上游兩 repo 皆無 turbo 檔名 → LOCAL-ONLY（出處未對撞） |
| pi_h3_2step_dwd_adapter_int8_convrot.safetensors | `/Users/cyliu99/ComfyUI-Shared/models/loras/pi-H3/pi_h3_2step_dwd_adapter_int8_convrot.safetensors` | 2,192,176,240 | `ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739` | piH3 golden lane  adapter（LakonLab 上游未對撞） |
| pi_h3_4step_dwd_adapter_int8_convrot.safetensors | `/Users/cyliu99/ComfyUI-Shared/models/loras/pi-H3/pi_h3_4step_dwd_adapter_int8_convrot.safetensors` | 2,192,176,240 | `a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d` | piH3 golden lane  adapter（LakonLab 上游未對撞） |
| Latent upscaler fp16（生產） | `/Users/cyliu99/ComfyUI-Shared/models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` | 690,592,672 | `043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2` | Comfy-Org tree 無 upscaler（源出 LBH-123-AI repo，現 404，sha 未對撞） |
| Latent upscaler fp16 | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/latent_upscaler/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` | 690,592,672 | `043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2` | 同上（O87 份） |
| Latent upscaler bf16（O87 份） | `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/latent_upscaler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors` | 690,592,992 | `4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6` | 同上（O87 份；目錄實為 fp16+bf16+config，int8 版不存在） |
| 引擎 TE NVFP4 份（symlink→comfy-int8 正體） | `/Volumes/SSD2T/models/MiniMax-H3-h3c-built/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` | ✅ 對撞官方 oid |
| h3c 引擎專用 convrot | `/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors` | 34,038,912,128 | `0a52549c0893f6c90c892bf6e806fcd96dc16e7411ea62c1c807b39d43d95653` | build_manifest 宣告 sha 0a52549c… 比對 |
| 引擎 patched convrot | `/Volumes/SSD2T/models/MiniMax-H3-h3c-engine/convrot_engine_patched.safetensors` | 34,038,894,550 | `aa0af27c33ee42ff48e50ba70ce03eefed72b4166e755df3fa63687892b28994` | 自建引擎份（convrot_audit 250/250 名對名稽核在案） |
| base DiT FL2VA bf16 shards | `/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/` | 13 檔 66,280,485,936 | shard1 `0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a` (size 5,227,812,968 B) | ✅ 13/13 對撞 MiniMaxAI 官方 oid | 全單見附錄 |
| TE bf16 shards（62G 原件） | `/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/` | 14 檔 66,714,912,872 | shard1 `6b9dfbc930e505402ae9d7e5091a9d7d656cda5f34614f01cfe70bfb0cca27cb` (size 4,932,328,944 B) | ✅ 14/14 對撞 MiniMaxAI 官方 oid | 全單見附錄 |
| Ref2VA bf16 base shards（折疊 base） | `/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/` | 13 檔 66,280,485,936 | shard1 `902d6ae787f6d394d0104c1ef3ce19528209715fd5b0292f09d4ef7ca19c8504` (size 5,227,812,968 B) | ✅ 13/13 對撞 MiniMaxAI 官方 oid | 全單見附錄 |
| FL2VA_R01 evidence shard set | `/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/` | 13 檔 1,209 | shard1 `0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a` (size 93 B) | ✅ 13/13 對撞 MiniMaxAI 官方 oid | 全單見附錄 |
| Audio VAE 原件 | `/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/audio_vae/model.safetensors` | 605,429,308 | `37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2` | ✅ 對撞官方 oid |
| Video VAE 原件 | `MiniMaxAI/MiniMax-H3/FL2VA/video_vae/` | — | — | 不存在：目錄僅 VAE 程式碼＋config.json，無 model.safetensors（video VAE 權重僅 Comfy-Org 兩份，見上） | — |
| tokenizer | `MiniMaxAI/MiniMax-H3/FL2VA/tokenizer/` | 4 檔（HF 無 LFS oid 可比，大小相符） | merges.txt `5648835c4128cb6e…`; tokenizer.json `a5d85b6dcc535e6b…`; tokenizer_config.json `a07e942ac874baa1…`; vocab.json `ca10d7e9fb3ed185…` | 大小相符、sha 僅本機記錄 | — |

### 2.1 完整性結論（FACT）

- 官方原件全數對撞 PASS：FL2VA transformer **13/13**、TE **14/14**、Ref2VA base **13/13**（皆逐 shard 對撞 MiniMaxAI 官方 oid）、audio VAE、NVFP4 TE `35a88d51…`、未剪枝 convrot `9eef9340…`、三 LoRA（v1×2、comfy 版）對撞 Comfy-Org/Pika-Labs。`assets_trace` 文件:14 擔心的「雙重折疊污染 base」由本次 13/13 全對撞**排除**。
- GGUF：Q4_K 重算 `dd948e08…` 與旁註 `MiniMax-H3-gguf/Q4_K_sha256.txt` 逐字相符；IQ1_S sha 首次入檔（`76f1d0bc…`，4,062,866,976 B）。上游無 GGUF 鏡像，兩者為自行轉換產物。
- 血統註記（FACT）：TE NVFP4 實測 **15,687,142,551 B（15.7 GB 十進位＝14.6 GiB）**，三處（comfy-int8 正體／ComfyUI-Shared 執行份／h3c-built symlink）同 sha `35a88d51…` 對撞 Comfy-Org PASS；上游任務描述「24.3 GB」與實測不符，以實測為準。O87 夾層 `Pika h3 flex加速模型/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors` sha=`37e77dec…` ≠ Comfy-Org 官方 `9255f52b…`，且與本機旁註「requant_roundtrip」同值 → 該份為**本地 requant 往返產物**；pristine pruned 存於 `ComfyUI-Shared`（對撞官方 PASS）。生產 workflow 吃的是**未剪枝 pristine**（§1#1），不受影響，但任何引用該 O87 pruned 檔的實驗應改指 pristine。
- 旁註檔（`SHA256SUMS_comfy`、兩 `.safetensors.sha256`、`Q4_K_sha256.txt`）全部與重算值一致。

## 3. R06（統一模型層）缺口清單

| # | 缺口 | 現況證據 | R06 動作 |
|---|---|---|---|
| G-1 | **TE 側 GGUF 全無**（Q4_K_M/Q5_K_M 等不存在，全盘 `*te*.gguf`/`*qwen*gguf*` 搜尋無命中；與 roadmap:30 一致） | 本機 TE 僅 safetensors（NVFP4 15.7G、int8-convrot 27.1G、bf16 51.5G） | 由 NVFP4 或 int8-convrot 轉 GGUF Q4_K_M/Q5_K_M，逐層對拍 dequant 誤差 |
| G-2 | **DiT GGUF tier 薄**：僅 FL2VA-pruned IQ1_S(4.06G)+Q4_K(11.4G)；無 Q5_K_M/Q6_K/Q8_0，無 Ref2VA 側 GGUF（roadmap 宣 Q4/Q5/Q8/IQ1_S/INT8 全層尚未達成） | `MiniMax-H3-gguf/` 全盘列表 | 以 §2 pristine pruned/full convrot 為源補 tier；先 IQ4/Q5 數學驗證再量產 |
| G-3 | **Ref2VA+Flex GGUF 缺失**：生產配方（Ref2VA+Flex LoRA）尚無任何 GGUF 份；現存 GGUF 皆 FL2VA 系 | §2 全表 | LoRA 合併策略見 §3.1，然後 GGUF 化 |
| G-4 | solvae（fp16/int8-convrot）本機無檔（僅上游存在）；生產走 int8-convrot video VAE | §1#8 | 下載對撞或續列選配；不阻斷主線 |
| G-5 | Fun-ControlNet（pruned int8 4.53G）本機無檔 | Comfy-Org tree 有、本地無 | 需要動作控制實驗時再取 |
| G-6 | latent upscaler 上游 sha 無法對撞（LBH-123-AI repo 404，資產溯源:7,11 在案）；本機兩份 sha 僅自行記錄 | §2 表列 | 記錄為本機基準，golden 畫質 A/B 為驗證 |
| G-7 | turbo 8step 社群 LoRA 出處未對撞（Pika/Comfy-Org 兩 repo 無同名檔） | §2 表列 | 標 LOCAL-ONLY，不入生產 |
| G-8 | Pika-6step 無 golden 封存片（golden 僅 piH3-4step lane）；且 Pika 生產 workflow 內 shift 依赖節點套件內建、本机未取源碼 | `golden_comfy_official/` 目錄內容；§1#5 | R06 完工時一併產出 GGUF-Metal golden（同 prompt/seed，含 sigma CSV 鎖定 `H3_SIGMA_VIDEO_CSV`） |
| G-9 | 1344×768×124 全鏈 GGUF-Metal 記憶體峰值未測（roadmap:31） | 無實測檔 | Governor `/admit` 排队測峰（不在本稽核範圍） |

### 3.1 LoRA 合併時序（merge-before vs runtime-adapter）判定

- **先例已在場**：`minimax_h3_ref2va_pruned_int8_convrot_fused_flex_lora_v1.safetensors` 檔內 metadata 明示 `fused_lora: pika_h3_flex_ref2va_v1_bf16`、`fuse_strength: 1.0`（讀自檔頭 JSON）→ 「**先合併、後量化**」路線已有可重現產物＋旁註 sha；折疊腳本 `scripts/fold_flex_lora.py` 在 repo。
- **建議**：生產 GGUF tier 走 merge-then-quantize（對齊 Comfy 語意：comfy 版 LoRA 即為 comfy_kitchen 轉換件）；實驗/除錯保 runtime adapter（v1 bf16 原件仍在，13/13 base 未污染已證，隨時可重折）。防「雙重折疊」鐵規沿用資產溯源:18：out ≠ base，禁止原地覆寫。

## 4.  reproduction 附錄指引

- 哈希原始清單：附錄 A（主集 54 檔 279G）／附錄 B（補集）。
- 重現指令：`shasum -a 256 <path>`；上游 tree 抓取 URL 見 §0。

## 附錄 A — 主哈希清單（shasum -a 256 原始輸出：sha bytes path）

**2026-12-05 主集（54 檔）**
```text
9eef934046a0671bc8a5daf87100705e1478419c574cfde70c50fbe6885f76a9  34038894550  SSD2T/models/MiniMax-H3-comfy-int8/minimax_h3_ref2va_int8_convrot.safetensors
35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6  15687142551  SSD2T/models/MiniMax-H3-comfy-int8/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
76f1d0bcc9052978489814004b0aaefd1a60fc8b7b8223029749085915b2946f  4062866976  SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf
dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10  11420663904  SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-Q4_K.gguf
902d6ae787f6d394d0104c1ef3ce19528209715fd5b0292f09d4ef7ca19c8504  5227812968  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00001-of-00013.safetensors
97b907e4d9b3ba533c820827ab4a03ec0d6be2a5cb8925a7e570de849ea8b183  5164578856  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00002-of-00013.safetensors
fbdf425e351622103419d8f1ddf50f2515917235588849afb365967615141f55  5164578872  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00003-of-00013.safetensors
3831e9ff2640a93e3601d957c81640cc6ba7aa317dc7eae1d6ac3e2428767db3  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00004-of-00013.safetensors
ec7c6bdd26985a7ac6c83a563d5d4ad6fd961c51a2e5eeabeaaa3b45b6053e1a  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00005-of-00013.safetensors
536c4fe01ffdeaca8f28d8df8c53cd7deb62942ec630aa1f058d0423db4438a7  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00006-of-00013.safetensors
c7b80189722b211af43bf04066ea98ef5ca5bc4f1f13d3b06444d4c30aafead7  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00007-of-00013.safetensors
1a7da8bb7477d27cfcc03bd7ff81b3be015411e74006da6e542ce4ce32f7ecb4  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00008-of-00013.safetensors
33f44f03128b6d47e3c17a12d3d6f9c67a06b2facdb18a7f2b2121312ba43909  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00009-of-00013.safetensors
adb8df74dcffebed919e15ca1e99f6a21f738ac3dbcb111f27168d9b1f03a304  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00010-of-00013.safetensors
7175cdde6953c234ba0f518e81628ae4ed97790e1eaadabaf1783bddba030c90  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00011-of-00013.safetensors
1c5c0bf33ab63e018e5923afaa8ce0dbb0feb07dbda1671605b11b99192450b6  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00012-of-00013.safetensors
572e060b9b727bba6ee6c639e988d74978adfbf94f8bac9aa8e7f5bde88c1ec7  4242305176  SSD2T/models/MiniMaxAI/MiniMax-H3-flex-ref2va/Ref2VA/transformer/model-00013-of-00013.safetensors
37dddc2f3e6d5d5139d823d5ea283bbf304dadcb885b1ccda818aa13dade5ea2  605429308  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/audio_vae/model.safetensors
6b9dfbc930e505402ae9d7e5091a9d7d656cda5f34614f01cfe70bfb0cca27cb  4932328944  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00001-of-00014.safetensors
d8bb44b4ff303fe76fe9e894022fb3dc71b15a2e716592790fe0e3c3e60478fa  4875990528  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00002-of-00014.safetensors
54f22e8b3168f8dc962fac0d313607ebf52a12b433d4cf3098a0d82d9f042940  4875990552  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00003-of-00014.safetensors
ad09c74d3c13ee29b5d0d84548fd8a3424a651564eaccd519946c296e59c557f  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00004-of-00014.safetensors
fc993c8a0e2a5b0570f383e1a95dc3a1281d1b224b6f3ee908f4827941e1dfc2  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00005-of-00014.safetensors
82f05620d1f718a90c362b221d6a184ff1a0f53301d706882d3df49695fa1974  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00006-of-00014.safetensors
fb91da8cb01ff4de3eef0eab1c3e769a734b3a1aafc61734068638a0d6c86934  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00007-of-00014.safetensors
431ca56535c8781944ce3801f5eb61c45531e853ecc5846d936ebaf4761b764f  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00008-of-00014.safetensors
3825e3f4302f4d2f7d76aa7430d2ce0864fde6b9e540a5806bf0d8e38e4d9f47  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00009-of-00014.safetensors
aded5a4d1d5e22dbd8b6f79266b6eb88c840411b09527c53917a1419ace22e2f  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00010-of-00014.safetensors
3820ffe8d8d6477f6fe8d614ef3c87abb264ee39accebf43a1507b970d80946f  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00011-of-00014.safetensors
05ad2d08ce71963121c9b03f1d9ec5d7641052f4b23c6c12b80d71065eb8e98e  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00012-of-00014.safetensors
b64f2289871261fdd1abbd3b78bcd66011b341de3dc8eeb2ed1a473ee7c8d95c  4875990584  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00013-of-00014.safetensors
e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b  3270697008  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder/model-00014-of-00014.safetensors
0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a  5227812968  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00001-of-00013.safetensors
9c98fd4579c9bc96d1b1bbf65c1243f9256df60bccd229570cecc61897773003  5164578856  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00002-of-00013.safetensors
fa484c940d4170199fb69f5016739df2daf6ecd1150631b12a297e06e3964730  5164578872  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00003-of-00013.safetensors
4a851df37cce2d14b39cb58df41def7b591b1f11b8520a32b421a5fa3e997c9f  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00004-of-00013.safetensors
3fe6ff94dc9d3107c6776a25277d2b72b5443f88cf0f4ed835fd5b65a94ea5d4  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00005-of-00013.safetensors
79b47e1b9ff03a2c6f06dd15a28972acf32c0867172ee34e5aa6e96b99494127  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00006-of-00013.safetensors
6ac4d6ce639786b722a8dd99843ed56dcab48a0d174a4b0f9b8cdcbe5160fb0f  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00007-of-00013.safetensors
03531812243fb0a333e01efa7e3d39750580bca8cbf2ba0529da419278eab736  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00008-of-00013.safetensors
7e82a80b0d0d267026eb841b81523069cc7b956c1ebd8a18c07e462ffb262487  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00009-of-00013.safetensors
ef0a1f6b65145232543dd2232d58d91a4d31f44b0da5084acf22cea123255481  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00010-of-00013.safetensors
bf885b8f2f078c5499b75fded21094a26bfe0e6e00bee276e499443ecd2f298d  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00011-of-00013.safetensors
dc717572d014ebf8527e35af815d10eb2f5a6bc87253b8a7d2f456965192db69  5164578896  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00012-of-00013.safetensors
8bfd852d5817e9836de1d3ec8dbac1c5446b167568b717371f08282b22291aa2  4242305176  SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/model-00013-of-00013.safetensors
77784a4b43035e6df7b2c992323f91a32cabb3eb353a112c903925b160826691  20967647456  SSD2T/models/Pika h3 flex加速模型/models/diffusion_models/Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors
37e77dece967ebd140b6080f4e0104f9f0e9a2aebb97b0b7e270fd944b2b6942  20970379616  SSD2T/models/Pika h3 flex加速模型/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2  690592672  SSD2T/models/Pika h3 flex加速模型/models/latent_upscaler/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors
cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7  1956172304  SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors
e4d058fbd027377b925a0ee607b514ddd9037873fee3afa05d73b302e6f7f8e1  1956172176  SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_comfy_bf16.safetensors
de3745ceb7d8d5c20898dd8fa3a05f1c0b00089ccd55297b2a8bab95c766b0e0  1956172304  SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_ref2va_v1_bf16.safetensors
dfe46d972408d1094053ff1f30c720bf16176ec334962009767ab0fff29e6de2  3912311400  SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_turbo_8step_hd_ref2va.safetensors
0a52549c0893f6c90c892bf6e806fcd96dc16e7411ea62c1c807b39d43d95653  34038912128  SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors
4f57821f5837f32f7142b67d815606dbd7550f194e5c769f7d6c3f83b146a5e6  690592992  SSD2T/models/Pika h3 flex加速模型/models/latent_upscaler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors
```

## 附錄 B — 補集哈希清單

**補集（ComfyUI-Shared／引擎件／FL2VA_R01 shards／pi-H3 adapters）（32 檔）**
```text
bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923  27141342152  ~/ComfyUI-Shared/models/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors
35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6  15687142551  ~/ComfyUI-Shared/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779  20970379616  ~/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors
717b6a29358c7c53549333acd66dff787c662c672b459c10c4ce819df6ec26cf  20970379720  ~/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot_fused_flex_lora_v1.safetensors
ff55709f5349987f9bb4d3012ba49b0baffa17b9043a74e5e189d73448214306  20970379720  ~/ComfyUI-Shared/models/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot_requant_roundtrip.safetensors
e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a  20970379616  ~/ComfyUI-Shared/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
77784a4b43035e6df7b2c992323f91a32cabb3eb353a112c903925b160826691  20967647456  ~/ComfyUI-Shared/models/diffusion_models/Minimax-h3_Singularity_ref2va_v2_pruned_int8.safetensors
043e5a48e161610ef6c3ea974645220354d06fa618abca15f76d084812eb55c2  690592672  ~/ComfyUI-Shared/models/latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors
8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48  605254808  ~/ComfyUI-Shared/models/vae/minimax_h3_audio_vae_fp32.safetensors
7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522  5207808496  ~/ComfyUI-Shared/models/vae/minimax_h3_video_vae_fp16.safetensors
52a2c8c73583c86e4f41cdcce3a6ad0ea562987bc0bf3d60a0cef5f5c8e60c0e  2811065184  ~/ComfyUI-Shared/models/vae/minimax_h3_video_vae_int8_convrot.safetensors
cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7  1956172304  ~/ComfyUI-Shared/models/loras/pika_h3_flex_fl2va_v1_bf16.safetensors
de3745ceb7d8d5c20898dd8fa3a05f1c0b00089ccd55297b2a8bab95c766b0e0  1956172304  ~/ComfyUI-Shared/models/loras/pika_h3_flex_ref2va_v1_bf16.safetensors
dfe46d972408d1094053ff1f30c720bf16176ec334962009767ab0fff29e6de2  3912311400  ~/ComfyUI-Shared/models/loras/pika_h3_flex_turbo_8step_hd_ref2va.safetensors
aa0af27c33ee42ff48e50ba70ce03eefed72b4166e755df3fa63687892b28994  34038894550  SSD2T/models/MiniMax-H3-h3c-engine/convrot_engine_patched.safetensors
35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6  15687142551  SSD2T/models/MiniMax-H3-h3c-built/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
0b3386565e476bfdea287e9ea9f269d036e5c649ed14bb9b4afac1dc4661bd2a  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00001-of-00013.safetensors
9c98fd4579c9bc96d1b1bbf65c1243f9256df60bccd229570cecc61897773003  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00002-of-00013.safetensors
fa484c940d4170199fb69f5016739df2daf6ecd1150631b12a297e06e3964730  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00003-of-00013.safetensors
4a851df37cce2d14b39cb58df41def7b591b1f11b8520a32b421a5fa3e997c9f  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00004-of-00013.safetensors
3fe6ff94dc9d3107c6776a25277d2b72b5443f88cf0f4ed835fd5b65a94ea5d4  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00005-of-00013.safetensors
79b47e1b9ff03a2c6f06dd15a28972acf32c0867172ee34e5aa6e96b99494127  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00006-of-00013.safetensors
6ac4d6ce639786b722a8dd99843ed56dcab48a0d174a4b0f9b8cdcbe5160fb0f  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00007-of-00013.safetensors
03531812243fb0a333e01efa7e3d39750580bca8cbf2ba0529da419278eab736  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00008-of-00013.safetensors
7e82a80b0d0d267026eb841b81523069cc7b956c1ebd8a18c07e462ffb262487  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00009-of-00013.safetensors
ef0a1f6b65145232543dd2232d58d91a4d31f44b0da5084acf22cea123255481  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00010-of-00013.safetensors
bf885b8f2f078c5499b75fded21094a26bfe0e6e00bee276e499443ecd2f298d  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00011-of-00013.safetensors
dc717572d014ebf8527e35af815d10eb2f5a6bc87253b8a7d2f456965192db69  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00012-of-00013.safetensors
8bfd852d5817e9836de1d3ec8dbac1c5446b167568b717371f08282b22291aa2  93  SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer/model-00013-of-00013.safetensors
ef98527409eee4eaec8183265f4ee22d265680524237fae7149dbc203e11e739  2192176240  ~/ComfyUI-Shared/models/loras/pi-H3/pi_h3_2step_dwd_adapter_int8_convrot.safetensors
a2fa1caae2cd4a12f85cc3eccd2a360fe9dabf430623d47deca619605e96ee6d  2192176240  ~/ComfyUI-Shared/models/loras/pi-H3/pi_h3_4step_dwd_adapter_int8_convrot.safetensors
0a52549c0893f6c90c892bf6e806fcd96dc16e7411ea62c1c807b39d43d95653  34038912128  SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors
```

上游對撞基準：HF api tree（recursive=true）LFS oid，当日即時抓取。

