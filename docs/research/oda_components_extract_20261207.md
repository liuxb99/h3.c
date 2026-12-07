# ODA/Pika H3 Flex — on-disk component extraction (2026-12-07)

Read-only audit. Aliases: `PI`=`/Users/cyliu99/ComfyUI-Installs/piH3-ComfyUI/ComfyUI`, `CI`=`/Users/cyliu99/ComfyUI-Installs/ComfyUI/ComfyUI` (identical sparse-attn file), `CK`=`/Users/cyliu99/ComfyUI-Installs/ComfyUI/standalone-env/lib/python3.13/site-packages/comfy_kitchen`, `SL`=`PI/custom_nodes/comfyui-SelfLift` (**byte-identical** to `docs/upstream_refs/selflift/*`, diff clean). Production recipe: `/Volumes/SSD2T/models/Pika h3 flex加速模型/models/mac工作流/参考生视频加速_Mac_MPS兼容版.json`.

## 1. BlockSparseAttention / `sol-attn`
Node `PI/comfy_extras/nodes_sparse_attention.py:353-430`; attention override `:171-214`; H3 chunked producer `:248-307`; block patch `:310-350`; reference math `CK/backends/eager/sol_attn.py:120-245`; non-H3 generic op `PI/comfy/ldm/modules/attention.py:698-712`.

### 1.1 Parameters actually implemented (no gamma / top_p / window / block_size)
Schema `:366-409`, `execute` `:413-430`. Production widget values (node 155) decode as:

| JSON `['sol-attn',1.3,0.2,1,'',12288,256,'exact_kv_and_rows',false]` | real knob | default |
|---|---|---|
| 1.3 | `tau` (score-distribution sigmas) | 1.3 (0…4, step .05) |
| 0.2 | `start_percent` (dense below) | 0.2 |
| 1 | `end_percent` (dense above) | 1.0 |
| `''` | `dense_blocks`, parsed `"0,1,47-49"` `:26-35` | "" |
| 12288 | `min_tokens` (dense below) | 12288 |
| 256 | `extra_tokens` = `token_aug` | 256 (schema) / 0 (`execute`) |
| `exact_kv_and_rows` | `sink_conditioning` ∈ {exact_kv, exact_kv_and_rows, off} | exact_kv_and_rows |
| false | `verbose` | False |

**Correction:** `production_assets_audit_20261205.md:26` reads this array as `γ0.2, top_p 1, window 12288, block 256`; those names exist nowhere in the four on-disk copies (all 439 lines, identical). `0.2`=start_percent, `1`=end_percent, `12288`=min_tokens, `256`=extra_tokens. Block size is compile-time `BLOCK_SIZE=64`, `HEAD_DIM=128` (`:19-20`; kernel `BLOCK=64` `CK/.../eager/sol_attn.py:16`), not 256. `topk_ratio` (SLA/VSA `keep_percent/100`) is another branch, forced 0.0 for sol-attn (`:420`).

### 1.2 Math (reference implementation = port target)
q,k,v ∈ ℝ^(B,T,H,D), D=128, block=64, n=⌈T/64⌉, scale s (default D^-0.5), `log2s = s·log2e`.
1. Summaries `:166-167`: `kc[b,j]=mean_{t∈blk j}k`, `vc[b,j]=Σ_{t∈blk j}v` (sum, not mean); ragged tail length `T-(n-1)·64` clamped [1,64] `:49-62`.
2. K centring `:170-172`: `k_mean=mean_j kc`; `kc'=kc-k_mean`; `kc_var=mean_j(kc')²` per (B,H,D); token scores use `(k-k_mean)` so the shift is softmax-invariant per row.
3. Query-block centroid `:174`: `qc[b,j]=mean_{t∈blk j}q`.
4. `s_tok = q(k-k_mean)ᵀ·log2s` (B,H,T,T); `s_blk = q·kc'ᵀ·log2s` (B,H,T,n).
5. Proxy `:195-200`: `colmean[b,h,j,l] = (Σ_{t∈blk j} s_blk[t,l]) / lengths[j]` → (B,H,n,n).
6. **tau use** `:213-217`: `var = Σ_d qc²·kc_var` (B,n,H); `thr = tau·sqrt(var·log2s² + 1e-6)`; `exact = colmean > thr`. τ = number of predicted score-std units of the block-mean proxy a key block must clear.
7. Forced exact `:218-220`: diagonal band `|i-j|≤1`, sink KV blocks `[s0,s1)`, sink query rows `[q0,q1)`.
8. Row gather `:222-223`: all tokens inherit their query block's `exact` row (`ex_tok`).
9. Masking `:224-230`: rejected token scores → `-inf`; block-score column = that row's own `colmean`, zeroed where already exact; `tail=False` zeroes all pooled columns.
10. One joint base-2 softmax over `[token | block]` scores `:233-235`; `num = p_tok·v + p_blk·vc`; `den = Σp_tok + Σ p_blk·lengths[j]` (vc is a sum); out `:236-238`.
11. `topk_ratio>0` replaces 6-7 with per-row top-k on colmean (sinks excluded, `k=clamp(round(ratio·n),1,n-1)`, `>=` k-th keeps ties) `:202-212`. `coarse_gate` (VSA) adds `gate·softmax(qc·kcᵀ·s)·(vc/len)` `:77-96,241-244`.
12. CUDA kernel is fused INT8; reference is fp32 with cos≈0.999 (`:6-9`). Port the fp32 form.

### 1.3 `exact_kv_and_rows`
H3-only, `sinks()` `:84-100`, driven by `transformer_options["minimax_h3_layout"]` (`PI/comfy/ldm/minimax/model.py:383-500`: `seq_len`, `segments=(start,stop,kind)`, `signature=(text_t,lat_t,lat_h,lat_w,audio_t)`). `off` = no sinks; `exact_kv` = `sink_blocks=(0, ceil(video_start/64))` so every query sees the packed prefix (text+refs/cond+audio) exactly; `exact_kv_and_rows` = same **plus** `sink_q=(audio_start//64, ceil(video_start/64))`, i.e. target-audio query rows run fully dense over all keys (protects generated audio); no audio segment ⇒ `sink_q=sink_blocks`. Tooltip cost ≈3% (`:404-406`).

### 1.4 Eligibility / shapes (no-op on macOS today)
Patch installs `optimized_attention_override` `:217-226`; for `MiniMaxH3Model` replaces `double_block` attention `:342-347`. Sparse is declined when (`:68-82,154-168,229-245`) sigma outside [start,end], `tokens<min_tokens`, `block_index∈dense_blocks`, mask present, `device!="cuda"`, no compiled kernel, dtype ∉{bf16,fp16,fp32}, `head_dim≠128`, cross-attn/GQA, or H3 `x.dtype≠bf16`; VSA also needs a layout. **On macOS `_ineligible` returns "not on CUDA" (`:156-157`) ⇒ always dense; the eager `sol_attn` is the only executable reference here.**
H3 shapes: T = text + refs/cond + audio + `lat_t·(H_lat/2)·(W_lat/2)` (patch 1×2×2; `model.py:508-515`: hidden 5376, 50 layers, 56 heads, head_dim 128, 24ch video / 32ch audio, shifts 12/3). 1344×768 → frame grid 24×42=1008; `lat_t=((F-5)//17)·5+2`=37 at F=124 ⇒ 37 296 video rows ≫ `min_tokens` 12288, so τ=1.3 is active by design.

## 2. SelfLiftH3Sampler
Node `SL/nodes.py:468-512`; engine `:229-465`; lift `SL/selflift.py:102-136`; paired lifts `:18-99`; upscaler `SL/h3_upscaler.py:121-400`.

### 2.1 Defaults / production
`:471-491`: `cfg` 5.0 (prod **1.0**), `transition_step` 6 (prod **3**), `lowres_scale` 0.5 (prod **0.4**), `rho` 0.0 (image sampler 0.3), `w_min` 0.5, `w_max` 1.0, `upscaler_model`=first "h3" file in `models/latent_upscale_models` (prod `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`), `highres_tiling` False, `upscaler_unload` True, `model_hires` optional. Production schedule: BasicScheduler simple, 6 steps. Validation `:98-112,235-243`: `CONST` rectified-flow model, `sample_euler` with `s_churn=0`, sigmas non-increasing, `1≤ts≤len(sigmas)-2`, `sigmas[ts]<1`, `0.25≤lowres_scale≤1`, `0≤rho≤1`, `0≤w_min≤w_max≤1`; `noise_mask` excludes `highres_tiling`.

### 2.2 Two-stage denoise (NFE-preserving)
Target latent (B,24,T,H,W); `h=max(2,round(H·lowres_scale/2)·2)`, `w` likewise `:259-261`; audio (B,32,2,T40) has no spatial dims and rides through (`:77-86`).
**Stage L** `:372-380`: `noise_low=prepare_noise(low_latent,seed)`; sample `sigmas[:ts+1]` on the low-res latent; keyframe cond latents resized to (h,w) bilinear + per-channel/frame mean match `:174-208`. `callback_low :340-366` stores `x`,`x0` at step `ts-1`; exactly `ts` model calls.
**Transition** `:382-435`: (1) `sigma_k=sigmas[ts-1]`, `sigma_next=sigmas[ts]`; (2) aux streams advanced one Euler step with the same boundary `_euler_step :169-171`: `x+(x-x0)·(σ_next-σ_k)/σ_k`, so no extra denoiser call `:387-388`; (3) `z0_low=latent_format.process_out(x0_video)` `:390`; (4) paired lifts (Eq.4-5): `z_lat`=learned upscaler or `F.interpolate(nearest|bilinear|trilinear)`, `z_pix`=VAE decode→×16 upscale (Lanczos/bicubic antialias, fp16 32-frame chunks)→VAE encode (`selflift.py:29-61,74-99`); (5) consistency lift §2.3; (6) re-noise `:424-431`.
**Stage H** `:452-455`: sample `sigmas[ts:]` full-res (optional `model_hires`), exactly `total_steps-ts` calls ⇒ total NFE = `total_steps` (prod 3+3=6).
Shift-12 example: σ=12t/(1+11t) over knots [1,.75,.5,.25,.1,.04,0] → `[1,.9730,.9231,.8000,.5714,.3333,0]`; ts=3 ⇒ σ_k=.9231, σ_next=.8000.
Mask `:156-166,278-295,405-409`: post-CFG hook `denoised=d·m+anchor·(1-m)` pins unmasked regions to the clean anchor (exact under Euler); `z0_high` re-blended with the true original before re-noising.
**Noise re-injection** `:424-431`: `n=prepare_noise(z0_high,(seed+1) mod 2^64)`; `state=σ_k·n+(1-σ_k)·z0_high` (`CONST.noise_scaling`, `PI/comfy/model_sampling.py:94-97`); one Euler step to σ_next; `inverse_noise_scaling=·/(1-σ_next)` `:99-101`; high stage gets `resume_latent` with **zero** noise `:429-431` (the reused interval is not re-noised).

### 2.3 Consistency lift (`selflift.py:109-136`)
```
if rho<=0 or w_max<=0: return z_lat            # pure latent lift (H3 production path)
if mask is None and rho==w_min==w_max==1: return z_pix
delta = z_pix - z_lat
s     = mean_c |delta|                          # per-location risk
thr   = quantile(s, 1-rho)  (per batch; mask>0 only when masked)
sel   = s >= thr
w     = w_min + (w_max-w_min)*(s-s_min)/(s_max-s_min+1e-8)   over sel only
z0_high = z_lat + w*delta                       # top-rho locations, strength ramps w_min→w_max
```
Branch skip `nodes.py:396-400`: `need_pix=rho>0 and w_max>0`; `need_lat=not(rho>=1 and w_min>=1 and w_max>=1)`. At `rho=0` the VAE round trip is skipped and the external upscaler is the only lift.

### 2.4 Latent upscaler (3D conv) + config.json
Two implementations of one architecture. Node path `SL/h3_upscaler.py:121-236` — `LatentResizer3D(in_channels=24, channels=512, in_blocks=12, out_blocks=12, temporal_every=2, temporal_kernel=5, dropout=0.1, attn=False, embed=64)`: `conv_in 24→512 (3³)` → 12×[ResBlockEmb3D(512,emb 64) + every 2nd a TemporalConv(5,1,1 dw + 1×1)] → `interpolate(trilinear, align_corners=False)` to (T,H,W) → same 12-block stack → GN32 → SiLU → `conv_out 512→24 (3³)`. ResBlock `:67-96`: `SiLU(GN32(x))→conv3`, modulation `out_norm(h)·(1+scale)+shift` from `MLP(scale-1)` (64→2·512), zero-init out-conv, identity skip. TemporalConv `:99-118`: residual, zero-init pwconv, depthwise over T only (chunking exact). Temporal chunking `:42-45,152-160`: `chunk=32`, `overlap=k//2=2`, windows `(start,end,start-2,end+2)`, linear cross-fade weights `1/(b+1)…b/(b+1)` divided by weight sum `:185-211`. `scale=(H/h+W/w)/2`; `(x-mean)/std` in and de-normalize out with `LATENTS_MEAN/STD` `:385-392`.
Native path `PI/comfy/ldm/minimax/latent_upscaler.py:99-148` (node `MiniMaxH3LatentUpscaleWithModel` `PI/comfy_extras/nodes_minimax_h3.py:640-670`): same blocks + `SLAB=16` frames/halo 1, clip-wide GroupNorm stats via `group_norm_stats3d`, depthwise temporal conv as shifted MACs, channels_last_3d, normalization applied at input and output.
`config.json` (`/Volumes/SSD2T/models/Pika h3 flex加速模型/models/latent_upscaler/config.json`, 3.8 KB, 345 280 216 params): `in_channels 24, channels 512, in_blocks 12, out_blocks 12, temporal_every 2, temporal_kernel 5, dropout 0.1, attn false, embed_dim 64, norm 32, conv 3³, trilinear/align_corners false, scale_emb "scale-1", scale_range [1,4]`. **Informational only** — ComfyUI infers arch from the state dict (`_detect_arch :256-284`).
Tiling: `highres_tiling` swaps in a spatially tiled DiT (`SL/h3_tiling.py:206-218`); axis = larger of H/W; `_regions` gives 1-8 tiles, `overlap=min(4,max(1,patches//8))` patches, weight `(i+0.5)/overlap`, audio from tile 0 only, CPU accumulator `:17-30,74-112`; tile count chosen by memory estimate `:150-180`. VAE-side tiling is separate (`tile_size=256`, `tile_overlap_min=64`, `PI/comfy/ldm/minimax/vae.py:565-612`). `upscaler_unload` frees the patcher right after the lift (`h3_upscaler.py:395-399`).

## 3. MiniMaxH3ReferenceToVideo + `sol_vae`
Node `PI/comfy_extras/nodes_minimax_h3.py:259-380`; helpers `:30-108`. Inputs: `clip`, optional `vae`/`audio_vae`, `prompt`, `width=1344`, `height=768`, `length=124` (step 17; trained ~124-362), `ref_image_size∈{match,max}`=match, autogrow `ref_images`≤9 / `ref_videos`≤3 / `ref_video_audios`≤3 / `ref_audios`≤3. Outputs `positive`, `LATENT`.
Image sizing `:313-328`: `match` → `scale=min(1,sqrt((W·H)/(w·h)))`; `max` → `scale=min(1,2048/min(w,h))`; snap to `CANVAS_MULTIPLE=32`, Lanczos, latent `(th//16,tw//16)`. Videos `:331-366`: `adapt_canvas` (768 short edge, 768·1344 cap, 32-grid), frames truncated to `n%17==5`, Qwen at 2 fps with timestamps, full-rate VAE encode. Order: images, then per-video `<Audio j>` before `<Video k>`, then standalone audio (1-based per type) `:310-380`. Payload `cond["minimax_refs"]`: `{kind: image|video|video_audio|audio, latent_h, latent_w, latent_t, ref_audio_t, latent, audio_latent}` `:328,364-366,374`. Empty latent: video `[B,24,lat_t,H/16,W/16]`, audio `[B,32,2,T40]`, `lat_t=2 if F≤5 else ((F-5)//17)·5+2`, `T40=round(F/24·40)` `:70-108`.
**`sol_vae` = "Sol-H3-VAE"**: a decoder variant of the same H3 video VAE, not a node. `NonCausalViT3DDecoder` `PI/comfy/ldm/minimax/vae.py:443-563`: ViT decoder pruned to **24 layers**, whole clip at once (no tiling, no temporal overlap recompute), `heads=32, dim_head=64` (dim 2048), patch 16³ spatially / 4 in time, `window=16` (16×16-token spatial windows), `block=5` latent frames, `time_shift=2`, `ring=2` block ring, 4 register + 1 zero global row per block, `frames_to_trim=3`, window-local rope. Selected via `MiniMaxH3VideoVAE(noncausal_decoder=True)` `:628-640`; loader detects `"decoder.blocks.0.scale1" in sd` and un-prefixes a released `blocks.*` decoder (`PI/comfy/sd.py:1066-1085`). **Weights absent locally** (no `minimax_h3_sol_vae_*` file on this Mac; `production_assets_audit_20261205.md:28,92`). Present instead: the decoder source, stock causal `ViT3DDecoder` `vae.py:378-441`, `LATENTS_MEAN/STD` (24ch, `vae.py:25-42`), and VAEs `minimax_h3_video_vae_fp16` (5.2 GB), `minimax_h3_video_vae_int8_convrot` (2.81 GB), `minimax_h3_audio_vae_fp32` (605 MB) in `ComfyUI-Shared/models/vae/`.

## 4. Explicit absences / caveats
1. `gamma`/`top_p`/`window`/`block_size` do not exist in any on-disk sol-attn source (4 identical 439-line copies); `BLOCK=64` hard-coded. Audit line 26 mapping is wrong (§1.1).
2. sol-attn cannot execute on this Mac (CUDA kernel only ⇒ dense fallback `:156-157`); port target is `CK/backends/eager/sol_attn.py`, fp32, O(T²) memory.
3. `sol_vae` weights absent locally (upstream Comfy-Org only); architecture is on disk.
4. `SelfLiftH3Sampler` == `docs/upstream_refs/selflift` byte-identically, including `h3_tst.py` (`SelfLiftH3TST`, tau 0.2) which is orthogonal to the two-stage sampler.
5. Production SelfLift is `rho=0` + external upscaler (`lowres_scale=0.4`, `transition_step=3`, cfg=1); `rho/w_min/w_max` only matter on the SelfLift-zero route (`upscaler_model="none"`).
