# h3.c SSD-streaming / low-memory machinery — source audit & tela-port gap map

Date: 2026-12-04 (branch docs/evidence/h3_r08_emu). Scope: read-only audit of h3.c's existing
low-memory machinery, to size the gap before porting tela concepts (C++/CUDA low-VRAM streaming
for the same MiniMax-H3 model) into either a tela-native-Metal backend or h3.c itself.
Every claim is labeled **FACT** (file:line in this repo) or **INFERENCE** (derived, not directly
shown by one line). Line numbers verified against the working tree on 2026-12-04.

Constants anchoring the arithmetic:
- DiT: 50 blocks — `#define H3_DIT_BLOCKS 50u` (h3_dit_schedule.h:11).
- Per-block streamed matmul set = qkv (21504×5376) + out (5376×7168) + fc1 (28672×5376) +
  fc2 (5376×14336) = 385,351,680 elements → **735 MiB BF16 per block, 35.9 GiB for all 50**
  (h3_dit.c:946-949 names/sizes; element math INFERENCE from those sizes).

---

## 1. `--ssd-streaming` — how DiT weights stream from SSD today

**Entry surface.** CLI flag `--ssd-streaming` (main.c:35 help, main.c:270 long option,
main.c:357 sets `params.ssd_streaming`); runtime field validated at h3.c:649-653
(`ssd_streaming && use_int8_row_fc2` rejected — streaming is BF16-only); part of the prepared
pipeline cache key (h3.c:173,179) so mode changes force a re-prepare. Terminal UI toggle
`!ssd-streaming [on|off]` (h3_cli.c:163,588-596); status line prints "SSD BF16" vs "resident"
(h3_cli.c:196-197).

**What is prepared (once per pipeline build).** For every *active* block, instead of loading
weights, h3.c records (path, file_offset, elements, field) per matmul tensor
(`prepare_stream_source` h3_dit.c:910-934, sources sorted by path then offset for sequential
read coalescing h3_dit.c:901-908; 4 sources per layer h3_dit.c:946-949: qkv/out/fc1/fc2).
Block norms + per-block AdaLN tables stay **resident GPU** even in SSD mode
(`load_block_norms` called alongside `prepare_stream_layer`, h3_dit.c:1671-1675). Two double-
buffer slots (`stream_slots[2]`, h3_dit.c:214) of the 4 matmul tensors each are allocated
(`allocate_stream_slot` h3_dit.c:956+, alloc path h3_dit.c:1695-1701) = **2×735 MiB ≈ 1.47 GiB
GPU-resident weight footprint** (INFERENCE from sizes at h3_dit.c:946-949). The first active
block is streamed synchronously to prime slot 0 (h3_dit.c:1702-1712).

**Per-step, per-block execution (h3_dit.c:3463-3523).** In the block loop, for each active
block: (a) assert the prefetch for *this* block already landed (`stream_ready_layer != block`
→ hard fail, h3_dit.c:3469-3474); (b) borrow the ready slot's 4 tensors as the block's weights
(h3_dit.c:3476-3483); (c) **spawn a pthread to pread the *next* active block's weights into the
other slot** (`stream_job.layer = future`, `slot = ready_slot ^ 1`, h3_dit.c:3485-3502;
`read_stream_layer` h3_dit.c:993-1016 loops the 4 sources through
`h3_gpu_tensor_stream_file_bf16`); (d) enqueue `run_block` GPU work; (e) after the block is
enqueued, `h3_gpu_submit` the current work then `pthread_join` the prefetch (h3_dit.c:3520-3543,
accounting `stream_wait_seconds / stream_bytes / stream_read_seconds`).

**Sync points / serialization.** Prefetch depth is exactly **1 block ahead**, overlapping only
with the current block's GPU execution; the join is a hard barrier before the next block's
commands can be enqueued (h3_dit.c:3520-3536). Command-buffer splitting is force-disabled in
SSD mode (`if (dit->ssd_streaming) command_blocks = 0;` h3_dit.c:3423) — one outstanding chain
at a time, because slot reuse after submit would otherwise race. No F_NOCACHE bypass for
non-stream loads; **the stream path sets `F_NOCACHE` on its fd** so streamed pages bypass the
unified buffer cache (h3_gpu.m:773-777; selected by `h3_gpu_tensor_stream_file_bf16`
h3_gpu.m:808-813 calling the `_mode(..., uncached=1)` core h3_gpu.m:746-799 which preads
directly into the existing Shared MTLBuffer's `contents`).

**Read bandwidth model (INFERENCE).** A full 50-block core-eval step re-reads ≈35.9 GiB. The
parent task's measured ~50 s/step baseline ⇒ ≈750 MB/s effective end-to-end (read+enqueue
serialized) — consistent with Thunderbolt/external NVMe, not internal-SSD saturation. Reads use
plain per-tensor `open()`+`pread()` (no mmap, no persistent fd; h3_safetensors.c:507+
`h3_st_read_data` pattern, reused via path+offset sources).

**Traffic reducers already coupled to streaming (all FACT).**
- Step-level velocity reuse: `--denoise-reuse`/`reuse_interval` picks a subset of steps to
  evaluate the network at all; unevaluated steps reuse cached velocity, so **no SSD read on
  those steps** (h3_dit.c:4209-4308, reuse schedule h3_dit.c:4227-4241).
- Block-level core skip: `core_reuse_interval` > 1 short-circuits the whole block loop
  (`evaluate_core`, residual add-back) around the streaming block loop (h3_dit.c:3417-3418).
- Block dropping: `--dit-layers` gate-ranked skip list — blocks 2..48 scored, lowest dropped,
  first two + last forced active (h3_dit.c:1628-1662); inactive blocks are skipped in the loop
  (`if (!dit->block_active[block]) continue;` h3_dit.c:3454) **and never streamed**
  (load_core skip h3_dit.c:1666-1670). Streaming traffic scales with active blocks.
- Token reduction (sequence shrink mid-stack) composes with streaming; the join point is
  special-cased at the reduction boundary (h3_dit.c:3444-3453, 3456-3458).

**Mode exclusions (FACT, gating the ladder).** SSD streaming disables every int8 tensor-core
mode: `native_int8`, `int8_mlp`, `int8_qkv`, `int8_attention_out` all require
`!dit->ssd_streaming` (h3_dit.c:2095-2103), and h3.c rejects streaming + row-fc2 int8
(h3.c:653). Today you get *either* streamed BF16 *or* resident int8 — never quantized
streaming.

---

## 2. Weight loading paths — resident vs streamed, by mode

**Safetensors loader.** Header parse + tensor index (`h3_st_header`, open+read header,
h3_safetensors.c); payload reads are per-tensor `open()`/`pread()` loops into a caller buffer
(`h3_st_read_data` h3_safetensors.c:507-535). **No mmap anywhere in the C-side loader** (FACT:
grep `mmap` in *.c returns zero; only h3_gguf_metal.m and Objective-C side use mmap — see §3/§4).
GPU upload = pread into a freshly `newBufferWithLength` Shared MTLBuffer
(`h3_gpu_tensor_load_file` read loop h3_gpu.m:708). `h3_weight_store` holds only the parsed
headers/index (h3_weights.c:12-15) — files are re-opened on demand, so the store itself is a
few MB, not a mmap window.

**DiT resident modes** (all load-once-and-hold in GPU until `h3_dit_free`):
1. Plain BF16 resident (`bf2`/`load_block`): all 50 blocks' matmuls + embeds + AdaLN tables
   resident ≈ 36 GiB — needs a 64 GB class Mac (INFERENCE from §0 arithmetic).
2. Comfy **int8_tensorwise** checkpoint (`bf2` detects quantized files, h3_dit.c:397-429):
   loads I8 payload + per-row F32 `.weight_scale` sidecar tensors, validates the
   `comfy_quant` sidecar format gate (`"int8_tensorwise"`, convrot groupsize;
   h3_weights.c:349-374), then **materializes BF16 on GPU at load** via the staged dequant
   kernels (`h3_weight_load_bf16_from_i8` → `h3_gpu_dequant_convrot` for rotated weights,
   h3_weights.c:509-574; plain rows dequant h3_weights.c:573-575 path) and **frees the I8
   temps** — runtime sees exact BF16. Consequence: comfy-int8 halves *SSD read volume + load
   time*, but the **GPU working set stays full BF16 ≈36 GiB** unless combined with
   int8 re-quant consumers below (FACT: comment h3_dit.c:398-402 "Materialize BF16 on the GPU
   here; every downstream consumer ... behaves exactly as in the BF16 baseline").
3. Runtime requant resident: `int8_mlp` (M5 Metal4 int8 tensor-core MLP, gate/up+fc2 quantized
   at load, `quantize_block_mlp` h3_dit.c:1707), `int8_qkv` (h3_dit.c:1704),
   `int8_attention_out` (h3_dit.c:1709-1711), `native_int8` (H3_NATIVE_INT8: out-proj & FC2 run
   in convrot int8 space directly from checkpoint payloads, h3_dit.c:142-148, 2095;
   `load_native_int8` h3_dit.c:1700-1702), `keep_bf16_mlp` hybrid flag (h3_dit.c:155).
   These keep **int8 (1 B/elem ≈ half of BF16) resident** for the covered tensors and run fused
   int8 GEMMs (§4). All excluded from SSD mode (§1).
4. GGUF R5b (`H3_GGUF_MODEL`, h3_dit.c:2063-2088): DiT matmul weights bound IQ1_S-packed,
   resident *as quant pages* (§4); `bf2` deliberately leaves the BF16 slot empty for IQ1_S
   tensors (h3_dit.c:390-396); non-registered tensors (TE/VAE/norms/AdaLN) **widen from GGUF on
   the host at load** through the weights fallback (`g_gguf_fallback`, h3_weights.c:16-49; IQ1_S
   refuses to widen). Prints resident packed GiB on bind (h3_dit.c:2085).

**TE / VAE / audio loaders.** Text encoder opens the store, loads its weights, computes
embeddings, frees its GPU context **inside one call** (`h3_weight_store_open`
h3_text_encoder.c:517; `h3_gpu_free` h3_text_encoder.c:539,786,807) → TE weights are resident
only during the encode stage, re-read from SSD on every generate, never streamed, never cached.
Video VAE decoder: see §6 (two modes). Audio VAE encode/decode open the store per call and hold
F32 weights resident during the stage (h3_audio_vae.c:682 encode, h3_audio_vae.c:1296 decode).

---

## 3. Metal buffer management

**Allocation model.** One `MTL::Buffer` per tensor, `newBufferWithLength` +
`MTLResourceStorageModeShared` (h3_gpu.m:564-565). **No arena, no sub-allocation, no buffer
pool, no LRU anywhere** in h3_gpu.m (FACT: grep `newBufferWithLength|StorageModeShared` hits
only these per-tensor paths; there is no allocator abstraction). CPU-visible host pointers
(Shared) everywhere — the design assumes unified memory headroom, not an explicit device/host
working-set split (INFERENCE from h3_gpu.m design).

**Free & reclaim.** `h3_gpu_tensor_free` drops the buffer and calls
`setPurgeableState:MTLPurgeableStateEmpty` so macOS can reclaim wired pressure immediately
(h3_gpu.m:815-829, purgeable at :826). Stats track `live_bytes`/`peak_live_bytes` per GPU
context (h3_gpu.h:19-20; update h3_gpu.m:574-576) and per-stage profile labels/marks
(`h3_gpu_profile_set_label/mark`, e.g. h3_dit.c:2173,2208; printed in run profile lines
h3_dit.c:4490-4505 which include the `ssd_streaming` flag + streamed GiB totals) — so peak
per-stage bytes *are* measurable today (useful for ladder calibration).

**Reuse tricks instead of a pool.** DiT "activation arena" is aliasing, not pooling: by default
`attention_heads` and `mod_mlp` alias the `qkv` buffer (`activation_aliases`,
h3_dit.c:1785, 1840-1843) — saves ~2×sequence×7168 B without any allocator. A fixed activation
set is preallocated for the whole sequence at build time (h3_dit.c:1790-1815; qkv alone =
sequence×21504×2 B, dominant at high resolutions; INFERENCE). The P3-C comment at
h3_gpu.m:628-668 records that zero-copy `newBufferWithBytesNoCopy` upload was tried and reverted
for host buffers; only the GGUF path uses noCopy successfully today (§4). Grow-cache exists just
for GGUF matmul outputs (`out_buffer`/`out_capacity`, h3_gguf_metal.m:93-94).

**GGUF residency = the one page-reclaimable weight store.** Each GGUF tensor gets a read-only
`mmap` of exactly its payload page span in the GGUF data region +
`newBufferWithBytesNoCopy(deallocator:nil)` so Metal references the file pages with zero copy;
"weights stay in their packed quant layout", clean pages are OS-purgeable, re-read on demand
(h3_gguf_metal.m:8-19 model comment; region struct h3_gguf_metal.m:70-84). This is architecturally
closest to tela's mmap+madvise streaming, but limited to IQ1_S (h3_gguf_metal.m:53-66 registry)
and wired with host round-trips (§4) so it is a correctness-oracle path, not a perf path.

---

## 4. Dequant kernels — fused vs staged

**Staged (materialize-then-compute):**
- `h3_dequant_int8_rows` — I8 + per-row F32 scale → BF16, one pass (h3_shaders.metal:1320-1341),
  driven from weights loader at load time for comfy checkpoints (h3_weights.c:509-575).
- `h3_dequant_convrot_rows` — same but folds inverse Hadamard rotation + qkv row-permutation +
  scale into the dequant (h3_shaders.metal:1343-1377; Hadamard built host-side
  h3_weights.c:470+, cached in DiT h3_dit.c:127,319).
Both are load-time materializers: outputs are resident BF16 (§2 mode 2). Staged = extra 2×
temp memory during load, zero cost per step.

**Fused int8 GEMM (tensor-core, resident int8 weights):** Metal4 tensor-op int8 matmul family
`h3_linear_int8_nax_r128` (h3_shaders.metal:2627+), full-K variants :2680-2793, grouped int8
:2878-2958, fused `h3_fc1_swiglu_int8_*` (fc1+SwiGLU in one kernel, :2420-2626), fused
int8 QKV+RoPE splits (:1969-2420), activation-side fused requantizers
`h3_rotate_quantize_bf16_int8_rows` (:1412, per-row/row128/cached variants), head-major
transpose-quant (`h3_gpu_linear_int8_head_major_bf16` h3_gpu.h:363-371), fused gate-adaln
quantizer (h3_gpu.h:455), grouped qkv int8+RoPE (h3_gpu.h:507). Host API:
`h3_gpu_linear_int8_bf16`/`h3_gpu_mlp_int8_bf16` (h3_gpu.h:318-387). Semantics: **weights stay
int8 on GPU; activations are quantized fused into the GEMM** — a working A×W-INT8 pipeline,
h3.c's strongest low-VRAM compute primitive (FACT: h3_gpu.h:318-360 contract; kernel list above).

**Fused INT-low-bit GEMM (IQ1_S ≈1.56 bpw):** `kernel_h3_mm_gguf_iq1_s_f32` is a verbatim port
of ggml-metal `mul_mv_iq1_s_f32` — dequant folded into the matmul over packed 50 B/256-elem
blocks (h3_shaders_iq1s.metal:1-58, struct :36-47). Full DiT IQ1_S matmul set would be
**≈72 MiB/block, 3.5 GiB all 50** (INFERENCE from 1.5625 bpw × element counts in §0). BUT the
engine-side wiring (`dit_gguf_stage`, h3_dit.c:2830-2899) drains the GPU chain, reads activations
back to host BF16, converts to F32, calls the blocking `waitUntilCompleted` Metal GGUF matmul on
host buffers, converts back and re-uploads (h3_dit.c:2859-2894; GGUF ctx comment
h3_gguf_metal.m:21-23) — a per-call GPU→CPU→GPU round-trip per linear layer, acceptable for an
oracle, ~unusable for a fast 50-step ladder. Non-registered GGUF types (F32/F16/Q8_0 incl. all
of TE/VAE) expand on the host per call as an F32 oracle (h3_gguf_metal.m:14-19,64) — no fused
Q8_0/Q4-class Metal kernel exists (h3_gguf_metal.m:53-58 registry comment). **Gap vs tela: no
fast fused INT4/IQ1_S tensor-core GEMM path exists; the only fused sub-8-bit kernel is the slow
oracle wiring.**

---

## 5. Stage memory lifecycle (TE → DiT → VAE handoff, where peak lives)

Pipeline in `h3.c` generate (order FACT, footprints INFERENCE from §1-§4):
1. **TE / multimodal conditioning** (h3.c:1496 multimodal encode; text path
   h3_text_encoder.c): opens its own GPU ctx, all TE weights resident F32/BF16 during the call,
   freed inside the call (h3_text_encoder.c:539,786,807). Embeddings handed to DiT as small
   tensors. Peak during TE ≈ TE weights + activations (TE has no quantized loader path today, no
   streaming; gap §8).
2. **Reference video/audio encode** (video VAE encode + audio VAE encode): stage-resident
   (h3_audio_vae.c:682).
3. **DiT build/load** (h3.c:1578-1607 `h3_dit_load_conditioned`, incl. `ssd_streaming` param;
   cached across generations under `h3_prepared_key` when caching enabled, h3.c:166-186 key).
   With `preview_denoise`, the **video VAE preview decoder (~9 GiB resident weights, §6) is
   acquired *before* denoise and kept resident throughout denoising** for live previews
   (h3.c:1641-1657 `h3_acquire_video_decoder`) — DiT slots/weights + preview-VAE weights + both
   activation sets coexist ⇒ this is the **peak-memory configuration of the pipeline**
   (INFERENCE; consistent with the "after DiT retires, ~9 GiB" note at h3_video_vae.c:519-520).
4. **Denoise loop** (h3.c:1658-1709): latents/velocities are **host-side F32 arrays**; each step
   uploads→GPU→downloads velocity (CPU Euler h3_dit.c:4209-4308; velocity buffers malloc'd
   h3_dit.c:4272-4281; GPU sampler alt h3_dit.c:4222-4226). GPU peak during this stage =
   weights mode footprint (resident 36 GiB / int8 ~half / SSD 1.47 GiB + norms) + full-sequence
   activations (dominant term qkv sequence×21504×2 B, h3_dit.c:1797; shrunk by token_reduction).
5. **DiT retired** (`h3_dit_free` h3.c:1711-1713) *before* decoders run, unless cached — so the
   non-preview final decode runs with DiT memory already reclaimed.
6. **Audio VAE decode** (h3.c:1715-1722) then **video VAE decode** (h3.c:1738-1751; preview
   decoder path 1738-1740, one-shot streamed path h3.c:1741 `h3_video_vae_decode`).
7. **Mux/encode** (h3.c:1851 → h3_ffmpeg.c): frames/audio are piped to x264/aac child processes
   via `pipe()` (`pipe:0`/`pipe:1` args, h3_ffmpeg.c:84,192-202,298-308,418-427,524-535) —
   ffmpeg stage is streaming, O(1) memory (INFERENCE from pipe-based CLI args; frames arrive
   per-chunk from the VAE).

**Where peak actually comes from (INFERENCE, ranked):** (a) resident-BF16 DiT on small GPUs —
36 GiB weights, unavoidable without SSD/int8 mode; (b) DiT full-sequence activation buffers
(§3) at high resolution/frames — grows with pixels×frames while weights shrink in SSD mode;
(c) preview-denoise co-residency DiT+VAE (§5.3); (d) host-side full-video float RGB in
chunked VAE decode (§6) — host RAM, not Metal, but real working set on a 2/4/6-GB-ladder host.

---

## 6. Existing chunking / windowing

**Video VAE decoder — temporal chunking + spatial tiling exist (both paths):**
- One-shot `h3_video_vae_decode` (h3_video_vae.c:1184-1252): chunk contract
  `CHUNK_LATENT_TIME=7` latent frames → 17 output frames + 5-frame carry context,
  `FIRST_CHUNK_FRAMES=22`, 36 transformer `LAYERS=36` (all FACT: h3_video_vae.c:15,16,19);
  spatial tiles `TILE_PIXELS=256` px, `SPATIAL_RATIO=16`, `TILE_OVERLAP_MIN=64` px tile overlap
  (FACT: h3_video_vae.c:28-30; auto tile sizing `configured_tile_pixels` h3_video_vae.c:666-690,
  `H3_VAE_TILE_PIXELS` env :667). Falls through to `decode_chunked` when latent time/size
  exceeds one chunk/tile (h3_video_vae.c:1224-1233). Weights for the single-chunk case are
  **streamed per block**: `run_decoder` loads block i immediately before use and frees it
  immediately after — loop load_block→run_block→submit→free_block (h3_video_vae.c:458-516,
  per-block free at :500 region :499-501), `load_block` h3_video_vae.c:169-197 via `f1/f2` →
  `h3_weight_load_f32` (FACT: h3_video_vae.c:125-141), `free_block` h3_video_vae.c:141-167 —
  **FP32 weights, ≈2× the BF16 byte footprint** (INFERENCE from dtype); ~9 GiB re-read per full
  decode pass (code comment "avoids rereading 9 GiB", h3_video_vae.c:531), ~one block resident
  at a time.
- Chunked path `decode_chunked` (h3_video_vae.c:1047-1182): loads decoder weights **resident
  once** (`load_resident_weights` call h3_video_vae.c:1085-1088, loader definition
  h3_video_vae.c:518-531; "uses about 9 GiB after the DiT has been retired" comment
  h3_video_vae.c:531) then loops chunks×tiles with `run_resident_tile`
  (h3_video_vae.c:533-557), tile-axis overlap math (h3_video_vae.c:696-724, overlap units in
  `SPATIAL_RATIO` px) and spatial `stitch_tiles` compositing (definition h3_video_vae.c:761,
  called :883, :1139) plus
  **cross-fade temporal blending of the 5-frame overlap** (h3_video_vae.c:1147-1163). Host-side
  it **accumulates the whole clip as float RGB in RAM** (`final_rgb` + `temporal_overlap`
  mallocs h3_video_vae.c:1096-1103, freed only after all chunks, :1170-1177) — O(total_pixels×3×4B)
  host peak (e.g. 720p×200 frames ≈ 3.3 GB float RGB; INFERENCE arithmetic).
- Preview decoder (live denoise previews): resident load at acquire
  (h3_video_vae.c:934,940-942 `h3_weight_store_open` + `load_resident_weights`), tiled decode
  entry points h3_video_vae.c:831-981 (preview `h3_video_vae_decoder_preview` :953, decode
  `h3_video_vae_decoder_decode` :977) — weights never streamed here because the
  decoder must stay hot during denoise (h3.c:1641-1657).

**DiT — token pooling, not windowing.** `token_reduction` shrinks the sequence for middle
blocks (begin/end ramp, H3_TOKEN_REDUCTION_EARLY/SCALE tuning h3_dit.c:661-697), entered/left
inside the block loop (h3_dit.c:3444-3458, enter at `enter_token_reduction` boundary). This is
sequence compression, **not** MultiDiffusion: no sliding spatial window over latent tiles with
per-window denoise + ensemble average exists anywhere (grep `multidiff` → only §-free results;
grep `window` in h3_dit.c returns only GPU-sampler/drain-chain terminology
(h3_dit.c:2651,3858-3909) — no spatial batching of denoise). Each step runs
the whole sequence on the whole (reduced) token set.

**No `--vae-tiling`-style switch for the DiT attention itself** beyond token_reduction/
row-selection helpers (`row_map` gather/scatter parameters threaded through the linear/MLP
APIs, h3_gpu.h:129-161,415-441; `use_int8_row_fc2` h3_gpu.h:387) — these bound *which* rows a
kernel touches (reduced-token execution) but do not chunk the base per-sequence buffers
(INFERENCE).

---

## 7. Resume / checkpoint support

**No save-latents-and-continue mechanism.** Grep `resume|checkpoint|save_latent|load_latent|
restore` over h3.c/main.c/h3_cli.c/h3_terminal.c/h3_video_vae.c/h3_dit.c returns only:
- `dit_dump_resume` / dump-chain helpers — debug tap plumbing that *pauses the GPU chain to dump
  intermediates* and reopens it (h3_dit.c:3113-3118, dump system h3_dit.c:2459-2751 with
  `H3_DUMP_DIR/H3_DUMP_STEPS/H3_DUMP_ALL` gating; `statvfs` free-space check h3_dit.c:2592) —
  not user-facing resume.
- `H3_INIT_VIDEO_BIN` — an f32-latent **input injection** hook (raw f32 [C*T*H*W] replaces the
  video noise init, h3.c:1675-1683), i.e. start-from-latent exists for debug/AB work but there is no CLI
  "resume from step N with saved latents" nor latents-to-disk writer on normal completion
  (INFERENCE: absence of any save path in the denoise/mux region h3.c:1658-1851).
- CLI/terminal have no resume subcommand (h3_cli.c command list h3_cli.c:150-170 region).

Consequence for tela porting: tela-style resumable runs need a new latents+schedule-state
serializer (state = video/audio latents, step index, sigmas, reuse-schedule position, RNG if any
— all CPU-side floats today, trivially serializable; INFERENCE from CPU-side latents §5.4).

---

## 8. What a 2/4/6/8 GB whole-pipeline ladder needs that h3.c lacks (per stage)

Working-set target includes TE + DiT + VAE activations, not just weights (task framing).

**TE (text encoder):** loads BF16 via the shared weights API (`h3_weight_load_bf16`
h3_text_encoder.c:111,119), so it *inherits* the comfy-int8 materialize path and the GGUF
widen-fallback for free (h3_weights.c:16-49,509-575), and has an internal deferred lane loader
that overlaps weight reads with layer compute (lane machinery h3_text_encoder.c:215-325) — but
everything materializes to **resident BF16, re-read per generate call, freed in-call**
(h3_text_encoder.c:517,539,786,807), with no stream-slot tier and no cross-call cache. For a
≤8 GB tier the TE peak (full-precision-equivalent resident + lane temps) likely exceeds budget
(INFERENCE: TE tensor sizes not auditable from code alone); ladder needs TE slot-streaming on
the DiT pattern or a resident-quant TE (int8 tensor-core GEMMs already exist to feed).

**DiT:** has the two halves but not combined: streamed-BF16 (1.47 GiB slots; needs ~+AdaLN/
norms/embeds/activations) or resident-int8 (~18 GiB class, still >8 GB). Ladder needs:
(1) **quantized streaming** — stream IQ1_S/int8 *packed* slots (slot bytes drop 735 MiB→~72 MiB
IQ1_S, computed §4) and feed fused dequant-GEMM; today `ssd_streaming` hard-disables all int8
modes (h3_dit.c:2095-2103) and IQ1_S wiring has per-call host round-trips (h3_dit.c:2859-2894);
(2) **prefetch depth >1 / pinned hot ring** (1-block-ahead only, h3_dit.c:3485-3502; join
barrier 3520-3536); (3) **activation working-set cap** — full-sequence activation buffers
(h3_dit.c:1790-1815) with no chunked-attention alternative; at ≤8 GB the qkv/attention buffers
must tile or spill per chunk of tokens (nearest existing: token_reduction §6, row_map reduced
execution h3_gpu.h:129-161,415-441); (4) TE+DiT+VAE **never co-cache with a budget arbiter** — mode selection is
ad-hoc flags per stage, no unified memory budget (INFERENCE: no budget/policy module found).

**VAE decode:** streamed per-block exists (§6) but in **FP32 weights** — all loads route
`f1/f2 → h3_weight_load_f32` (FACT: h3_video_vae.c:125-141,169-197), ~9 GiB re-read per full
decode and ~256 MiB resident per block (9 GiB/36 blocks; INFERENCE arithmetic) = 2× the BF16
tier's bytes; needs BF16/int8 VAE weights (comfy int8 files pattern-wise exist; the VAE loader
has no quant branch — INFERENCE from grep: h3_video_vae.c never calls `h3_weight_load_i8`) and
comfy; VAE loader has no quant branch — INFERENCE from grep: h3_video_vae.c never calls
h3_weight_load_i8) and **host-side RGB streaming**: today the chunked path accumulates full
float RGB + per-chunk tile copies in RAM (h3_video_vae.c:1096-1169) instead of pipeling chunk
RGB straight into the ffmpeg pipe that already exists (h3_ffmpeg.c:524-535 takes image pipe on
stdin — wiring is one refactor away; INFERENCE). Tile halo/blend logic is reusable as-is for a
ladder.

**Audio stage:** small; per-call resident F32 is probably ladder-safe (INFERENCE from tensor
counts h3_audio_vae.c:682,1296 region); no gap other than it is not counted in any budget.

**ffmpeg stage:** already pipe-streamed, no gap (h3_ffmpeg.c:84-535).

**Cross-cutting:** no unified low-memory tier switch: today a tier is hand-assembled from
`--ssd-streaming`, `--dit-layers`, `--denoise-reuse`, core-reuse, token_reduction, comfy-int8
checkpoints, H3_NATIVE_INT8/H3_GGUF_MODEL env, and VAE tile auto-sizing
(h3_video_vae.c:236) — none of these know about each other's memory footprint, and the two
mutually-exclusive families (streaming vs int8, §1) cannot currently stack, which is precisely
what a tela port would fix.

---

## 9. Machine-checkable gap table (tela mechanism → h3.c status → gap)

| tela mechanism concept | h3.c status | gap (one-liner, nearest existing code) |
|---|---|---|
| Buffer pool / arena for GPU tensors | **absent** | every tensor is its own Shared MTLBuffer, no allocator layer (h3_gpu.m:564-565); DiT "arena" is buffer aliasing only (h3_dit.c:1840-1843) |
| Pinned prefetch ring (multi-stage async prefetch, pinned hot weights) | **partial** | depth-1 single-thread prefetch, 2 ping-pong slots, join barrier per block, no pinning/priority (h3_dit.c:3485-3502, 3520-3536; F_NOCACHE bypass h3_gpu.m:773-777) |
| Fused INT4-class dequant GEMM (fast tensor-core) | **partial** | fused IQ1_S kernel exists but wired with GPU→CPU→GPU round-trip + waitUntilCompleted per call (h3_dit.c:2859-2894; h3_gguf_metal.m:21-23); fast fused path exists only at INT8 (h3_gpu.h:318-387, h3_shaders.metal:2420-2958); registry has no Q4/Q8 fused kernel (h3_gguf_metal.m:53-66) |
| Per-layer stream from SSD | **present (BF16 DiT), partial (VAE), absent (TE/audio)** | DiT: 2-slot streamed matmuls (h3_dit.c:113-117,956-1016,3463-3523); VAE one-shot streams FP32 blocks (h3_video_vae.c:458-516,169-197); TE re-reads resident per call (h3_text_encoder.c:517,539); int8+streaming mutually exclusive (h3_dit.c:2095-2103) |
| MultiDiffusion windowing (sliding latent window, ensemble denoise) | **absent** | DiT denoises whole sequence per step; only token_reduction pool (h3_dit.c:661-697,3444-3458); VAE tiling exists but decode-side only (h3_video_vae.c:28-30,533-557,761) |
| DWD / decoder-free pixel-out (skip VAE decode) | **absent** | pipeline always runs a video VAE decode before mux (h3.c:1738-1751); no latent→pixel shortcut or DiT-side unpatch-to-RGB path exists (patch/inverse-patch only h3_dit.c:1793-1805) |
| Low-VRAM config ladder (per-tier whole-pipeline profiles) | **absent** (primitives partial) | knobs exist per-stage but no tier preset/budget arbiter, and streaming×int8 cannot stack (h3.c:649-653; h3_dit.c:2095-2103; tile auto-size only h3_video_vae.c:666-690) |
| mmap/zero-copy GPU weight residency (page-reclaimable) | **partial** | GGUF IQ1_S mmap+newBufferWithBytesNoCopy works (h3_gguf_metal.m:8-13,70-84); safetensors path is open+pread copy-only, no mmap anywhere in *.c (h3_safetensors.c:507-535; zero mmap hits in C loader) |
| Activation working-set control (chunked attention/latents) | **partial** | fixed full-sequence buffers preallocated (h3_dit.c:1790-1815); mitigation = aliasing (§3), token pool (§6), row_map reduced-row execution (h3_gpu.h:129-161,415-441); no per-chunk attention window |
| Latent checkpoint save/restore (resume runs) | **absent** | debug dumps + `H3_INIT_VIDEO_BIN` input injection only (h3_dit.c:2459-2751,3113-3118); no save-on-exit or resume-CLI writer anywhere (grep empty in h3.c/main.c/h3_cli.c) |

Verification note: every file:line above was produced by grep/sed against the working tree in
this session; arithmetic rows (735 MiB/block, 35.9 GiB, 3.5 GiB IQ1_S, 1.47 GiB slots) derive
from the tensor shapes at h3_dit.c:946-949 (385,351,680 elements/block) and are labeled
INFERENCE where not printed by the code itself. The ~50 s/step SSD baseline is the parent-task
measurement, not re-measured here (no GPU runs performed in this audit).
