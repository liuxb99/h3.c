# R5b — GGUF weights wired into the engine (opt-in), CPU block-0 forward vs sd.cpp oracle

Date: 2026-11-29 · Repo: h3c @ branch `feat/mac-pika-flex`
GGUF (read-only): `/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf` (532 tensors, all `model.diffusion_model.*`, n_kv=0)

## A. Engine weight-loading path today + GGUF seam

Default path (unchanged): `main.c` → `h3_model_dir()` → `h3_dit.c::load_dit(weight_directory)`
→ `h3_weights.c::h3_weight_store_open("<dir>/FL2VA/transformer")` (h3c-built safetensors store,
name-indexed, `h3_weight_find(name)`) → per-tensor upload into Metal bf16/int8 buffers via the
LOAD/LOAD2 name table (`h3_dit.c` ~line 800-830) and `h3_mps_*.c`/`h3_gpu.c` uploads. ConvRot
int8/bf16 dequant stays a build-time property of the h3c-built store.

Seam: everything forward needs is `store -> name -> bytes/rows/cols -> type`. A GGUF file
(`h3_gguf.c`, R2 reader; tensor table = name + ggml type + n-dim + offsets, mmap'd payload)
satisfies the same contract. R4 landed `h3_gguf_metal.h` resident IQ1_S kernel +
`h3_gguf_metal.c` upload/dispatch (`h3_dit_mm_gguf`), so R5b only wires binding + policy.

Wiring design (implemented this round, new files `h3_dit_gguf.{c,h}`):

1. `h3_dit_gguf_scan(path)` — open GGUF via `h3_gguf_open`, strip the
   `model.diffusion_model.` prefix, match every tensor against the engine registry
   (24 block suffixes × {50 DiT + 2 token-refiner} + flat entries) with exact
   rows/cols/type checks against the engine's own LOAD2 geometry; unregistered tensor
   → `UNREGISTERED` disposition.
2. Type dispatcher: each registry entry declares its disposition —
   `IQ1S_METAL` (resident via `h3_gguf_metal`), `BF16_UPLOAD`/`F32_UPLOAD`
   (widen/copy; forward upload = R5c), `ADALN_TABLE` (f16 rows kept in the mmap, read
   by `h3_dit_schedule_block` unchanged — R5a proved row order matches the engine's
   `[m*24+s]` indexing, no de-interleave), `META_TTABLE`/`META_ROPE` (metadata copy).
   Unknown ggml type → hard, named error (negative test covers it).
3. `h3_dit_gguf_bind_iq1s_metal(gg, metal_ctx)` — uploads all 208 IQ1_S tensors through
   the R4 resident path and records a `h3_gguf_metal_weight*` per name so
   `h3_dit_mm_gguf` can dispatch them.
4. `h3_dit_gguf_expand_f32` / `h3_dit_gguf_iq1s_row_f32` — CPU bit-exact dequant
   (links `scripts/iq1s_cpu_ref.c` as a lib object, name-renamed main-free) for the
   CPU acceptance harness and any future CPU forward.
5. Engine hook (opt-in): `h3_dit.c::load_dit` checks `H3_GGUF_MODEL`; unset ⇒ default
   path byte-for-byte unchanged. Set ⇒ scan+bind must succeed or load fails hard
   (forward *routing* onto GGUF bindings = R5c; this round the engine only proves the
   bindings come up inside the real loader). `h3_dit_free` tears the binding down.

## C. CPU acceptance semantics

- Engine side = `h3_dit_gguf_expand_f32` (bit-exact IQ1_S grid reference) × bf16-rounded
  activations, sequential f32 FMA (the h3_metal accumulation contract), bf16-rounded stage
  outputs chained; fc1 → swiglu mirror (gate first half / up second half) → fc2.
- Oracle side = sd.cpp pinned fork (`~/tools/stable-diffusion.cpp`, ggml backend libs) CPU
  `mul_mat` on the *native* GGUF tensors with the same activations. The GGUF's iq1_s blob
  is already sd.cpp layout (256-elem blocks, 50 B — Comfy-Org quantized with sd.cpp), so
  `GGML_TYPE_IQ1_S (=19 in the pinned fork)` tensors accept the payload bit-for-bit.
  Note an earlier literal `31` (q4_0_4_4 in this fork, type_size 0) was the dead define
  from `scripts/sdcpp_ggml_oracle.cpp`; the fork resolves iq1_s by name to 19.
- Gate: rel_rms ≤ 1e-3 nominal; **5e-3 allowance for accumulation semantics** (per task).
  The ggml iq1_s CPU path re-quantizes activations to q8 blocks and uses blocked int-dot
  partials; R4 3-way evidence already measured the same engine-vs-ggml-CPU gap at
  2.7–6.0e-3 on identical bits. A blocked-256 f32 *control* accumulation run is emitted
  per stage to attribute any residual above 1e-3 to semantics rather than wiring.
- LayerNorm/RMSNorm, RoPE, attention sit *between* the four linears in a real block; the
  acceptance covers the linear chain (matmul wiring). Full block (norm/rope/attn + adaln
  taps) = R5c.

## Files

- new `h3_dit_gguf.h/.c` — registry + dispatcher + bind/expand API
- `h3_dit.c` — opt-in `H3_GGUF_MODEL` hook in `load_dit`/`h3_dit_free` (NULL ⇒ default path untouched)
- `Makefile` — `scripts/iq1s_cpu_ref_lib.o` into `libh3.a`, `h3_dit_gguf_tests`, `h3_r5b_forward`, `h3_r5b_metal_probe` targets with the corrected ggml fork link lines
- `scripts/r5b_block0_forward.cpp`, `scripts/r5b_metal_probe.cpp` — acceptance tools
- evidence dir `docs/evidence/r5b_gguf_engine_wiring_20261128/`

## Final verdict (2026-11-29 05:5x, session-2 wrap)

- Wiring: 532/532 census PASS, rerun this session (h3_dit_gguf_tests rc=0).
- Metal resident forward (04:21 run, log+json self-consistent, re-verified): 208 iq1_s
  bound = 3.91GB resident, 4/4 stages rel_rms 4.22-4.39e-3 <= 5e-3 threshold: PASS.
- Regression: 7 CPU/Metal-light targets rc=0, 8 fixture-missing NOT_TESTED (regression.txt).
  Default path unchanged: h3_dit.c diff is +49 lines, all inside `H3_GGUF_MODEL` opt-in
  hooks in load_dit/h3_dit_free; NULL env -> byte-identical default behavior.
- CPU block-0 forward vs sd.cpp oracle: rerun at dispatch time DENIED by admission gates
  (governor swap-hard 29.2GB > 25GB + wired 46-48% pinned; task gate swap<15GB; concurrent
  Strata df2 bench holding gpu_token). Full run earlier this round (04:26, wall 48.7s):
  rel_rms qkv 4.2e-3 PASS, out_proj 7.3e-3 FAIL, fc1 8.6e-3 FAIL, fc2 9.9e-3 FAIL vs the
  fixed 5e-3 gate; rel_rms_f32_oracle 1.3-1.5e-6 all stages (weight binding bit-correct)
  -> residual confined to ggml iq1_s kernel semantics (blocked partial-sum + q8 activation
  requant vs engine sequential-FMA), final semantics attribution pending the gated rerun.
