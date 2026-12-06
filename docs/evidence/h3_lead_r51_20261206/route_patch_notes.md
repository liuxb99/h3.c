# R51 dispatcher+forward routing patch plan (mixed-type GGUF)

h3_dit_gguf.h/c:
1. Expose a predicate: `int h3_dit_gguf_stage_is_metal(const h3_dit_gguf *g,
   const char *engine_name)` — find the entry, return (entry &&
   entry->disp == H3_GGUF_DISP_IQ1S_METAL). (NULL-safe: no gguf → 0.)
2. Dispatcher: for IQ1S-slot tensors whose GGUF type is F16 or BF16, accept
   and set disp = H3_GGUF_DISP_BF16_UPLOAD (geometry checks unchanged).
   The bind loop skips them (bind only collects DISP_IQ1S_METAL), so no
   Metal packed weight is expected for them.

h3_dit.c forward (6 call sites, 2 in run_refiner_block + 4 in the main block):
   if (dit->gguf && h3_dit_gguf_stage_is_metal(dit->gguf, gname))
       dit_gguf_stage(...)   /* packed Metal IQ1_S kernel */
   else
       h3_gpu_linear_bf16(gpu, out, act, weight->X, NULL, rows, in, out)  /* resident bf16 from the store fallback */

The weight->X tensors are already loaded by load_block through the
weight-store GGUF fallback (f16 widen path, golden f16-subnormal fix).

NOTE: the "else" for refiner weights: run_refiner_block's weight->qkv etc
are loaded via load_block with the GGUF fallback — same as main blocks ✓.

run_refiner_block call sites (1125/1151/1164/1172): weight->qkv,
weight->out, weight->fc1, weight->fc2 (text-dim variants).
Main block sites (2978/3124/3185/3191): weight->qkv, weight->out,
weight->fc1, weight->fc2.
