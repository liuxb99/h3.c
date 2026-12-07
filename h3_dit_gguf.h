/* h3_dit_gguf.h — R5b: GGUF weight loading wired into the h3.c engine.
 *
 * Opt-in only.  Nothing here runs unless the caller (engine hook under
 * H3_GGUF_MODEL, or a tool) opens a binding explicitly; the default
 * h3c-built weight path (h3_weight_store + ConvRot int8/bf16) is untouched.
 *
 * Type dispatcher (scan-time, per tensor, against the engine weight
 * registry derived from h3_dit.c load names and the FL2VA GGUF layout):
 *
 *   iq1_s (19)   -> IQ1S_METAL: resident Metal matmul weights, bound with
 *                   zero copies via h3_gguf_metal_weight_bind (R4 kernel
 *                   h3_mm_gguf_iq1_s_f32); enforced at dispatch.
 *   bf16  (30)   -> BF16_UPLOAD: payload byte order is already the engine
 *                   (rows=out x cols=in) row-major layout; upload as-is.
 *   f16   (1)    -> ADALN_TABLE: FL2VA adaln_proj.linear basis weights;
 *                   per-step rows are folded on CPU from adaln_t_table
 *                   coefficients (R5a contract) into bf16 tables.
 *   f32   (0)    -> F32_UPLOAD for patch/final projections; adaln_t_table
 *                   and rope.inv_freq are metadata (META_*).
 *   any other ggml type, or a name outside the registry -> explicit error
 *                   naming tensor name + type id + type name.
 *
 * GGUF tensor dims are GGUF order (dims[0]=input/k); engine order is
 * (rows=out x cols=in), which equals the GGUF *payload* row order, so no
 * payload transposes are needed anywhere.
 */
#ifndef H3_DIT_GGUF_H
#define H3_DIT_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "h3_gguf.h"
#include "h3_gguf_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct h3_dit_gguf h3_dit_gguf;

typedef enum {
    H3_GGUF_DISP_IQ1S_METAL = 0,  /* resident quant matmul via h3_gguf_metal */
    H3_GGUF_DISP_BF16_UPLOAD,     /* 1:1 payload into engine bf16 slots */
    H3_GGUF_DISP_F32_UPLOAD,      /* 1:1 payload into engine f32 slots */
    H3_GGUF_DISP_ADALN_TABLE,     /* f16 basis -> per-step adaln rows (CPU fold) */
    H3_GGUF_DISP_META_TTABLE,     /* adaln_t_table coefficient basis */
    H3_GGUF_DISP_META_ROPE,       /* rope.inv_freq (shape-validated only) */
    H3_GGUF_DISP_COUNT
} h3_dit_gguf_disposition;

typedef struct {
    const char *gguf_name;        /* full key, e.g. model.diffusion_model.* */
    const char *engine_name;      /* same minus the model.diffusion_model. prefix */
    uint32_t ggml_type;
    const char *type_name;
    uint64_t rows;                /* engine order: out */
    uint64_t cols;                /* engine order: in (1 for vectors) */
    h3_dit_gguf_disposition disp;
} h3_dit_gguf_entry;

/* CPU phase (no GPU): open the GGUF, map every tensor into the engine
   weight registry, run the type dispatcher and validate geometry.
   Any unmapped name or unregistered type fails with a message naming the
   tensor, its type id and type name.  Returns NULL on failure. */
h3_dit_gguf *h3_dit_gguf_scan(const char *gguf_path,
                              char *error, size_t error_size);

/* R10-iter TE adapter: open a text-encoder GGUF (llama-style tensor
   names) with the names registered as-is.  Rows/cols already in engine
   order (out x in); see h3_dit_gguf.c for the byte-order rationale.
   Expand/bind APIs below then behave the same as on a DiT binding. */
h3_dit_gguf *h3_dit_gguf_scan_te(const char *gguf_path, char *error,
                                 size_t error_size);

/* LoRA row order is supported only when binding does no QKV row gather. */
int h3_dit_gguf_identity_qkv(const h3_dit_gguf *g);
size_t h3_dit_gguf_entry_count(const h3_dit_gguf *g);
const h3_dit_gguf_entry *h3_dit_gguf_entry_at(const h3_dit_gguf *g,
                                              size_t index);
const h3_dit_gguf_entry *h3_dit_gguf_find(const h3_dit_gguf *g,
                                          const char *engine_name);
/* R51 mixed-type routing: 1 iff this engine weight is stored as IQ1_S in the
 * bound GGUF and must run through the packed Metal kernel; F16/BF16-stored
 * tensors widened through the weight store and use the normal linear. */
int h3_dit_gguf_stage_is_metal(const h3_dit_gguf *g, const char *engine_name);
size_t h3_dit_gguf_disposition_count(const h3_dit_gguf *g,
                                     h3_dit_gguf_disposition disp);
uint64_t h3_dit_gguf_disposition_bytes(const h3_dit_gguf *g,
                                       h3_dit_gguf_disposition disp);

/* Metal phase: bind every IQ1S_METAL tensor through
   h3_gguf_metal_weight_bind (zero-copy onto the file mmap).  Requires the
   R4 kernel registry to carry type 19; fails naming the type if not. */
int h3_dit_gguf_bind_iq1s_metal(h3_dit_gguf *g, h3_gguf_metal_ctx *metal,
                                char *error, size_t error_size);
const h3_gguf_metal_weight *h3_dit_gguf_metal_weight(const h3_dit_gguf *g,
                                                     const char *engine_name);

/* Host access: expand tensor `engine_name` to f32 in engine order
   (rows x cols).  iq1_s goes through the bit-exact R3 CPU reference
   (h3_gguf_iq1s_dequant_blocks_ref); f16/bf16/f32 widen element-wise. */
int h3_dit_gguf_expand_f32(const h3_dit_gguf *g, const char *engine_name,
                           float *dst, size_t dst_capacity_floats,
                           char *error, size_t error_size);

/* R5a adaln fold: one schedule row at time t -> bf16 (RNE) engine-order
   rows for block `block` (0..49, or 50 = final_layer).  Row j =
   bf16( sum_c lerp(adaln_t_table, t)[c] * W[j][c] + bias[j] ), curve per
   hpp:1076-1082 mirror (idx=min(floor(clamp(t,0,1)*1024),1023), frac). */
int h3_dit_gguf_adaln_fold_row(const h3_dit_gguf *g, uint32_t block,
                               float t, uint16_t *bf16_out, size_t cap,
                               char *error, size_t error_size);

void h3_dit_gguf_free(h3_dit_gguf *g);

#ifdef __cplusplus
}
#endif

/* Engine interleaved qkv row -> grouped file row (q|k|v), per-head period-3
   interleave.  Identical map to h3_dit.c mainline (h3_dit.c:458-461):
   src = ((r/128 % 3) * hpc + (r/128) / 3) * 128 + r % 128, hpc = rows/384.
   Exported for the wiring unit test (R6). */
static inline uint64_t h3_qkv_interleaved_src_row(uint64_t row,
                                                  uint64_t rows) {
    const uint64_t hpc = rows / 384u, head = row / 128u, lane = row % 128u;
    return ((head % 3u) * hpc + head / 3u) * 128u + lane;
}

#endif /* H3_DIT_GGUF_H */
