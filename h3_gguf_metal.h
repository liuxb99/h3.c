/* h3_gguf_metal.h — type-driven GGUF quant matmul backend for the h3.c
 * Metal path (R4).
 *
 * Architecture mirrors stable-diffusion.cpp's ggml-metal mul_mv dispatch
 * (per-type pipeline selection in ggml-metal-device.m @ e239e4b): kernel
 * choice is driven by each tensor's GGUF type metadata through a
 * type -> kernel/pipeline table, never by model-specific constants.  IQ1_S
 * (ggml type 19, sd.cpp fork enum) is the fused-quant kernel; f32/f16/q8_0
 * occupy a correctness-oracle slot (host-expanded fp32 per call, temp freed
 * immediately — NOT resident quant GPU memory, not a perf path).  Every
 * other type (iq1_m/q2_k/bf16/...) is unregistered: dispatch fails with an
 * explicit error naming the type id, ggml type name and tensor name —
 * never silent fallback, never garbage.
 *
 * Mixed-quant models dispatch naturally: each linear layer binds and runs
 * with its own tensor's type.  Weights stay in their packed quant layout;
 * GPU buffers reference the GGUF data region zero-copy via read-only mmap
 * + newBufferWithBytesNoCopy (no whole-file or whole-layer BF16 expansion
 * anywhere in this path).
 *
 * This backend is a *second*, coexisting quant backend next to the engine's
 * ConvRot int8 path (h3_weights.c / h3_dit_mm_bf16 in h3_mps_encode.c);
 * neither is modified here.
 *
 * Threading: single-threaded use per ctx (engine worker pattern).
 */
#ifndef H3_GGUF_METAL_H
#define H3_GGUF_METAL_H

#include <stddef.h>
#include <stdint.h>

#include "h3_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct h3_gguf_metal_ctx h3_gguf_metal_ctx;
typedef struct h3_gguf_metal_weight h3_gguf_metal_weight;

/* Loads (and runtime-compiles) the quant kernel Metal source
   (h3_shaders_iq1s.metal) once and creates the Metal device/queue.
   Returns NULL with `error` filled on failure. */
h3_gguf_metal_ctx *h3_gguf_metal_ctx_create(const char *shaders_source_path,
                                            char *error, size_t error_size);
void h3_gguf_metal_ctx_destroy(h3_gguf_metal_ctx *ctx);

/* Binds tensor `tensor`'s raw quant block region into a GPU buffer without
   copying (references the GGUF file's data region through a read-only mmap
   held by ctx; multiple tensors share one mapping per file).  Geometry is
   taken from the GGUF tensor table (dims in GGUF order: dims[0] = input/k,
   dims[1] = output/n).  Does not require the tensor's type to have a kernel
   yet — kernel availability is enforced at dispatch. */
const h3_gguf_metal_weight *h3_gguf_metal_weight_bind(
    h3_gguf_metal_ctx *ctx, const h3_gguf_file *store,
    const h3_gguf_tensor *tensor, char *error, size_t error_size);

/* Copy-bind variant (R6, ported pattern from JunzoKamahara/H3cApp
   h3.c split-QKV handling, commit 70057ef): bind from a caller-supplied
   in-memory payload of exactly tensor->nbytes bytes.  The GPU buffer is
   created with a full copy (newBufferWithBytes), so `payload` may be
   freed immediately after the call returns — no mmap region is registered.
   Used where the file's row order differs from engine order (GGUF qkv
   stored grouped q|k|v vs engine per-head interleaved): the caller
   gathers rows in engine order and binds the permuted buffer.  Geometry
   validation is identical to h3_gguf_metal_weight_bind. */
const h3_gguf_metal_weight *h3_gguf_metal_weight_bind_copy(
    h3_gguf_metal_ctx *ctx, const h3_gguf_tensor *tensor,
    const void *payload, char *error, size_t error_size);

/* Borrow transient shared F32 input storage for a single synchronous stage.
 * Commit via h3_dit_mm_gguf with the exact returned pointer and size, then
 * release after any CPU reader. No second upload or retained high-water cache. */
float *h3_gguf_metal_stage_input(h3_gguf_metal_ctx *ctx, size_t elements);
float *h3_gguf_metal_retarget_stage_input(h3_gguf_metal_ctx *ctx, size_t elements);
void h3_gguf_metal_release_stage_input(h3_gguf_metal_ctx *ctx);

/* The dispatcher: picks {kernel, pipeline} from the bound tensor's GGUF
   type metadata (h3_gguf_kernel_lookup), validates kernel-specific
   geometry, then computes dst[tokens][n] (token-major f32) = act @ Wᵀ.
   `activations` is host f32 memory, k floats per token row.  `dst` may be
   NULL (GPU-only: output stays device-side, readable via
   h3_gguf_metal_last_output); non-NULL dst must hold tokens*n floats.
   An unknown or unimplemented type fails with a message naming type id,
   type name and tensor name. */
int h3_dit_mm_gguf(h3_gguf_metal_ctx *ctx,
                   const h3_gguf_metal_weight *weight,
                   const float *activations, int tokens,
                   float *dst, char *error, size_t error_size);

/* Device-side pointer of the last h3_dit_mm_gguf output
   (tokens x n f32, valid until the next call; engine fast path to avoid
   copy-back).  NULL if no dispatch has run. */
/* Command and device times for the most recent opt-in measured dispatch. */
typedef struct {
    double setup_s, wait_s, device_s;
    int device_valid;
} h3_gguf_metal_dispatch_time;
h3_gguf_metal_dispatch_time h3_gguf_metal_last_dispatch_time(const h3_gguf_metal_ctx *ctx);

/* On a successful dispatch, borrow its F32 result. Consume it before
   the next dispatch or destruction; a mapped graph slot may be reused. */
const float *h3_gguf_metal_last_output(const h3_gguf_metal_ctx *ctx);

/* Cumulative GPU bytes bound so far (packed quant payloads only) and the
   number of bound weights — used for the residency accounting. */
double h3_gguf_metal_weight_bytes(const h3_gguf_metal_ctx *ctx);
size_t h3_gguf_metal_weight_count(const h3_gguf_metal_ctx *ctx);

/* Registry introspection (tests): returns the kernel name registered for
   a ggml type id, or NULL when no kernel is implemented for it. */
const char *h3_gguf_kernel_lookup(uint32_t ggml_type);

/* Kernel names exported by h3_shaders_iq1s.metal (registry values). */
#define H3_GGUF_KERNEL_IQ1S   "h3_mm_gguf_iq1_s_f32"
#define H3_GGUF_KERNEL_Q4K    "h3_mm_gguf_q4_k_f32"
#define H3_GGUF_KERNEL_ORACLE "h3_mm_f32_f32_oracle"

#ifdef __cplusplus
}
#endif

#endif  /* H3_GGUF_METAL_H */
