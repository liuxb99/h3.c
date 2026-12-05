#ifndef H3_GPU_CPU_H
#define H3_GPU_CPU_H
/* MI-03: honest CPU-only execution path.  h3_gpu_dispatch.c routes every
 * public h3_gpu_* call to either the Metal backend (h3_gpu_metal_*) or this
 * pure-C CPU core by reading the magic tag stored in the first word of the
 * opaque handle/tensor.  With H3_CPU=1 (or h3 --cpu) no Metal device, queue,
 * buffer or kernel is ever touched: Metal allocations are structurally zero,
 * not merely unmeasured.
 *
 * Numerics mirror h3_shaders.metal operation-for-operation (same expressions
 * and rounding boundaries): bf16 storage with F32 accumulation and round-
 * to-nearest-even at each operation edge, the same rsqrt/softmax/rope/
 * swiglu/geglu/snake formulas, the same head-major rope-pair layout. */
#include <stddef.h>
#include <stdint.h>
#include "h3_gpu.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Reads H3_CPU once, memoized: "1" selects the CPU core process-wide. */
int h3_cpu_mode(void);
/* Worker count for elementwise kernels: H3_CPU_THREADS, default 4. */
int h3_cpu_threads(void);

#define H3_CPU_GPU_MAGIC    0x4843504755ULL /* 'HCPGU' */
#define H3_CPU_TENSOR_MAGIC 0x4843505453ULL /* 'HCPTS' */

h3_gpu *h3_gpu_cpu_create(char *error, size_t error_size);

/* Same-argument CPU implementations; the dispatcher forwards here when the
 * handle carries the CPU magic.  Names: h3_gpu_cpu_<public suffix>. */
h3_gpu_tensor *h3_gpu_cpu_tensor_new_f32(h3_gpu *g, size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_new_bf16(h3_gpu *g, size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_new_i8(h3_gpu *g, size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_from_f32(h3_gpu *g, const float *values,
                                          size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_from_bf16(h3_gpu *g, const uint16_t *values,
                                           size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_from_u32(h3_gpu *g, const uint32_t *values,
                                          size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_from_i8(h3_gpu *g, const int8_t *values,
                                         size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_load_bf16(h3_gpu *g, const char *path,
                                           uint64_t file_offset,
                                           size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_load_i8(h3_gpu *g, const char *path,
                                         uint64_t file_offset,
                                         size_t elements);
h3_gpu_tensor *h3_gpu_cpu_tensor_load_f32(h3_gpu *g, const char *path,
                                          uint64_t file_offset,
                                          size_t elements);
int h3_gpu_cpu_tensor_read_file_bf16(h3_gpu_tensor *t, const char *path,
                                     uint64_t file_offset, size_t elements,
                                     char *error, size_t error_size);
int h3_gpu_cpu_tensor_stream_file_bf16(h3_gpu_tensor *t, const char *path,
                                       uint64_t file_offset, size_t elements,
                                       char *error, size_t error_size);
const unsigned char *h3_gpu_cpu_tensor_bytes(h3_gpu_tensor *t, size_t *length);
int h3_gpu_cpu_silu_mul_bf16(h3_gpu *g, h3_gpu_tensor *output,
                             const h3_gpu_tensor *gate,
                             const h3_gpu_tensor *up, uint32_t elements);
int h3_gpu_cpu_sol_sdpa_bf16(h3_gpu *g, h3_gpu_tensor *output,
                             const h3_gpu_tensor *query,
                             const h3_gpu_tensor *key,
                             const h3_gpu_tensor *value, uint32_t sequence,
                             uint32_t heads, uint32_t head_dim, float scale,
                             uint32_t block, uint32_t video_start,
                             uint32_t video_stop, float tau,
                             h3_gpu_tensor *pooled, h3_gpu_tensor *scores,
                             h3_gpu_tensor *thresholds,
                             h3_gpu_tensor *sel_offsets,
                             h3_gpu_tensor *sel_indices);

#ifdef __cplusplus
}
#endif
#endif /* H3_GPU_CPU_H */
