#ifndef H3_SPARK_SDPA_H
#define H3_SPARK_SDPA_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Spark R04-B native SDPA dispatch harness.
 *
 * Enabled only when H3_SPARK_SDPA_V2 is set to a non-zero value, so the
 * existing MPSGraph path is untouched when the variable is absent. The
 * implementation is Objective-C++ (h3_spark_sdpa.mm) and is Mac-only; it is
 * never built on the Android host.
 *
 * The opaque `void *` handles are bridged Objective-C objects:
 *   device          id<MTLDevice>
 *   command_buffer  id<MTLCommandBuffer>
 *   query/key/value/output/page_table/block_map  id<MTLBuffer>
 * page_table and block_map may be NULL (dense fallback / no routing).
 *
 * The shader source defaults to "shaders/spark/h3_sdpa_v2.metal" and can be
 * overridden with H3_SPARK_SDPA_V2_SHADER. It is compiled at first use with
 * newLibraryWithSource:, exactly like the engine's own h3_shaders.metal
 * (h3_gpu.m h3_gpu_create).
 */

/* 1 when H3_SPARK_SDPA_V2 is set to a non-zero value. */
int h3_spark_sdpa_v2_enabled(void);

/* Compile the shader for `device` and cache the pipeline. Idempotent.
 * Returns 1 on success, 0 on failure with `error` filled in. */
int h3_spark_sdpa_v2_prepare(void *device, const char *shader_source_path,
                            char *error, size_t error_size);

/* Encode one SDPA dispatch. Returns 1 when the dispatch was encoded, 0 to
 * fall back to MPSGraph (disabled, unprepared, or unsupported shape). */
int h3_spark_sdpa_v2_try(void *device, void *command_buffer,
                        void *query, void *key, void *value, void *output,
                        void *page_table, void *block_map,
                        uint32_t q_len, uint32_t kv_len, uint32_t heads,
                        uint32_t head_dim, float scale,
                        char *error, size_t error_size);

/* Kernel constants shared with shaders/spark/h3_sdpa_v2.metal. */
#define H3_SPARK_BLOCK_Q 32
#define H3_SPARK_PAGE_TOKENS 64
#define H3_SPARK_THREADS 128
#define H3_SPARK_HEAD_DIM 128

#ifdef __cplusplus
}
#endif

#endif
