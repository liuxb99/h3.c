/* h3_te_gguf: GGUF text-encoder weight path for h3.c.

   Maps the b13005 convert_hf_to_gguf TE tensor names (blk.N.attn_q.weight,
   token_embd.weight, ...) onto the engine's HF-dialect TE names and serves
   bf16 tensors dequantized chunk-at-a-time from an mmap of the file: nothing
   outside the engine's per-layer working set is ever expanded into RAM.

   Shape convention: GGUF dims[0] is the fastest-varying (input) dimension,
   so the logical (rows, cols) the engine expects are (dims[1], dims[0]).

   Memory contract (R06 user order 2026-12-06): the file is mapped read-only
   with MADV_RANDOM; fill paths read one 16k-element chunk, dequantize into a
   small scratch buffer, and write straight into the destination Metal buffer.
   Peak resident bytes are chunk-sized, not model-sized. */

#ifndef H3_TE_GGUF_H
#define H3_TE_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "h3_gpu.h"

typedef struct h3_te_gguf h3_te_gguf;

/* Registry entry, keyed by the engine-side HF-dialect name. */
typedef struct {
    char engine_name[96];       /* e.g. model.language_model.layers.0.self_attn.q_proj.weight */
    const char *gguf_name;      /* points into the container's name table */
    const char *type_name;      /* traits name, e.g. "q4_k" */
    uint32_t ggml_type;         /* sd.cpp fork ggml_type enum value */
    uint64_t rows;              /* engine order (GGUF dims[1]) */
    uint64_t cols;              /* engine order (GGUF dims[0]); 1 for vectors */
    uint64_t payload_bytes;     /* bytes actually read when fully expanded */
    uint64_t reserved;
} h3_te_gguf_entry;

/* Open + validate the whole TE contract up front: every GGUF tensor must map
   to an engine TE name with matching rank/shape, vector norms must be f32/
   f16/bf16, and the 705 weights the engine consumes (embed + 64 x 11 after
   the 50->64 extension of 2026-12-06) must all be present.
   Opens the file mmap (no weight bytes touched yet). */
h3_te_gguf *h3_te_gguf_open(const char *path, char *error, size_t error_size);
void h3_te_gguf_close(h3_te_gguf *gguf);

/* Process-wide routing: attach_path opens, validates, and makes the binding
   serve h3_weights_load() for bf16 tensors it has, and h3_text_encoder
   weight loads for mapped names.  The binding outlives engine runs; detach
   closes the mmap.  NULL-safe. */
int h3_te_gguf_attach_path(const char *path, char *error, size_t error_size);
const h3_te_gguf *h3_te_gguf_current(void);
void h3_te_gguf_detach(void);

const h3_te_gguf_entry *h3_te_gguf_find(const h3_te_gguf *gguf,
                                        const char *engine_name);
size_t h3_te_gguf_entry_count(const h3_te_gguf *gguf);
const h3_te_gguf_entry *h3_te_gguf_entry_at(const h3_te_gguf *gguf,
                                            size_t index);
uint32_t h3_te_gguf_type_count(const h3_te_gguf *gguf, uint32_t ggml_type);
int h3_te_gguf_layer_count(const h3_te_gguf *gguf);

/* Allocate an h3 bf16 Metal tensor shaped (shape[0], shape[1]) for ndim 2, or
   (shape[0]) for ndim 1, and fill it from the GGUF payload. */
h3_gpu_tensor *h3_te_gguf_materialize_bf16(const h3_te_gguf *gguf,
                                           h3_gpu *gpu,
                                           const char *engine_name, int ndim,
                                           const uint64_t *shape, char *error,
                                           size_t error_size);
/* Fill an already-allocated bf16 destination of matching element count. */
int h3_te_gguf_fill_bf16(const h3_te_gguf *gguf, const char *engine_name,
                         h3_gpu_tensor *destination, char *error,
                         size_t error_size);

/* Cheap "does this binding own the answer" probe (name + exact shape). */
int h3_te_gguf_has(const h3_te_gguf *gguf, const char *engine_name, int ndim,
                   const uint64_t *shape);

/* Chunked materialize with silent-miss semantics for the store fallback:
   returns NULL with error[0] == 0 when the name is unmapped or no binding
   is attached (caller falls through to its next answer); a hard shape or
   file fault sets error. */
h3_gpu_tensor *h3_te_gguf_try_materialize_bf16(const h3_te_gguf *gguf,
                                               h3_gpu *gpu,
                                               const char *engine_name,
                                               int ndim, const uint64_t *shape,
                                               char *error, size_t error_size);

/* Audit primitive: dequantize rows [row0, row0+nrows) into host float32
   (row-major engine order; row count = engine rows = output dim). */
int h3_te_gguf_expand_rows_f32(const h3_te_gguf *g, const char *engine_name,
                                size_t row0, size_t nrows, float *out,
                                size_t out_floats, char *error,
                                size_t error_size);

#endif /* H3_TE_GGUF_H */
