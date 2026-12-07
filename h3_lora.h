#ifndef H3_LORA_H
#define H3_LORA_H

#include "h3_gpu.h"

#include <stddef.h>
#include <stdint.h>

/* Runtime LoRA fold for the Pika H3 Flex adapter (R52).
 *
 * The adapter is a standard pair-per-target low-rank delta in the Comfy
 * layout: `diffusion_model.<engine weight name>.lora_A.weight` (rank x cols)
 * and `.lora_B.weight` (rows x rank), alpha == rank so the fold scale is
 * exactly the requested strength.  Folding happens once, at weight-load
 * time, into the BF16 copy of each target linear; every downstream
 * int8 requantizer then sees the folded weight, so the W8A8 fast paths and
 * the R41 qkv layout remain untouched. */
typedef struct h3_lora h3_lora;

h3_lora *h3_lora_open(const char *path, char *error, size_t error_size);
void h3_lora_free(h3_lora *lora);

size_t h3_lora_targets(const h3_lora *lora);
int h3_lora_has(const h3_lora *lora, const char *weight_name);
/* Header-only eligibility for the bounded compact full-adapter path. */
int h3_lora_packed_shape(const h3_lora *lora, const char *weight_name,
                        uint64_t rows, uint64_t cols);

/* Add strength * B @ A into a BF16 GPU tensor holding `rows` x `cols`
 * values of the engine weight `weight_name`.  No-op (returns 1) when the
 * adapter has no delta for that weight. */
int h3_lora_apply(const h3_lora *lora, h3_gpu *gpu, h3_gpu_tensor *weight,
                  const char *weight_name, uint64_t rows, uint64_t cols,
                  char *error, size_t error_size);

/* Pilot: one low-rank projection correction, without materializing B*A
 * or expanding any packed base weights. The F32 base activation is read-only. */
int h3_lora_add_activation_bf16(const h3_lora *lora, const char *weight_name,
        const float *x, const float *base, uint16_t *out, size_t tokens,
        uint64_t rows, uint64_t cols, char *error, size_t error_size);

/* One staged A/B pair, owned by a single projection invocation. */
typedef struct h3_lora_projection h3_lora_projection;
h3_lora_projection *h3_lora_projection_open(const h3_lora *lora,
        const char *weight_name, uint64_t rows, uint64_t cols,
        char *error, size_t error_size);
int h3_lora_projection_apply(h3_lora_projection *p, const char *weight_name,
        const float *x, const float *base, uint16_t *out, size_t tokens,
        char *error, size_t error_size);
void h3_lora_projection_free(h3_lora_projection *p);

#endif
