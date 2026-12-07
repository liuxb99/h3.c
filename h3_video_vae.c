#include "h3_video_vae.h"

#include "h3_weights.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    LATENT_CHANNELS = 24,
    CHUNK_LATENT_TIME = 7,
    FIRST_CHUNK_FRAMES = 22,
    FRAME_OFFSET = 3,
    HIDDEN = 2048,
    LAYERS = 36,
    HEADS = 32,
    HEAD_DIM = 64,
    INNER = HEADS * HEAD_DIM,
    FFN = 8192,
    REGISTERS = 4,
    SUFFIX = 5,
    ROPE_HALF = 24,
    OUTPUT_PATCH = 3 * 4 * 16 * 16,
    SPATIAL_RATIO = 16,
    TILE_PIXELS = 256,
    TILE_OVERLAP_MIN = 64
};

typedef h3_vae_tile_axis tile_axis;

typedef struct {
    h3_gpu_tensor *norm1;
    h3_gpu_tensor *qkv_w;
    h3_gpu_tensor *qkv_b;
    h3_gpu_tensor *out_w;
    h3_gpu_tensor *out_b;
    h3_gpu_tensor *scale1;
    h3_gpu_tensor *norm2;
    h3_gpu_tensor *w1;
    h3_gpu_tensor *w1_b;
    h3_gpu_tensor *w2;
    h3_gpu_tensor *w2_b;
    h3_gpu_tensor *scale2;
} vae_block;

typedef struct {
    h3_gpu *gpu;
    h3_weight_store *weights;
    vae_block blocks[LAYERS];
    h3_gpu_tensor *post_w;
    h3_gpu_tensor *post_b;
    h3_gpu_tensor *embed_w;
    h3_gpu_tensor *embed_b;
    h3_gpu_tensor *registers;
    h3_gpu_tensor *norm_out_w;
    h3_gpu_tensor *norm_out_b;
    h3_gpu_tensor *proj_w;
    h3_gpu_tensor *proj_b;
    h3_gpu_tensor *latent;
    h3_gpu_tensor *post;
    h3_gpu_tensor *patch_hidden;
    h3_gpu_tensor *hidden;
    h3_gpu_tensor *norm;
    h3_gpu_tensor *qkv;
    h3_gpu_tensor *query;
    h3_gpu_tensor *key;
    h3_gpu_tensor *value;
    h3_gpu_tensor *heads;
    h3_gpu_tensor *branch;
    h3_gpu_tensor *ff1;
    h3_gpu_tensor *activated;
    h3_gpu_tensor *rope_cos;
    h3_gpu_tensor *rope_sin;
    h3_gpu_tensor *projected;
    uint32_t patches;
    uint32_t sequence;
    int latent_h;
    int latent_w;
    int latent_t;
    int output_frames;
    /* R53: bf16 GEMM path (H3_VAE_BF16).  The decoder's own elementwise ops
       (rms norm / RoPE / SDPA / SwiGLU / scale-add) stay F32; only the four
       block linears and embed/proj run bf16, with casts around them. */
    int bf16;
    h3_gpu_tensor *cast_in;
    h3_gpu_tensor *cast_out;
    h3_gpu_tensor *cast_q;
    h3_gpu_tensor *cast_k;
    h3_gpu_tensor *cast_v;
} vae_context;

struct h3_video_vae_decoder {
    vae_context vae;
    tile_axis y_axis;
    tile_axis x_axis;
    int latent_h;
    int latent_w;
    float latent_mean[LATENT_CHANNELS];
    float latent_std[LATENT_CHANNELS];
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || !error_size) return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error, error_size, format, arguments);
    va_end(arguments);
}

static int gpu_op(vae_context *vae, int ok, char *error, size_t error_size,
                  const char *operation) {
    if (ok) return 1;
    fail(error, error_size, "%s: %s", operation, h3_gpu_error(vae->gpu));
    return 0;
}

static void free_tensor(h3_gpu_tensor **tensor) {
    h3_gpu_tensor_free(*tensor);
    *tensor = NULL;
}

static h3_gpu_tensor *load_f32(vae_context *vae, const char *name, int ndim,
                               const uint64_t *shape, char *error,
                               size_t error_size) {
    return h3_weight_load_f32(vae->weights, vae->gpu, name, ndim, shape,
                              error, error_size);
}

static h3_gpu_tensor *f1(vae_context *vae, const char *name, uint64_t width,
                         char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return load_f32(vae, name, 1, shape, error, error_size);
}

static h3_gpu_tensor *f2(vae_context *vae, const char *name, uint64_t rows,
                         uint64_t columns, char *error, size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return load_f32(vae, name, 2, shape, error, error_size);
}

static void free_block(vae_block *block) {
    free_tensor(&block->norm1); free_tensor(&block->qkv_w);
    free_tensor(&block->qkv_b); free_tensor(&block->out_w);
    free_tensor(&block->out_b); free_tensor(&block->scale1);
    free_tensor(&block->norm2); free_tensor(&block->w1);
    free_tensor(&block->w1_b); free_tensor(&block->w2);
    free_tensor(&block->w2_b); free_tensor(&block->scale2);
}

static void cleanup(vae_context *vae) {
    if (!vae) return;
    for (int index = 0; index < LAYERS; index++) free_block(&vae->blocks[index]);
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers); free_tensor(&vae->norm_out_w);
    free_tensor(&vae->norm_out_b); free_tensor(&vae->proj_w);
    free_tensor(&vae->proj_b); free_tensor(&vae->latent); free_tensor(&vae->post);
    free_tensor(&vae->patch_hidden); free_tensor(&vae->hidden);
    free_tensor(&vae->norm); free_tensor(&vae->qkv); free_tensor(&vae->query);
    free_tensor(&vae->key); free_tensor(&vae->value); free_tensor(&vae->heads);
    free_tensor(&vae->branch); free_tensor(&vae->ff1);
    free_tensor(&vae->activated); free_tensor(&vae->rope_cos);
    free_tensor(&vae->rope_sin); free_tensor(&vae->projected);
    h3_gpu_free(vae->gpu);
    h3_weight_store_free(vae->weights);
    memset(vae, 0, sizeof(*vae));
}

/* The released video VAE ships F32 weights; the bf16 path converts them on
   the host at load time (no GPU round trip per tensor) and uploads bf16. */
static inline float bf16_load_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static inline uint16_t bf16_store_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding) >> 16);
}

static h3_gpu_tensor *load_bf16_converted(vae_context *vae, const char *name,
                                          int ndim, const uint64_t *shape,
                                          size_t elements, char *error,
                                          size_t error_size) {
    h3_st_header *header = NULL;
    const h3_st_tensor *tensor = h3_weight_find(vae->weights, name, &header);
    if (!tensor) {
        snprintf(error, error_size, "required weight is absent: %s", name);
        return NULL;
    }
    if (tensor->dtype != H3_DTYPE_F32 ||
        (size_t)h3_st_tensor_elements(tensor) != elements) {
        snprintf(error, error_size, "%s: expected F32 %zu elements, got %s %llu",
                 name, elements, h3_dtype_name(tensor->dtype),
                 (unsigned long long)h3_st_tensor_elements(tensor));
        return NULL;
    }
    (void)ndim;
    (void)shape;
    float *f32 = malloc(elements * sizeof(*f32));
    uint16_t *bf16 = malloc(elements * sizeof(*bf16));
    h3_gpu_tensor *out = NULL;
    if (f32 && bf16 &&
        h3_st_read_data(header, tensor, f32, elements * sizeof(*f32), error,
                        error_size)) {
        for (size_t i = 0; i < elements; i++)
            bf16[i] = bf16_store_f32(f32[i]);
        out = h3_gpu_tensor_from_bf16(vae->gpu, bf16, elements);
        if (!out) snprintf(error, error_size, "cannot upload %s: %s", name,
                           h3_gpu_error(vae->gpu));
    } else if (!error[0]) {
        snprintf(error, error_size, "out of memory converting %s", name);
    }
    free(f32);
    free(bf16);
    return out;
}

static h3_gpu_tensor *f1_bf16(vae_context *vae, const char *name,
                            uint64_t width, char *error, size_t error_size) {
    uint64_t shape[] = {width};
    return load_bf16_converted(vae, name, 1, shape, (size_t)width, error,
                               error_size);
}

static h3_gpu_tensor *f2_bf16(vae_context *vae, const char *name,
                             uint64_t rows, uint64_t columns, char *error,
                             size_t error_size) {
    uint64_t shape[] = {rows, columns};
    return load_bf16_converted(vae, name, 2, shape,
                               (size_t)(rows * columns), error, error_size);
}

/* Weight pickers: bf16 only for GEMM operands, F32 for norm/scale vectors. */
static h3_gpu_tensor *gw1(vae_context *vae, const char *name, uint64_t width,
                          char *error, size_t error_size) {
    return vae->bf16 ? f1_bf16(vae, name, width, error, error_size)
                     : f1(vae, name, width, error, error_size);
}

static h3_gpu_tensor *gw2(vae_context *vae, const char *name, uint64_t rows,
                          uint64_t columns, char *error, size_t error_size) {
    return vae->bf16 ? f2_bf16(vae, name, rows, columns, error, error_size)
                     : f2(vae, name, rows, columns, error, error_size);
}

static h3_gpu_tensor *cast_f32_to_bf16_part(h3_gpu *gpu,
                                            h3_gpu_tensor *dst,
                                            const h3_gpu_tensor *src,
                                            size_t elements) {
    if (!dst || !h3_gpu_cast_f32_to_bf16(gpu, dst, src,
                                         (uint32_t)elements))
        return NULL;
    return dst;
}

/* One linear layer.  bf16 mode casts the F32 activation in, runs the bf16
   GEMM against bf16 weights, and casts the result back to the F32 residual
   stream; the F32 path is byte-identical to the pre-R53 engine. */
static int gemm(vae_context *vae, h3_gpu_tensor *output,
                const h3_gpu_tensor *input, const h3_gpu_tensor *weight,
                const h3_gpu_tensor *bias, uint32_t rows, uint32_t input_dim,
                uint32_t output_dim, char *error, size_t error_size,
                const char *label) {
    if (!vae->bf16)
        return gpu_op(vae, h3_gpu_linear_f32(vae->gpu, output, input, weight,
                                             bias, rows, input_dim, output_dim),
                      error, error_size, label);
    size_t input_count = (size_t)rows * input_dim;
    size_t output_count = (size_t)rows * output_dim;
    if (!h3_gpu_cast_f32_to_bf16(vae->gpu, vae->cast_in, input,
                                 (uint32_t)input_count))
        return gpu_op(vae, 0, error, error_size, label);
    if (!h3_gpu_linear_bf16(vae->gpu, vae->cast_out, vae->cast_in, weight,
                            bias, rows, input_dim, output_dim))
        return gpu_op(vae, 0, error, error_size, label);
    return gpu_op(vae, h3_gpu_cast_bf16_to_f32(vae->gpu, output, vae->cast_out,
                                               (uint32_t)output_count),
                  error, error_size, label);
}

/* Attention: bf16 mode casts q/k/v down, runs the bf16 SDPA and casts the
   result back to the F32 head buffer.  Same shapes/layout as the F32 path. */
static int attention(vae_context *vae, h3_gpu_tensor *heads,
                     const h3_gpu_tensor *query, const h3_gpu_tensor *key,
                     const h3_gpu_tensor *value, uint32_t rows, float scale,
                     char *error, size_t error_size) {
    if (!vae->bf16)
        return gpu_op(vae, h3_gpu_sdpa_f32(vae->gpu, heads, query, key, value,
                                           rows, HEADS, HEAD_DIM, scale),
                      error, error_size, "video VAE attention");
    size_t elements = (size_t)rows * INNER;
    if (!cast_f32_to_bf16_part(vae->gpu, vae->cast_q, query, elements) ||
        !cast_f32_to_bf16_part(vae->gpu, vae->cast_k, key, elements) ||
        !cast_f32_to_bf16_part(vae->gpu, vae->cast_v, value, elements))
        return gpu_op(vae, 0, error, error_size, "video VAE attention cast");
    if (!h3_gpu_sdpa_bf16(vae->gpu, vae->cast_out, vae->cast_q, vae->cast_k,
                          vae->cast_v, rows, HEADS, HEAD_DIM, scale))
        return gpu_op(vae, 0, error, error_size, "video VAE attention");
    return gpu_op(vae, h3_gpu_cast_bf16_to_f32(vae->gpu, heads, vae->cast_out,
                                               (uint32_t)elements),
                  error, error_size, "video VAE attention cast");
}

static int swiglu(vae_context *vae, h3_gpu_tensor *activated,
                  const h3_gpu_tensor *fused, uint32_t rows, char *error,
                  size_t error_size) {
    if (!vae->bf16)
        return gpu_op(vae, h3_gpu_swiglu_f32(vae->gpu, activated, fused, rows,
                                             FFN),
                      error, error_size, "video VAE SwiGLU");
    size_t fused_count = (size_t)rows * FFN * 2;
    size_t active_count = (size_t)rows * FFN;
    if (!cast_f32_to_bf16_part(vae->gpu, vae->cast_out, fused, fused_count))
        return gpu_op(vae, 0, error, error_size, "video VAE SwiGLU cast");
    if (!h3_gpu_swiglu_bf16(vae->gpu, vae->cast_in, vae->cast_out, rows, FFN))
        return gpu_op(vae, 0, error, error_size, "video VAE SwiGLU");
    return gpu_op(vae, h3_gpu_cast_bf16_to_f32(vae->gpu, activated,
                                               vae->cast_in,
                                               (uint32_t)active_count),
                  error, error_size, "video VAE SwiGLU cast");
}

static int load_block(vae_context *vae, int index, char *error,
                      size_t error_size) {
    vae_block *block = &vae->blocks[index];
    char prefix[96], name[160];
    snprintf(prefix, sizeof(prefix), "decoder.transformer_blocks.%d.", index);
#define F1(field, suffix, width) do {                                           \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = f1(vae, name, width, error, error_size);                     \
    if (!block->field) return 0;                                                \
} while (0)
#define F2(field, suffix, rows, columns) do {                                   \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = f2(vae, name, rows, columns, error, error_size);             \
    if (!block->field) return 0;                                                \
} while (0)
#define GW1(field, suffix, width) do {                                          \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = gw1(vae, name, width, error, error_size);                    \
    if (!block->field) return 0;                                                \
} while (0)
#define GW2(field, suffix, rows, columns) do {                                  \
    snprintf(name, sizeof(name), "%s%s", prefix, suffix);                    \
    block->field = gw2(vae, name, rows, columns, error, error_size);            \
    if (!block->field) return 0;                                                \
} while (0)
    F1(norm1, "norm1.weight", HIDDEN);
    GW2(qkv_w, "attn.to_qkv.weight", INNER * 3, HIDDEN);
    GW1(qkv_b, "attn.to_qkv.bias", INNER * 3);
    GW2(out_w, "attn.to_out.weight", HIDDEN, INNER);
    GW1(out_b, "attn.to_out.bias", HIDDEN);
    F1(scale1, "scale1", HIDDEN);
    F1(norm2, "norm2.weight", HIDDEN);
    GW2(w1, "ff.w1.weight", FFN * 2, HIDDEN);
    GW1(w1_b, "ff.w1.bias", FFN * 2);
    GW2(w2, "ff.w2.weight", HIDDEN, FFN);
    GW1(w2_b, "ff.w2.bias", HIDDEN);
    F1(scale2, "scale2", HIDDEN);
#undef F1
#undef F2
    return 1;
}

static int load_input_weights(vae_context *vae, char *error,
                              size_t error_size) {
    uint64_t post_shape[] = {LATENT_CHANNELS, LATENT_CHANNELS, 1, 1, 1};
    vae->post_w = load_f32(vae, "post_quant_conv.weight", 5, post_shape,
                           error, error_size);
    vae->post_b = f1(vae, "post_quant_conv.bias", LATENT_CHANNELS,
                     error, error_size);
    vae->embed_w = gw2(vae, "decoder.x_embedder.weight", HIDDEN,
                       LATENT_CHANNELS, error, error_size);
    vae->embed_b = gw1(vae, "decoder.x_embedder.bias", HIDDEN,
                       error, error_size);
    uint64_t register_shape[] = {1, REGISTERS, HIDDEN};
    vae->registers = load_f32(vae, "decoder.register_tokens", 3,
                              register_shape, error, error_size);
    return vae->post_w && vae->post_b && vae->embed_w && vae->embed_b &&
           vae->registers;
}

static int load_output_weights(vae_context *vae, char *error,
                               size_t error_size) {
    vae->norm_out_w = f1(vae, "decoder.norm_out.weight", HIDDEN,
                          error, error_size);
    vae->norm_out_b = f1(vae, "decoder.norm_out.bias", HIDDEN,
                          error, error_size);
    vae->proj_w = gw2(vae, "decoder.proj_out.weight", OUTPUT_PATCH, HIDDEN,
                       error, error_size);
    vae->proj_b = gw1(vae, "decoder.proj_out.bias", OUTPUT_PATCH,
                       error, error_size);
    return vae->norm_out_w && vae->norm_out_b && vae->proj_w && vae->proj_b;
}

static int parse_float_array(const char *json, const char *key, float *values,
                             size_t count, char *error, size_t error_size) {
    char pattern[64];
    snprintf(pattern, sizeof(pattern), "\"%s\"", key);
    const char *cursor = strstr(json, pattern);
    if (!cursor || !(cursor = strchr(cursor + strlen(pattern), ':')) ||
        !(cursor = strchr(cursor, '['))) {
        fail(error, error_size, "video VAE config is missing %s", key);
        return 0;
    }
    cursor++;
    for (size_t index = 0; index < count; index++) {
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        errno = 0;
        char *end = NULL;
        float value = strtof(cursor, &end);
        if (errno || end == cursor || !isfinite(value)) {
            fail(error, error_size, "video VAE config has malformed %s", key);
            return 0;
        }
        values[index] = value;
        cursor = end;
        while (*cursor == ' ' || *cursor == '\n' || *cursor == '\r' ||
               *cursor == '\t') cursor++;
        if (index + 1 < count) {
            if (*cursor++ != ',') {
                fail(error, error_size, "video VAE config has short %s", key);
                return 0;
            }
        } else if (*cursor != ']') {
            fail(error, error_size, "video VAE config has long %s", key);
            return 0;
        }
    }
    return 1;
}

static int load_latent_normalization(const char *weight_directory,
                                     float *mean, float *deviation,
                                     char *error, size_t error_size) {
    size_t path_size = strlen(weight_directory) + strlen("/../config.json") + 1;
    char *path = malloc(path_size);
    if (!path) {
        fail(error, error_size, "out of memory resolving video VAE config");
        return 0;
    }
    snprintf(path, path_size, "%s/../config.json", weight_directory);
    FILE *file = fopen(path, "rb");
    if (!file || fseek(file, 0, SEEK_END)) {
        fail(error, error_size, "cannot open video VAE config %s: %s", path,
             strerror(errno));
        if (file) fclose(file);
        free(path);
        return 0;
    }
    long end = ftell(file);
    if (end < 1 || end > 1024 * 1024 || fseek(file, 0, SEEK_SET)) {
        fail(error, error_size, "invalid video VAE config %s", path);
        fclose(file);
        free(path);
        return 0;
    }
    char *json = malloc((size_t)end + 1);
    if (!json || fread(json, 1, (size_t)end, file) != (size_t)end) {
        fail(error, error_size, "cannot read video VAE config %s", path);
        free(json);
        fclose(file);
        free(path);
        return 0;
    }
    json[end] = '\0';
    fclose(file);
    free(path);
    int ok = parse_float_array(json, "latents_mean", mean, LATENT_CHANNELS,
                               error, error_size) &&
             parse_float_array(json, "latents_std", deviation,
                               LATENT_CHANNELS, error, error_size);
    free(json);
    if (ok) for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
        if (deviation[channel] <= 0.0f) {
            fail(error, error_size, "video VAE latent standard deviation is invalid");
            return 0;
        }
    }
    return ok;
}

static int prepare_input(vae_context *vae, const float *input,
                         const float *mean, const float *deviation,
                         char *error, size_t error_size) {
    size_t patch_elements = (size_t)vae->patches * LATENT_CHANNELS;
    float *rows = malloc(patch_elements * sizeof(*rows));
    if (!rows) {
        fail(error, error_size, "out of memory padding video latent");
        return 0;
    }
    size_t row = 0;
    for (int time = 0; time < CHUNK_LATENT_TIME; time++) {
        int source_t = time < vae->latent_t ? time : vae->latent_t - 1;
        for (int height = 0; height < vae->latent_h; height++)
            for (int width = 0; width < vae->latent_w; width++)
                for (int channel = 0; channel < LATENT_CHANNELS; channel++) {
                    size_t source = (((size_t)channel * (size_t)vae->latent_t +
                        (size_t)source_t) *
                        (size_t)vae->latent_h + (size_t)height) *
                        (size_t)vae->latent_w + (size_t)width;
                    rows[row++] = input[source] * deviation[channel] +
                                  mean[channel];
                }
    }
    vae->latent = h3_gpu_tensor_from_f32(vae->gpu, rows, patch_elements);
    free(rows);
    return vae->latent != NULL;
}

static int prepare_rope(vae_context *vae, char *error, size_t error_size) {
    size_t count = (size_t)vae->sequence * ROPE_HALF;
    float *cosines = malloc(count * sizeof(*cosines));
    float *sines = malloc(count * sizeof(*sines));
    if (!cosines || !sines) {
        free(cosines); free(sines);
        fail(error, error_size, "out of memory allocating video VAE RoPE");
        return 0;
    }
    uint32_t row = 0;
    for (int t = 0; t < CHUNK_LATENT_TIME; t++)
        for (int h = 0; h < vae->latent_h; h++)
            for (int w = 0; w < vae->latent_w; w++, row++) {
                float axes[] = {
                    2.0f * (((float)t + 0.5f) /
                            (float)CHUNK_LATENT_TIME) - 1.0f,
                    2.0f * (((float)h + 0.5f) / (float)vae->latent_h) - 1.0f,
                    2.0f * (((float)w + 0.5f) / (float)vae->latent_w) - 1.0f
                };
                for (uint32_t axis = 0; axis < 3; axis++)
                    for (uint32_t frequency = 0; frequency < 8; frequency++) {
                        float inverse = 1.0f /
                            powf(100.0f, (float)frequency * 0.125f);
                        float angle = 2.0f * 3.14159265358979323846f *
                                      axes[axis] * inverse;
                        size_t offset = (size_t)row * ROPE_HALF +
                                        axis * 8 + frequency;
                        cosines[offset] = cosf(angle);
                        sines[offset] = sinf(angle);
                    }
            }
    while (row < vae->sequence) {
        for (uint32_t index = 0; index < ROPE_HALF; index++) {
            cosines[(size_t)row * ROPE_HALF + index] = 1.0f;
            sines[(size_t)row * ROPE_HALF + index] = 0.0f;
        }
        row++;
    }
    vae->rope_cos = h3_gpu_tensor_from_f32(vae->gpu, cosines, count);
    vae->rope_sin = h3_gpu_tensor_from_f32(vae->gpu, sines, count);
    free(cosines); free(sines);
    if (!vae->rope_cos || !vae->rope_sin) {
        fail(error, error_size, "cannot allocate video VAE RoPE: %s",
             h3_gpu_error(vae->gpu));
        return 0;
    }
    return 1;
}

static int allocate_activations(vae_context *vae, char *error,
                                size_t error_size) {
    size_t patches = vae->patches, sequence = vae->sequence;
#define F32(field, elements) (vae->field = h3_gpu_tensor_new_f32(vae->gpu, (elements)))
    h3_gpu_tensor *all[] = {
        F32(post, patches * LATENT_CHANNELS),
        F32(patch_hidden, patches * HIDDEN),
        F32(hidden, sequence * HIDDEN),
        F32(norm, sequence * HIDDEN),
        F32(qkv, sequence * INNER * 3),
        F32(query, sequence * INNER), F32(key, sequence * INNER),
        F32(value, sequence * INNER), F32(heads, sequence * INNER),
        F32(branch, sequence * HIDDEN), F32(ff1, sequence * FFN * 2),
        F32(activated, sequence * FFN),
        F32(projected, sequence * OUTPUT_PATCH)
    };
#undef F32
    for (size_t index = 0; index < sizeof(all) / sizeof(*all); index++)
        if (!all[index]) {
            fail(error, error_size, "cannot allocate video VAE activations: %s",
                 h3_gpu_error(vae->gpu));
            return 0;
        }
    if (vae->bf16) {
        /* Cast scratch for the bf16 GEMM path: widest GEMM operand is the
           MLP input (FFN=8192) and the widest result is fc1's 2*FFN. */
        vae->cast_in = h3_gpu_tensor_new_bf16(
            vae->gpu, (size_t)sequence * (size_t)FFN);
        vae->cast_out = h3_gpu_tensor_new_bf16(
            vae->gpu, (size_t)sequence * (size_t)(FFN * 2));
        vae->cast_q = h3_gpu_tensor_new_bf16(
            vae->gpu, (size_t)sequence * (size_t)INNER);
        vae->cast_k = h3_gpu_tensor_new_bf16(
            vae->gpu, (size_t)sequence * (size_t)INNER);
        vae->cast_v = h3_gpu_tensor_new_bf16(
            vae->gpu, (size_t)sequence * (size_t)INNER);
        if (!vae->cast_in || !vae->cast_out || !vae->cast_q || !vae->cast_k ||
            !vae->cast_v) {
            fail(error, error_size, "cannot allocate video VAE bf16 scratch: %s",
                 h3_gpu_error(vae->gpu));
            return 0;
        }
    }
    return 1;
}

static int run_block(vae_context *vae, int index, char *error,
                     size_t error_size) {
    vae_block *weight = &vae->blocks[index];
    uint32_t rows = vae->sequence;
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) return 0;               \
} while (0)
    OP(h3_gpu_rms_norm_f32(vae->gpu, vae->norm, vae->hidden, weight->norm1,
        rows, HIDDEN, 1e-5f), "video VAE attention norm");
    OP(gemm(vae, vae->qkv, vae->norm, weight->qkv_w, weight->qkv_b, rows,
        HIDDEN, INNER * 3, error, error_size, "video VAE QKV"), "video VAE QKV");
    OP(h3_gpu_video_qkv_rope_f32(vae->gpu, vae->query, vae->key, vae->value,
        vae->qkv, vae->rope_cos, vae->rope_sin, rows, HEADS, HEAD_DIM,
        ROPE_HALF, 1e-5f), "video VAE QK norm/RoPE");
    OP(attention(vae, vae->heads, vae->query, vae->key, vae->value, rows,
        1.0f / sqrtf((float)HEAD_DIM), error, error_size),
       "video VAE attention");
    OP(gemm(vae, vae->branch, vae->heads, weight->out_w, weight->out_b, rows,
        INNER, HIDDEN, error, error_size, "video VAE attention output"),
       "video VAE attention output");
    OP(h3_gpu_scale_add_f32(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale1, rows, HIDDEN), "video VAE attention residual");
    OP(h3_gpu_rms_norm_f32(vae->gpu, vae->norm, vae->hidden, weight->norm2,
        rows, HIDDEN, 1e-5f), "video VAE MLP norm");
    OP(gemm(vae, vae->ff1, vae->norm, weight->w1, weight->w1_b, rows, HIDDEN,
        FFN * 2, error, error_size, "video VAE MLP input"),
       "video VAE MLP input");
    OP(swiglu(vae, vae->activated, vae->ff1, rows, error, error_size),
       "video VAE SwiGLU");
    OP(gemm(vae, vae->branch, vae->activated, weight->w2, weight->w2_b, rows,
        FFN, HIDDEN, error, error_size, "video VAE MLP output"),
       "video VAE MLP output");
    OP(h3_gpu_scale_add_f32(vae->gpu, vae->hidden, vae->hidden, vae->branch,
        weight->scale2, rows, HIDDEN), "video VAE MLP residual");
#undef OP
    return 1;
}

static int run_decoder(vae_context *vae, h3_video_vae_progress progress,
                       void *progress_opaque, char *error,
                       size_t error_size) {
    float zeros[HIDDEN];
    memset(zeros, 0, sizeof(zeros));
    h3_gpu_tensor *zero = h3_gpu_tensor_from_f32(vae->gpu, zeros, HIDDEN);
    if (!zero) {
        fail(error, error_size, "cannot allocate video VAE suffix token");
        return 0;
    }
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) {                       \
        h3_gpu_tensor_free(zero); return 0;                                    \
    }                                                                           \
} while (0)
    OP(h3_gpu_begin(vae->gpu), "begin video VAE decoder");
    OP(h3_gpu_linear_f32(vae->gpu, vae->post, vae->latent, vae->post_w,
        vae->post_b, vae->patches, LATENT_CHANNELS, LATENT_CHANNELS),
       "video VAE post-quant projection");
    OP(gemm(vae, vae->patch_hidden, vae->post, vae->embed_w, vae->embed_b,
        vae->patches, LATENT_CHANNELS, HIDDEN, error, error_size, "video VAE "
        "patch embedding"),
       "video VAE latent embedding");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden, 0, vae->patch_hidden, 0,
        (size_t)vae->patches * HIDDEN), "pack video VAE patches");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden,
        (size_t)vae->patches * HIDDEN, vae->registers, 0,
        REGISTERS * HIDDEN), "pack video VAE registers");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden,
        (size_t)(vae->patches + REGISTERS) * HIDDEN, zero, 0, HIDDEN),
       "pack video VAE suffix");
    OP(h3_gpu_submit(vae->gpu), "submit video VAE input projection");
    h3_gpu_tensor_free(zero);
    zero = NULL;
    free_tensor(&vae->post_w); free_tensor(&vae->post_b);
    free_tensor(&vae->embed_w); free_tensor(&vae->embed_b);
    free_tensor(&vae->registers);

    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_begin(vae->gpu), "begin video VAE transformer block");
        if (!run_block(vae, index, error, error_size)) return 0;
        OP(h3_gpu_submit(vae->gpu), "submit video VAE transformer block");
        free_block(&vae->blocks[index]);
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    if (!load_output_weights(vae, error, error_size)) return 0;
    OP(h3_gpu_begin(vae->gpu), "begin video VAE output projection");
    OP(h3_gpu_layer_norm_f32(vae->gpu, vae->norm, vae->hidden,
        vae->norm_out_w, vae->norm_out_b, vae->sequence, HIDDEN, 1e-5f),
       "video VAE output LayerNorm");
    OP(gemm(vae, vae->projected, vae->norm, vae->proj_w, vae->proj_b,
        vae->sequence, HIDDEN, OUTPUT_PATCH, error, error_size,
        "video VAE output projection"), "video VAE output projection");
    OP(h3_gpu_submit(vae->gpu), "submit video VAE decoder");
    free_tensor(&vae->norm_out_w); free_tensor(&vae->norm_out_b);
    free_tensor(&vae->proj_w); free_tensor(&vae->proj_b);
#undef OP
    return 1;
}

static int load_resident_weights(vae_context *vae,
                                 h3_video_vae_progress progress,
                                 void *progress_opaque, char *error,
                                 size_t error_size) {
    if (!load_input_weights(vae, error, error_size)) return 0;
    for (int index = 0; index < LAYERS; index++) {
        if (!load_block(vae, index, error, error_size)) return 0;
        if (progress) progress(index + 1, LAYERS, progress_opaque);
    }
    return load_output_weights(vae, error, error_size);
}

/* Tiled decoding keeps every VAE weight resident for the duration of the phase.
 * This uses about 9 GiB after the DiT has been retired, avoids rereading 9 GiB
 * per spatial tile, and permits one command-buffer chain per tile. */
static int run_resident_tile(vae_context *vae, char *error,
                             size_t error_size) {
    float zeros[HIDDEN];
    memset(zeros, 0, sizeof(zeros));
    h3_gpu_tensor *zero = h3_gpu_tensor_from_f32(vae->gpu, zeros, HIDDEN);
    if (!zero) {
        fail(error, error_size, "cannot allocate video VAE suffix token");
        return 0;
    }
#define OP(call, label) do {                                                    \
    if (!gpu_op(vae, (call), error, error_size, label)) {                       \
        h3_gpu_tensor_free(zero); return 0;                                    \
    }                                                                           \
} while (0)
    OP(h3_gpu_begin(vae->gpu), "begin tiled video VAE decoder");
    OP(h3_gpu_linear_f32(vae->gpu, vae->post, vae->latent, vae->post_w,
        vae->post_b, vae->patches, LATENT_CHANNELS, LATENT_CHANNELS),
       "tiled video VAE post-quant projection");
    OP(gemm(vae, vae->patch_hidden, vae->post, vae->embed_w, vae->embed_b,
        vae->patches, LATENT_CHANNELS, HIDDEN, error, error_size, "video VAE "
        "patch embedding"),
       "tiled video VAE latent embedding");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden, 0, vae->patch_hidden, 0,
        (size_t)vae->patches * HIDDEN), "pack tiled video VAE patches");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden,
        (size_t)vae->patches * HIDDEN, vae->registers, 0,
        REGISTERS * HIDDEN), "pack tiled video VAE registers");
    OP(h3_gpu_copy_f32(vae->gpu, vae->hidden,
        (size_t)(vae->patches + REGISTERS) * HIDDEN, zero, 0, HIDDEN),
       "pack tiled video VAE suffix");
    for (int index = 0; index < LAYERS; index++)
        if (!run_block(vae, index, error, error_size)) {
            h3_gpu_tensor_free(zero);
            return 0;
        }
    OP(h3_gpu_layer_norm_f32(vae->gpu, vae->norm, vae->hidden,
        vae->norm_out_w, vae->norm_out_b, vae->sequence, HIDDEN, 1e-5f),
       "tiled video VAE output LayerNorm");
    OP(gemm(vae, vae->projected, vae->norm, vae->proj_w, vae->proj_b,
        vae->sequence, HIDDEN, OUTPUT_PATCH, error, error_size,
        "tiled video VAE output projection"), "tiled video VAE output projection");
    OP(h3_gpu_submit(vae->gpu), "submit tiled video VAE decoder");
    h3_gpu_tensor_free(zero);
#undef OP
    return 1;
}

static int unpack_frame_range(vae_context *vae, int first_frame,
                              int frame_count, h3_video_frames *output,
                              char *error, size_t error_size) {
    if (first_frame < 0 || frame_count < 1 ||
        first_frame > vae->output_frames - frame_count) {
        fail(error, error_size, "invalid video VAE output frame range");
        return 0;
    }
    size_t projected_count = (size_t)vae->sequence * OUTPUT_PATCH;
    float *rows = malloc(projected_count * sizeof(*rows));
    int pixel_h = vae->latent_h * 16;
    int pixel_w = vae->latent_w * 16;
    size_t rgb_count = (size_t)frame_count * (size_t)pixel_h *
                       (size_t)pixel_w * 3;
    float *rgb = malloc(rgb_count * sizeof(*rgb));
    if (!rows || !rgb) {
        free(rows); free(rgb);
        fail(error, error_size, "out of memory unpacking video VAE frames");
        return 0;
    }
    if (!h3_gpu_tensor_read_f32(vae->projected, rows, projected_count)) {
        free(rows); free(rgb);
        fail(error, error_size, "cannot read video VAE output patches");
        return 0;
    }
    static const float mean[] = {0.485f, 0.456f, 0.406f};
    static const float deviation[] = {0.229f, 0.224f, 0.225f};
    for (int output_frame = 0; output_frame < frame_count; output_frame++) {
        int frame = first_frame + output_frame;
        int decoded_t = frame + FRAME_OFFSET;
        if (vae->output_frames == FIRST_CHUNK_FRAMES && frame >= 17)
            decoded_t += 3;
        int patch_t = decoded_t / 4;
        int within_t = decoded_t % 4;
        for (int y = 0; y < pixel_h; y++) {
            int patch_y = y / 16, within_y = y % 16;
            for (int x = 0; x < pixel_w; x++) {
                int patch_x = x / 16, within_x = x % 16;
                size_t patch = ((size_t)patch_t * (size_t)vae->latent_h +
                    (size_t)patch_y) * (size_t)vae->latent_w +
                    (size_t)patch_x;
                for (int channel = 0; channel < 3; channel++) {
                    size_t component = ((((size_t)channel * 4 +
                        (size_t)within_t) * 16 + (size_t)within_y) * 16 +
                        (size_t)within_x);
                    float value = rows[patch * OUTPUT_PATCH + component] *
                                  deviation[channel] + mean[channel];
                    if (value < 0.0f) value = 0.0f;
                    if (value > 1.0f) value = 1.0f;
                    size_t destination = (((size_t)output_frame *
                        (size_t)pixel_h +
                        (size_t)y) * (size_t)pixel_w + (size_t)x) * 3 +
                        (size_t)channel;
                    rgb[destination] = value;
                }
            }
        }
    }
    free(rows);
    output->frames = frame_count;
    output->height = pixel_h;
    output->width = pixel_w;
    output->rgb = rgb;
    return h3_gpu_get_stats(vae->gpu, &output->gpu_stats);
}

static int unpack_frames(vae_context *vae, h3_video_frames *output,
                         char *error, size_t error_size) {
    return unpack_frame_range(vae, 0, vae->output_frames, output,
                              error, error_size);
}

static void tile_axis_free(tile_axis *axis) {
    if (!axis) return;
    free(axis->starts);
    free(axis->overlaps);
    memset(axis, 0, sizeof(*axis));
}

static int tile_count_for_extent(int extent, int tile_pixels) {
    if (extent <= tile_pixels) return 1;
    int count = (extent + tile_pixels - 1) / tile_pixels;
    while (tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) < extent)
        count++;
    return count;
}

static int configured_tile_pixels(int pixel_height, int pixel_width) {
    const char *value = getenv("H3_VAE_TILE_PIXELS");
    if (value && *value) {
        char *end = NULL;
        long pixels = strtol(value, &end, 10);
        if (end && !*end && pixels >= TILE_PIXELS && pixels <= 512 &&
            pixels % SPATIAL_RATIO == 0) return (int)pixels;
    }
    int best = TILE_PIXELS;
    uint64_t best_score = UINT64_MAX;
    for (int pixels = TILE_PIXELS; pixels <= 320;
         pixels += SPATIAL_RATIO) {
        uint64_t tiles = (uint64_t)tile_count_for_extent(pixel_height, pixels) *
            (uint64_t)tile_count_for_extent(pixel_width, pixels);
        /* The resident VAE is dominated by linears and activation traffic;
         * measured tile cost follows area more closely than cubic sequence
         * growth at these shapes. Attention is still included in each tile. */
        uint64_t score = tiles * (uint64_t)pixels * (uint64_t)pixels;
        if (score < best_score) {
            best = pixels;
            best_score = score;
        }
    }
    return best;
}

static int tile_axis_build(int extent, int tile_pixels, tile_axis *axis,
                           char *error,
                           size_t error_size) {
    memset(axis, 0, sizeof(*axis));
    if (extent < 1 || extent % SPATIAL_RATIO) {
        fail(error, error_size, "video VAE tile extent must be a multiple of %d",
             SPATIAL_RATIO);
        return 0;
    }
    if (extent <= tile_pixels) {
        axis->count = 1;
        axis->length = extent;
        axis->starts = calloc(1, sizeof(*axis->starts));
        if (!axis->starts) {
            fail(error, error_size, "out of memory constructing VAE tile plan");
            return 0;
        }
        return 1;
    }
    int count = tile_count_for_extent(extent, tile_pixels);
    axis->starts = calloc((size_t)count, sizeof(*axis->starts));
    axis->overlaps = malloc((size_t)(count - 1) * sizeof(*axis->overlaps));
    if (!axis->starts || !axis->overlaps) {
        tile_axis_free(axis);
        fail(error, error_size, "out of memory constructing VAE tile plan");
        return 0;
    }
    for (int index = 0; index < count - 1; index++)
        axis->overlaps[index] = TILE_OVERLAP_MIN;
    int remaining = tile_pixels * count - TILE_OVERLAP_MIN * (count - 1) -
                    extent;
    for (int unit = 0; unit < remaining / SPATIAL_RATIO; unit++)
        axis->overlaps[unit % (count - 1)] += SPATIAL_RATIO;
    for (int index = 1; index < count; index++)
        axis->starts[index] = axis->starts[index - 1] + tile_pixels -
                              axis->overlaps[index - 1];
    axis->count = count;
    axis->length = tile_pixels;
    return 1;
}

static float *extract_latent_tile(const float *latent, int full_t,
                                  int full_h, int full_w, int start_t,
                                  int start_y, int start_x, int tile_t,
                                  int tile_h, int tile_w, char *error,
                                  size_t error_size) {
    size_t count = (size_t)LATENT_CHANNELS * (size_t)tile_t *
                   (size_t)tile_h * (size_t)tile_w;
    float *tile = malloc(count * sizeof(*tile));
    if (!tile) {
        fail(error, error_size, "out of memory extracting video VAE tile");
        return NULL;
    }
    for (int channel = 0; channel < LATENT_CHANNELS; channel++)
        for (int time = 0; time < tile_t; time++)
            for (int y = 0; y < tile_h; y++) {
                size_t source = (((size_t)channel * (size_t)full_t +
                    (size_t)(start_t + time)) * (size_t)full_h +
                    (size_t)(start_y + y)) * (size_t)full_w +
                    (size_t)start_x;
                size_t destination = (((size_t)channel * (size_t)tile_t +
                    (size_t)time) * (size_t)tile_h + (size_t)y) *
                    (size_t)tile_w;
                memcpy(tile + destination, latent + source,
                       (size_t)tile_w * sizeof(*tile));
            }
    return tile;
}

int h3_vae_stitch_tiles(float **tiles, const tile_axis *y_axis,
                        const tile_axis *x_axis, int frame_count,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    int full_h = y_axis->starts[y_axis->count - 1] + y_axis->length;
    int full_w = x_axis->starts[x_axis->count - 1] + x_axis->length;
    size_t count = (size_t)frame_count * (size_t)full_h *
                   (size_t)full_w * 3;
    float *rgb = malloc(count * sizeof(*rgb));
    if (!rgb) {
        fail(error, error_size, "out of memory stitching video VAE tiles");
        return 0;
    }
    for (int tile_y = 0; tile_y < y_axis->count; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count; tile_x++) {
            int index = tile_y * x_axis->count + tile_x;
            const float *current = tiles[index];
            const float *above = tile_y ? tiles[index - x_axis->count] : NULL;
            const float *left = tile_x ? tiles[index - 1] : NULL;
            int overlap_y = tile_y ? y_axis->overlaps[tile_y - 1] : 0;
            int overlap_x = tile_x ? x_axis->overlaps[tile_x - 1] : 0;
            int keep_h = y_axis->length -
                (tile_y + 1 < y_axis->count ? y_axis->overlaps[tile_y] : 0);
            int keep_w = x_axis->length -
                (tile_x + 1 < x_axis->count ? x_axis->overlaps[tile_x] : 0);
            for (int frame = 0; frame < frame_count; frame++)
                for (int y = 0; y < keep_h; y++)
                    for (int x = 0; x < keep_w; x++)
                        for (int channel = 0; channel < 3; channel++) {
                            size_t local = (((size_t)frame *
                                (size_t)y_axis->length + (size_t)y) *
                                (size_t)x_axis->length + (size_t)x) * 3 +
                                (size_t)channel;
                            float value = current[local];
                            if (above && y < overlap_y) {
                                size_t top = (((size_t)frame *
                                    (size_t)y_axis->length +
                                    (size_t)(y_axis->length - overlap_y + y)) *
                                    (size_t)x_axis->length + (size_t)x) * 3 +
                                    (size_t)channel;
                                float alpha = (float)y / (float)overlap_y;
                                value = above[top] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            if (left && x < overlap_x) {
                                size_t prior = (((size_t)frame *
                                    (size_t)y_axis->length + (size_t)y) *
                                    (size_t)x_axis->length +
                                    (size_t)(x_axis->length - overlap_x + x)) *
                                    3 + (size_t)channel;
                                float alpha = (float)x / (float)overlap_x;
                                value = left[prior] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            size_t destination = (((size_t)frame *
                                (size_t)full_h +
                                (size_t)(y_axis->starts[tile_y] + y)) *
                                (size_t)full_w +
                                (size_t)(x_axis->starts[tile_x] + x)) * 3 +
                                (size_t)channel;
                            rgb[destination] = value;
                        }
        }
    output->frames = frame_count;
    output->height = full_h;
    output->width = full_w;
    output->rgb = rgb;
    return 1;
}

static int decoder_decode_chunk(h3_video_vae_decoder *decoder,
                                const float *normalized_latent,
                                int latent_time, int chunk,
                                int selected_frame,
                                h3_video_frames *output,
                                char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (!decoder || !normalized_latent || !output || latent_time < 7 ||
        chunk < 0 || chunk > (latent_time - CHUNK_LATENT_TIME) / 5 ||
        selected_frame < -1 || selected_frame >= FIRST_CHUNK_FRAMES) {
        fail(error, error_size, "invalid resident video VAE chunk arguments");
        return 0;
    }
    int tile_count = decoder->y_axis.count * decoder->x_axis.count;
    float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
    if (!tiles) {
        fail(error, error_size, "out of memory retaining video VAE tiles");
        return 0;
    }
    int frame_count = selected_frame >= 0 ? 1 : FIRST_CHUNK_FRAMES;
    int ok = 1;
    for (int tile_y = 0; tile_y < decoder->y_axis.count && ok; tile_y++)
        for (int tile_x = 0; tile_x < decoder->x_axis.count && ok; tile_x++) {
            float *input = extract_latent_tile(
                normalized_latent, latent_time, decoder->latent_h,
                decoder->latent_w, chunk * 5,
                decoder->y_axis.starts[tile_y] / SPATIAL_RATIO,
                decoder->x_axis.starts[tile_x] / SPATIAL_RATIO,
                CHUNK_LATENT_TIME, decoder->vae.latent_h,
                decoder->vae.latent_w, error, error_size);
            if (!input) {
                ok = 0;
                break;
            }
            free_tensor(&decoder->vae.latent);
            ok = prepare_input(&decoder->vae, input,
                               decoder->latent_mean, decoder->latent_std,
                               error, error_size) &&
                 run_resident_tile(&decoder->vae, error, error_size);
            free(input);
            if (!ok) break;
            h3_video_frames tile;
            memset(&tile, 0, sizeof(tile));
            ok = selected_frame >= 0 ?
                unpack_frame_range(&decoder->vae, selected_frame, 1, &tile,
                                   error, error_size) :
                unpack_frames(&decoder->vae, &tile, error, error_size);
            if (ok) {
                int index = tile_y * decoder->x_axis.count + tile_x;
                tiles[index] = tile.rgb;
            }
        }
    if (ok) ok = h3_vae_stitch_tiles(tiles, &decoder->y_axis, &decoder->x_axis,
                              frame_count, output, error, error_size);
    for (int index = 0; index < tile_count; index++) free(tiles[index]);
    free(tiles);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

/* ---- R23 sol_vae low-memory band-streaming decode ---------------------- */
/* Controlled by env H3_VAE_LOW_MEM (default off -> existing path). The
 * streamed stitch composes window rows as tiles arrive so only the current
 * tile, the previous tile (left operand), and the previous band's overlap
 * rows stay resident; arithmetic is per-pixel identical to
 * h3_vae_stitch_tiles, so output is bit-identical. Design + measurements:
 * docs/research/h3_r23_solvae_lowmem_20261205.md. */
int h3_vae_lowmem_enabled(void) {
    const char *value = getenv("H3_VAE_LOW_MEM");
    return value && strcmp(value, "0") != 0;
}

int h3_vae_tile_axis_build(int extent, int tile_pixels,
                           h3_vae_tile_axis *axis, char *error,
                           size_t error_size) {
    return tile_axis_build(extent, tile_pixels, axis, error, error_size);
}

void h3_vae_tile_axis_free(h3_vae_tile_axis *axis) {
    tile_axis_free(axis);
}

/* Decodes exactly one spatial tile of one temporal window through the
 * resident decoder (shared body of decoder_decode_chunk's inner loop).
 * Returns the unpacked tile RGB (caller frees) or NULL on failure. */
static float *decode_one_tile(h3_video_vae_decoder *decoder,
                              const float *normalized_latent,
                              int latent_time, int chunk, int tile_y,
                              int tile_x, char *error, size_t error_size) {
    float *input = extract_latent_tile(
        normalized_latent, latent_time, decoder->latent_h, decoder->latent_w,
        chunk * 5, decoder->y_axis.starts[tile_y] / SPATIAL_RATIO,
        decoder->x_axis.starts[tile_x] / SPATIAL_RATIO,
        CHUNK_LATENT_TIME, decoder->vae.latent_h, decoder->vae.latent_w,
        error, error_size);
    if (!input) return NULL;
    free_tensor(&decoder->vae.latent);
    int ok = prepare_input(&decoder->vae, input, decoder->latent_mean,
                           decoder->latent_std, error, error_size) &&
             run_resident_tile(&decoder->vae, error, error_size);
    free(input);
    if (!ok) return NULL;
    h3_video_frames tile;
    memset(&tile, 0, sizeof(tile));
    if (!unpack_frames(&decoder->vae, &tile, error, error_size)) return NULL;
    return tile.rgb;
}

typedef struct {
    h3_video_vae_decoder *decoder;
    const float *normalized_latent;
    int latent_time, chunk;
    float *held[2]; /* [1] current tile, [0] previous tile (left operand) */
    char *error;
    size_t error_size;
} streamed_tile_source;

static int streamed_tile_provide(void *opaque, int tile_y, int tile_x,
                                 const float **tile_out) {
    streamed_tile_source *source = opaque;
    if (tile_y < 0) { /* release the tiles still kept alive */
        free(source->held[0]);
        free(source->held[1]);
        source->held[0] = source->held[1] = NULL;
        return 0;
    }
    /* The previous tile stitches as this tile's left operand, so only the
     * tile two calls back is expendable at this point. */
    free(source->held[0]);
    source->held[0] = source->held[1];
    source->held[1] = decode_one_tile(source->decoder,
                                      source->normalized_latent,
                                      source->latent_time, source->chunk,
                                      tile_y, tile_x, source->error,
                                      source->error_size);
    if (!source->held[1]) return 1;
    if (tile_out) *tile_out = source->held[1];
    return 0;
}

int h3_vae_stitch_tiles_streamed(const tile_axis *y_axis,
                                 const tile_axis *x_axis, int frame_count,
                                 h3_vae_tile_provider provide, void *opaque,
                                 h3_video_frames *output, char *error,
                                 size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    int max_overlap = 0;
    for (int index = 1; index < y_axis->count; index++)
        if (y_axis->overlaps[index - 1] > max_overlap)
            max_overlap = y_axis->overlaps[index - 1];
    int full_h = y_axis->starts[y_axis->count - 1] + y_axis->length;
    int full_w = x_axis->starts[x_axis->count - 1] + x_axis->length;
    float *rgb = malloc((size_t)frame_count * (size_t)full_h *
                        (size_t)full_w * 3 * sizeof(*rgb));
    if (!rgb) {
        fail(error, error_size, "out of memory stitching video VAE tiles");
        return 0;
    }
    float *strips = (max_overlap && frame_count)
        ? malloc((size_t)x_axis->count * (size_t)frame_count *
                 (size_t)max_overlap * (size_t)x_axis->length * 3 *
                 sizeof(*strips))
        : NULL;
    if (max_overlap && !strips) {
        free(rgb);
        fail(error, error_size, "out of memory for video VAE overlap strips");
        return 0;
    }
    const size_t strip_slot = (size_t)frame_count * (size_t)max_overlap *
                              (size_t)x_axis->length * 3;
    const float *left_tile = NULL; /* previous tile in this band (left operand) */
    for (int tile_y = 0; tile_y < y_axis->count; tile_y++)
        for (int tile_x = 0; tile_x < x_axis->count; tile_x++) {
            const float *current = NULL;
            if (provide(opaque, tile_y, tile_x, &current)) {
                provide(opaque, -1, -1, NULL); /* release held tiles */
                free(rgb);
                free(strips);
                return 0;
            }
            const float *left = tile_x ? left_tile : NULL;
            int overlap_y = tile_y ? y_axis->overlaps[tile_y - 1] : 0;
            int overlap_x = tile_x ? x_axis->overlaps[tile_x - 1] : 0;
            int keep_h = y_axis->length -
                (tile_y + 1 < y_axis->count ? y_axis->overlaps[tile_y] : 0);
            int keep_w = x_axis->length -
                (tile_x + 1 < x_axis->count ? x_axis->overlaps[tile_x] : 0);
            for (int frame = 0; frame < frame_count; frame++)
                for (int y = 0; y < keep_h; y++)
                    for (int x = 0; x < keep_w; x++)
                        for (int channel = 0; channel < 3; channel++) {
                            size_t local = (((size_t)frame *
                                (size_t)y_axis->length + (size_t)y) *
                                (size_t)x_axis->length + (size_t)x) * 3 +
                                (size_t)channel;
                            float value = current[local];
                            if (tile_y && y < overlap_y) {
                                /* Operand: the overlap rows saved when the band
                                 * above composed tile (tile_y - 1, tile_x). */
                                size_t top = strip_slot * (size_t)tile_x +
                                    ((((size_t)frame * (size_t)max_overlap +
                                       (size_t)(max_overlap - overlap_y + y)) *
                                      (size_t)x_axis->length + (size_t)x) * 3 +
                                      (size_t)channel);
                                float alpha = (float)y / (float)overlap_y;
                                value = strips[top] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            if (left && x < overlap_x) {
                                size_t prior = (((size_t)frame *
                                    (size_t)y_axis->length + (size_t)y) *
                                    (size_t)x_axis->length +
                                    (size_t)(x_axis->length - overlap_x + x)) *
                                    3 + (size_t)channel;
                                float alpha = (float)x / (float)overlap_x;
                                value = left[prior] * (1.0f - alpha) +
                                        value * alpha;
                            }
                            size_t destination = (((size_t)frame *
                                (size_t)full_h +
                                (size_t)(y_axis->starts[tile_y] + y)) *
                                (size_t)full_w +
                                (size_t)(x_axis->starts[tile_x] + x)) * 3 +
                                (size_t)channel;
                            rgb[destination] = value;
                        }
            if (tile_y + 1 < y_axis->count) {
                /* Cache this tile's bottom max_overlap raw (unblended) rows so
                 * the band below can read rows [length - overlap, length). */
                for (int frame = 0; frame < frame_count; frame++) {
                    const float *rows = current +
                        (((size_t)frame * (size_t)y_axis->length +
                          (size_t)(y_axis->length - max_overlap)) *
                         (size_t)x_axis->length * 3);
                    float *slot = strips + (size_t)tile_x * strip_slot +
                        (size_t)frame * (size_t)max_overlap *
                        (size_t)x_axis->length * 3;
                    memcpy(slot, rows, (size_t)max_overlap *
                           (size_t)x_axis->length * 3 * sizeof(*slot));
                }
            }
            left_tile = current; /* provider keeps it alive until the next call */
        }
    provide(opaque, -1, -1, NULL); /* release the tiles still held */
    output->frames = frame_count;
    output->height = full_h;
    output->width = full_w;
    output->rgb = rgb;
    return 1;
}

/* One temporal window decoded band by band (see decode_stream). */
static int decoder_decode_chunk_streamed(h3_video_vae_decoder *decoder,
                                         const float *normalized_latent,
                                         int latent_time, int chunk,
                                         h3_video_frames *output,
                                         char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (!decoder || !normalized_latent || !output ||
        latent_time < CHUNK_LATENT_TIME || chunk < 0 ||
        chunk > (latent_time - CHUNK_LATENT_TIME) / 5) {
        fail(error, error_size, "invalid streamed chunk video VAE arguments");
        return 0;
    }
    streamed_tile_source source;
    memset(&source, 0, sizeof(source));
    source.decoder = decoder;
    source.normalized_latent = normalized_latent;
    source.latent_time = latent_time;
    source.chunk = chunk;
    source.error = error;
    source.error_size = error_size;
    return h3_vae_stitch_tiles_streamed(&decoder->y_axis, &decoder->x_axis,
                                        FIRST_CHUNK_FRAMES,
                                        streamed_tile_provide, &source,
                                        output, error, error_size);
}

static size_t h3_vae_resident_weight_bytes(void) {
    size_t block = 2u * HIDDEN * HIDDEN + 3u * INNER * 3u * HIDDEN +
                   INNER * HIDDEN + 2u * FFN * HIDDEN +
                   (size_t)INNER * 3u + INNER + FFN * 2u + FFN + 4u * HIDDEN;
    size_t edge = (size_t)LATENT_CHANNELS * HIDDEN + HIDDEN +
                  (size_t)REGISTERS * HIDDEN + 2u * HIDDEN +
                  (size_t)OUTPUT_PATCH * HIDDEN + OUTPUT_PATCH +
                  (size_t)LATENT_CHANNELS * OUTPUT_PATCH + LATENT_CHANNELS;
    return LAYERS * block + edge;
}

static size_t h3_vae_activation_bytes(uint64_t patches, uint64_t sequence) {
    return (size_t)(patches * (LATENT_CHANNELS + HIDDEN) +
                    sequence * (2u * HIDDEN + INNER * 3u + INNER * 4u + HIDDEN +
                                FFN * 2u + FFN + OUTPUT_PATCH) +
                    2u * sequence * ROPE_HALF);
}

int h3_vae_lowmem_peak(int latent_height, int latent_width, int latent_time,
                       h3_vae_lowmem_peak_info *peak) {
    if (!peak || latent_height < 1 || latent_width < 1 || latent_time < 1)
        return 0;
    int pixel_h = latent_height * SPATIAL_RATIO;
    int pixel_w = latent_width * SPATIAL_RATIO;
    int tile_pixels = configured_tile_pixels(pixel_h, pixel_w);
    char error[256];
    tile_axis y_axis, x_axis;
    if (!tile_axis_build(pixel_h, tile_pixels, &y_axis, error,
                         sizeof(error)) ||
        !tile_axis_build(pixel_w, tile_pixels, &x_axis, error,
                         sizeof(error))) return 0;
    uint64_t latent_tiles_h = (uint64_t)y_axis.length / SPATIAL_RATIO;
    uint64_t latent_tiles_w = (uint64_t)x_axis.length / SPATIAL_RATIO;
    uint64_t patches = (uint64_t)CHUNK_LATENT_TIME * latent_tiles_h *
                       latent_tiles_w;
    uint64_t sequence = patches + SUFFIX;
    uint64_t frame_elements = (uint64_t)pixel_h * (uint64_t)pixel_w * 3;
    int max_overlap = 0;
    for (int index = 1; index < y_axis.count; index++)
        if (y_axis.overlaps[index - 1] > max_overlap)
            max_overlap = y_axis.overlaps[index - 1];
    peak->tile_count_x = x_axis.count;
    peak->tile_count_y = y_axis.count;
    peak->tile_pixels = y_axis.length;
    peak->window_frames = FIRST_CHUNK_FRAMES;
    peak->resident_weights_bytes = h3_vae_resident_weight_bytes();
    peak->gpu_activations_bytes = h3_vae_activation_bytes(patches, sequence);
    peak->host_window_bytes = (size_t)(FIRST_CHUNK_FRAMES * frame_elements * 4u);
    peak->host_temporal_bytes = (size_t)(5u * frame_elements * 4u);
    peak->host_strips_bytes = (size_t)((uint64_t)x_axis.count *
        (uint64_t)FIRST_CHUNK_FRAMES * (uint64_t)(max_overlap * 4u) *
        (uint64_t)x_axis.length * 3u);
    peak->host_live_tiles_bytes = (size_t)(2u * (uint64_t)y_axis.length *
        (uint64_t)x_axis.length * (uint64_t)FIRST_CHUNK_FRAMES * 3u * 4u);
    peak->host_latent_bytes = (size_t)((uint64_t)LATENT_CHANNELS *
        (uint64_t)latent_time * (uint64_t)latent_height *
        (uint64_t)latent_width * 4u);
    peak->total_bytes = peak->resident_weights_bytes +
        peak->gpu_activations_bytes + peak->host_window_bytes +
        peak->host_temporal_bytes + peak->host_strips_bytes +
        peak->host_live_tiles_bytes + peak->host_latent_bytes;
    tile_axis_free(&y_axis);
    tile_axis_free(&x_axis);
    return 1;
}
/* ---- end R23 low-memory streaming section ---- */

h3_video_vae_decoder *h3_video_vae_decoder_load(
                        const char *weight_directory,
                        const char *shader_source_path,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || latent_height < 1 ||
        latent_width < 1 || latent_height > INT32_MAX / SPATIAL_RATIO ||
        latent_width > INT32_MAX / SPATIAL_RATIO ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX) {
        fail(error, error_size, "invalid resident video VAE arguments");
        return NULL;
    }
    h3_video_vae_decoder *decoder = calloc(1, sizeof(*decoder));
    if (!decoder) {
        fail(error, error_size, "out of memory creating resident video VAE");
        return NULL;
    }
    decoder->latent_h = latent_height;
    decoder->latent_w = latent_width;
    int tile_pixels = configured_tile_pixels(
        latent_height * SPATIAL_RATIO, latent_width * SPATIAL_RATIO);
    int ok = load_latent_normalization(
        weight_directory, decoder->latent_mean, decoder->latent_std,
        error, error_size) &&
        tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                        &decoder->y_axis, error, error_size) &&
        tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                        &decoder->x_axis, error, error_size);
    if (ok && getenv("H3_PROFILE"))
        fprintf(stderr, "h3: resident video VAE tiles %dx%d at %d pixels\n",
                decoder->x_axis.count, decoder->y_axis.count, tile_pixels);
    vae_context *vae = &decoder->vae;
    if (ok) {
        vae->latent_h = decoder->y_axis.length / SPATIAL_RATIO;
        vae->latent_w = decoder->x_axis.length / SPATIAL_RATIO;
        vae->latent_t = CHUNK_LATENT_TIME;
        vae->output_frames = FIRST_CHUNK_FRAMES;
        vae->patches = (uint32_t)(CHUNK_LATENT_TIME * vae->latent_h *
                                  vae->latent_w);
        vae->sequence = vae->patches + SUFFIX;
        vae->bf16 = getenv("H3_VAE_BF16") != NULL;
        vae->weights = h3_weight_store_open(weight_directory,
                                             error, error_size);
        if (vae->weights)
            vae->gpu = h3_gpu_create(shader_source_path, error, error_size);
        if (vae->bf16)
            fprintf(stderr, "h3: video VAE decoder bf16 GEMM path enabled "
                            "(H3_VAE_BF16)\n");
        if (vae->gpu)
            h3_gpu_profile_set_label(vae->gpu, "resident video VAE decoder");
        ok = vae->weights && vae->gpu &&
             load_resident_weights(vae, progress, progress_opaque,
                                   error, error_size) &&
             prepare_rope(vae, error, error_size) &&
             allocate_activations(vae, error, error_size);
    }
    if (!ok) {
        h3_video_vae_decoder_free(decoder);
        return NULL;
    }
    return decoder;
}

int h3_video_vae_decoder_preview(h3_video_vae_decoder *decoder,
                        const float *normalized_latent, int latent_time,
                        h3_video_frames *output, int *output_frame_index,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !normalized_latent || !output || !output_frame_index ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5) {
        fail(error, error_size, "invalid video VAE preview arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int chunk = chunks / 2;
    int local_frame = FIRST_CHUNK_FRAMES / 2;
    int output_frames = chunks * 17 + 5;
    int global_frame = chunk * 17 + local_frame;
    if (global_frame >= output_frames) global_frame = output_frames - 1;
    int ok = decoder_decode_chunk(decoder, normalized_latent, latent_time,
                                  chunk, local_frame, output,
                                  error, error_size);
    if (ok) *output_frame_index = global_frame;
    return ok;
}

int h3_video_vae_decoder_decode_stream(h3_video_vae_decoder *decoder,
                        const float *normalized_latent, int latent_time,
                        h3_video_frame_sink sink, void *sink_opaque,
                        char *error, size_t error_size) {
    if (error && error_size) error[0] = '\0';
    if (!decoder || !normalized_latent || !sink ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5) {
        fail(error, error_size, "invalid streaming video VAE decode arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int pixel_h = decoder->latent_h * SPATIAL_RATIO;
    int pixel_w = decoder->latent_w * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    float *temporal_overlap = malloc(5 * frame_elements *
                                     sizeof(*temporal_overlap));
    if (!temporal_overlap) {
        fail(error, error_size, "out of memory for streaming video overlap");
        return 0;
    }
    int ok = 1;
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        ok = h3_vae_lowmem_enabled()
            ? decoder_decode_chunk_streamed(decoder, normalized_latent,
                                            latent_time, chunk, &decoded,
                                            error, error_size)
            : decoder_decode_chunk(decoder, normalized_latent, latent_time,
                                   chunk, -1, &decoded, error, error_size);
        if (!ok) break;
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        /* The canonical assembly writes 17 frames per chunk (its first 5 are
           the blend-in frames) and the final tail of 5 at the end, i.e.
           chunks*17+5 frames overall.  Emitting the full 22-frame window here
           overran every consumer that sizes its buffer by chunks*17+5 (the
           resident decoder path crashed with SIGSEGV in the frame collector). */
        if (sink(sink_opaque, decoded.rgb, 17, pixel_h, pixel_w)) {
            h3_video_frames_free(&decoded);
            fail(error, error_size, "streaming video frame sink failed");
            ok = 0;
            break;
        }
        memcpy(temporal_overlap, decoded.rgb + 17 * frame_elements,
               5 * frame_elements * sizeof(*temporal_overlap));
        h3_video_frames_free(&decoded);
    }
    if (ok && sink(sink_opaque, temporal_overlap, 5, pixel_h, pixel_w)) {
        fail(error, error_size, "streaming video frame sink failed");
        ok = 0;
    }
    free(temporal_overlap);
    return ok;
}

static int decoder_collect_window(void *opaque, const float *rgb, int frames,
                                  int height, int width) {
    float **collector = (float **)opaque;
    size_t bytes = (size_t)frames * (size_t)height * (size_t)width * 3 *
                   sizeof(*rgb);
    memcpy(*collector, rgb, bytes);
    *collector += (size_t)frames * (size_t)height * (size_t)width * 3;
    return 0;
}

int h3_video_vae_decoder_decode(h3_video_vae_decoder *decoder,
                        const float *normalized_latent, int latent_time,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!decoder || !normalized_latent || !output ||
        latent_time < CHUNK_LATENT_TIME || (latent_time - 2) % 5) {
        fail(error, error_size, "invalid resident video VAE decode arguments");
        return 0;
    }
    int chunks = (latent_time - 2) / 5;
    int output_frames = chunks * 17 + 5;
    int pixel_h = decoder->latent_h * SPATIAL_RATIO;
    int pixel_w = decoder->latent_w * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    float *final_rgb = malloc(output_frames * frame_elements *
                              sizeof(*final_rgb));
    if (!final_rgb) {
        fail(error, error_size, "out of memory retaining decoded video frames");
        return 0;
    }
    float *cursor = final_rgb;
    int ok = h3_video_vae_decoder_decode_stream(decoder, normalized_latent,
        latent_time, decoder_collect_window, &cursor, error, error_size);
    if (ok) {
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(decoder->vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    if (!ok) h3_video_frames_free(output);
    return ok;
}

void h3_video_vae_decoder_free(h3_video_vae_decoder *decoder) {
    if (!decoder) return;
    cleanup(&decoder->vae);
    tile_axis_free(&decoder->y_axis);
    tile_axis_free(&decoder->x_axis);
    free(decoder);
}

static int decode_chunked(const char *weight_directory,
                          const char *shader_source_path,
                          const float *normalized_latent, int latent_time,
                          int latent_height, int latent_width,
                          const float *latent_mean, const float *latent_std,
                          int tile_pixels,
                          h3_video_vae_progress progress, void *progress_opaque,
                          h3_video_frames *output, char *error,
                          size_t error_size) {
    tile_axis y_axis, x_axis;
    memset(&y_axis, 0, sizeof(y_axis));
    memset(&x_axis, 0, sizeof(x_axis));
    int ok = tile_axis_build(latent_height * SPATIAL_RATIO, tile_pixels,
                             &y_axis,
                             error, error_size) &&
             tile_axis_build(latent_width * SPATIAL_RATIO, tile_pixels,
                             &x_axis,
                             error, error_size);
    if (!ok) {
        tile_axis_free(&y_axis); tile_axis_free(&x_axis);
        return 0;
    }
    if (getenv("H3_PROFILE"))
        fprintf(stderr, "h3: video VAE tiles %dx%d at %d pixels\n",
                x_axis.count, y_axis.count, tile_pixels);
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.latent_h = y_axis.length / SPATIAL_RATIO;
    vae.latent_w = x_axis.length / SPATIAL_RATIO;
    vae.latent_t = CHUNK_LATENT_TIME;
    vae.output_frames = FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * vae.latent_h * vae.latent_w);
    vae.sequence = vae.patches + SUFFIX;
    vae.bf16 = getenv("H3_VAE_BF16") != NULL;
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (vae.weights)
        vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (vae.gpu)
        h3_gpu_profile_set_label(vae.gpu, "video VAE decoder");
    if (vae.bf16)
        fprintf(stderr, "h3: video VAE decoder bf16 GEMM path enabled "
                        "(H3_VAE_BF16)\n");
    ok = vae.weights && vae.gpu &&
         load_resident_weights(&vae, progress, progress_opaque,
                               error, error_size) &&
         prepare_rope(&vae, error, error_size) &&
         allocate_activations(&vae, error, error_size);
    int tile_count = y_axis.count * x_axis.count;
    int chunks = (latent_time - 2) / 5;
    int output_frames = chunks * 17 + 5;
    int pixel_h = latent_height * SPATIAL_RATIO;
    int pixel_w = latent_width * SPATIAL_RATIO;
    size_t frame_elements = (size_t)pixel_h * (size_t)pixel_w * 3;
    size_t output_elements = (size_t)output_frames * frame_elements;
    float *final_rgb = ok ? malloc(output_elements * sizeof(*final_rgb)) : NULL;
    float *temporal_overlap = ok ? malloc(5 * frame_elements *
                                          sizeof(*temporal_overlap)) : NULL;
    if (ok && (!final_rgb || !temporal_overlap)) {
        fail(error, error_size, "out of memory retaining decoded video frames");
        ok = 0;
    }
    for (int chunk = 0; chunk < chunks && ok; chunk++) {
        float **tiles = calloc((size_t)tile_count, sizeof(*tiles));
        if (!tiles) {
            fail(error, error_size, "out of memory retaining video VAE tiles");
            ok = 0;
            break;
        }
        for (int tile_y = 0; tile_y < y_axis.count && ok; tile_y++)
            for (int tile_x = 0; tile_x < x_axis.count && ok; tile_x++) {
                float *input = extract_latent_tile(normalized_latent,
                    latent_time, latent_height, latent_width, chunk * 5,
                    y_axis.starts[tile_y] / SPATIAL_RATIO,
                    x_axis.starts[tile_x] / SPATIAL_RATIO,
                    CHUNK_LATENT_TIME, vae.latent_h, vae.latent_w,
                    error, error_size);
                if (!input) {
                    ok = 0;
                    break;
                }
                free_tensor(&vae.latent);
                ok = prepare_input(&vae, input, latent_mean, latent_std,
                                   error, error_size) &&
                     run_resident_tile(&vae, error, error_size);
                free(input);
                if (!ok) break;
                h3_video_frames tile;
                memset(&tile, 0, sizeof(tile));
                ok = unpack_frames(&vae, &tile, error, error_size);
                if (ok) {
                    int index = tile_y * x_axis.count + tile_x;
                    tiles[index] = tile.rgb;
                }
            }
        h3_video_frames decoded;
        memset(&decoded, 0, sizeof(decoded));
        if (ok) ok = h3_vae_stitch_tiles(tiles, &y_axis, &x_axis,
                                  FIRST_CHUNK_FRAMES, &decoded,
                                  error, error_size);
        for (int index = 0; index < tile_count; index++) free(tiles[index]);
        free(tiles);
        if (!ok) {
            h3_video_frames_free(&decoded);
            break;
        }
        if (chunk) for (int frame = 0; frame < 5; frame++) {
            float alpha = (float)frame / 5.0f;
            size_t base = (size_t)frame * frame_elements;
            for (size_t index = 0; index < frame_elements; index++)
                decoded.rgb[base + index] = temporal_overlap[base + index] *
                    (1.0f - alpha) + decoded.rgb[base + index] * alpha;
        }
        memcpy(final_rgb + (size_t)chunk * 17 * frame_elements,
               decoded.rgb, 17 * frame_elements * sizeof(*final_rgb));
        memcpy(temporal_overlap, decoded.rgb + 17 * frame_elements,
               5 * frame_elements * sizeof(*temporal_overlap));
        h3_video_frames_free(&decoded);
    }
    if (ok) {
        memcpy(final_rgb + (size_t)chunks * 17 * frame_elements,
               temporal_overlap, 5 * frame_elements * sizeof(*final_rgb));
        output->frames = output_frames;
        output->height = pixel_h;
        output->width = pixel_w;
        output->rgb = final_rgb;
        final_rgb = NULL;
        ok = h3_gpu_get_stats(vae.gpu, &output->gpu_stats);
    }
    free(final_rgb);
    free(temporal_overlap);
    cleanup(&vae);
    tile_axis_free(&y_axis); tile_axis_free(&x_axis);
    return ok;
}

void h3_video_frames_free(h3_video_frames *frames) {
    if (!frames) return;
    free(frames->rgb);
    memset(frames, 0, sizeof(*frames));
}

int h3_video_vae_decode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *normalized_latent, int latent_time,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        h3_video_frames *output,
                        char *error, size_t error_size) {
    if (output) memset(output, 0, sizeof(*output));
    if (error && error_size) error[0] = '\0';
    if (!weight_directory || !shader_source_path || !normalized_latent ||
        !output || latent_time < 2 ||
        (latent_time != 2 && (latent_time < CHUNK_LATENT_TIME ||
                              (latent_time - 2) % 5)) ||
        latent_height < 1 || latent_width < 1 ||
        (uint64_t)(unsigned)latent_height * (uint64_t)(unsigned)latent_width >
            UINT32_MAX ||
        (uint32_t)(latent_height * latent_width) >
            (UINT32_MAX - SUFFIX) / CHUNK_LATENT_TIME) {
        fail(error, error_size, "invalid first-chunk video VAE arguments");
        return 0;
    }
    vae_context vae;
    memset(&vae, 0, sizeof(vae));
    vae.latent_h = latent_height;
    vae.latent_w = latent_width;
    vae.latent_t = latent_time;
    vae.output_frames = latent_time == 2 ? 5 : FIRST_CHUNK_FRAMES;
    vae.patches = (uint32_t)(CHUNK_LATENT_TIME * latent_height * latent_width);
    vae.sequence = vae.patches + SUFFIX;
    float latent_mean[LATENT_CHANNELS], latent_std[LATENT_CHANNELS];
    if (!load_latent_normalization(weight_directory, latent_mean, latent_std,
                                   error, error_size)) return 0;
    int tile_pixels = configured_tile_pixels(
        latent_height * SPATIAL_RATIO, latent_width * SPATIAL_RATIO);
    if (latent_time == 2 &&
        (latent_height > TILE_PIXELS / SPATIAL_RATIO ||
         latent_width > TILE_PIXELS / SPATIAL_RATIO)) {
        fail(error, error_size,
             "the two-token diagnostic VAE path supports one spatial tile");
        return 0;
    }
    if (latent_time > CHUNK_LATENT_TIME ||
        latent_height > tile_pixels / SPATIAL_RATIO ||
        latent_width > tile_pixels / SPATIAL_RATIO) {
        int ok = decode_chunked(weight_directory, shader_source_path,
                                normalized_latent, latent_time, latent_height,
                                latent_width, latent_mean, latent_std,
                                tile_pixels, progress,
                                progress_opaque, output, error, error_size);
        if (!ok) h3_video_frames_free(output);
        return ok;
    }
    vae.bf16 = getenv("H3_VAE_BF16") != NULL;
    vae.weights = h3_weight_store_open(weight_directory, error, error_size);
    if (!vae.weights) return 0;
    vae.gpu = h3_gpu_create(shader_source_path, error, error_size);
    if (vae.gpu)
        h3_gpu_profile_set_label(vae.gpu, "video VAE decoder");
    if (vae.bf16)
        fprintf(stderr, "h3: video VAE decoder bf16 GEMM path enabled "
                        "(H3_VAE_BF16)\n");
    int ok = vae.gpu &&
        load_input_weights(&vae, error, error_size) &&
        prepare_input(&vae, normalized_latent, latent_mean, latent_std,
                      error, error_size) &&
        prepare_rope(&vae, error, error_size) &&
        allocate_activations(&vae, error, error_size) &&
        run_decoder(&vae, progress, progress_opaque, error, error_size) &&
        unpack_frames(&vae, output, error, error_size);
    if (!ok) h3_video_frames_free(output);
    cleanup(&vae);
    return ok;
}
