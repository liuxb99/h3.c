#include <limits.h>
#include <math.h>
#include "h3_lora.h"

#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Accelerate/Accelerate.h>
#include <stdarg.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "h3_safetensors.h"

typedef struct {
    char *weight;               /* engine weight name, e.g. blocks.0.attn.qkv_proj.weight */
    const h3_st_tensor *a;      /* rank x cols */
    const h3_st_tensor *b;      /* rows x rank */
} h3_lora_target;

struct h3_lora {
    h3_st_header header;
    h3_lora_target *targets;
    size_t count;
    float strength;
};

static void fail(char *error, size_t error_size, const char *format, ...) {
    if (!error || error_size == 0) return;
    va_list args;
    va_start(args, format);
    vsnprintf(error, error_size, format, args);
    va_end(args);
}

static double now_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float to_f32(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float out;
    memcpy(&out, &bits, sizeof out);
    return out;
}

static inline uint16_t from_f32(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof bits);
    /* Round-to-nearest-even so the fold matches a bf16 merge in torch. */
    uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)((bits + rounding) >> 16);
}

/* Read one adapter tensor as row-major F32. */
static float *read_f32(const h3_st_header *header, const h3_st_tensor *tensor,
                       char *error, size_t error_size) {
    size_t elements = (size_t)h3_st_tensor_elements(tensor);
    size_t bytes = elements * h3_dtype_size(tensor->dtype);
    void *raw = malloc(bytes);
    float *out = malloc(elements * sizeof *out);
    if (!raw || !out) {
        free(raw);
        free(out);
        fail(error, error_size, "out of memory reading LoRA tensor %s",
             tensor->name);
        return NULL;
    }
    if (h3_st_read_data(header, tensor, raw, bytes, error, error_size) != 1) {
        free(raw);
        free(out);
        return NULL;
    }
    switch (tensor->dtype) {
    case H3_DTYPE_BF16:
        for (size_t i = 0; i < elements; i++)
            out[i] = to_f32(((const uint16_t *)raw)[i]);
        break;
    case H3_DTYPE_F16:
        for (size_t i = 0; i < elements; i++) {
            uint16_t half = ((const uint16_t *)raw)[i];
            uint32_t sign = (uint32_t)(half & 0x8000u) << 16;
            uint32_t exponent = (half >> 10) & 0x1fu;
            uint32_t mantissa = half & 0x3ffu;
            uint32_t bits;
            if (exponent == 0) {
                float sub = (float)mantissa * 5.960464477539063e-8f;
                out[i] = sign ? -sub : sub;
                continue;
            } else if (exponent == 0x1f) {
                bits = sign | 0x7f800000u | (mantissa << 13);
            } else {
                bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
            }
            memcpy(&out[i], &bits, sizeof bits);
        }
        break;
    case H3_DTYPE_F32:
        memcpy(out, raw, elements * sizeof(float));
        break;
    default:
        fail(error, error_size, "LoRA tensor %s has unsupported dtype %s",
             tensor->name, h3_dtype_name(tensor->dtype));
        free(raw);
        free(out);
        return NULL;
    }
    free(raw);
    return out;
}

h3_lora *h3_lora_open(const char *path, char *error, size_t error_size) {
    if (!path || !*path) {
        fail(error, error_size, "LoRA path is empty");
        return NULL;
    }
    h3_lora *lora = calloc(1, sizeof *lora);
    if (!lora) {
        fail(error, error_size, "out of memory opening LoRA");
        return NULL;
    }
    if (h3_st_read_header(path, &lora->header, error, error_size) != 1) {
        free(lora);
        return NULL;
    }
    lora->targets = calloc(lora->header.tensor_count, sizeof *lora->targets);
    if (!lora->targets) {
        h3_st_free_header(&lora->header);
        free(lora);
        fail(error, error_size, "out of memory indexing LoRA");
        return NULL;
    }
    const char *prefix = "diffusion_model.";
    const char *suffix_a = ".lora_A.weight";
    const char *suffix_b = ".lora_B.weight";
    size_t prefix_len = strlen(prefix);
    for (size_t i = 0; i < lora->header.tensor_count; i++) {
        const h3_st_tensor *tensor = &lora->header.tensors[i];
        if (strncmp(tensor->name, prefix, prefix_len) != 0) continue;
        const char *rest = tensor->name + prefix_len;
        size_t rest_len = strlen(rest);
        int is_a = rest_len > strlen(suffix_a) &&
                   strcmp(rest + rest_len - strlen(suffix_a), suffix_a) == 0;
        int is_b = rest_len > strlen(suffix_b) &&
                   strcmp(rest + rest_len - strlen(suffix_b), suffix_b) == 0;
        if (!is_a && !is_b) continue;
        size_t tail = is_a ? strlen(suffix_a) : strlen(suffix_b);
        size_t name_len = rest_len - tail;
        h3_lora_target *slot = NULL;
        size_t full_len = name_len + strlen(".weight");
        for (size_t j = 0; j < lora->count; j++) {
            if (strlen(lora->targets[j].weight) == full_len &&
                strncmp(lora->targets[j].weight, rest, name_len) == 0 &&
                strcmp(lora->targets[j].weight + name_len, ".weight") == 0) {
                slot = &lora->targets[j];
                break;
            }
        }
        if (!slot) {
            slot = &lora->targets[lora->count];
            slot->weight = malloc(full_len + 1);
            if (!slot->weight) {
                fail(error, error_size, "out of memory indexing LoRA name");
                h3_lora_free(lora);
                return NULL;
            }
            memcpy(slot->weight, rest, name_len);
            memcpy(slot->weight + name_len, ".weight", strlen(".weight") + 1);
            lora->count++;
        }
        if (is_a) slot->a = tensor; else slot->b = tensor;
    }
    size_t complete = 0;
    for (size_t i = 0; i < lora->count; i++)
        if (lora->targets[i].a && lora->targets[i].b) complete++;
    if (complete == 0) {
        fail(error, error_size, "%s: no paired lora_A/lora_B targets", path);
        h3_lora_free(lora);
        return NULL;
    }
    const char *strength = getenv("H3_LORA_STRENGTH");
    lora->strength = strength && *strength ? (float)atof(strength) : 1.0f;
    fprintf(stderr,
            "\n[h3-lora] %s: %zu targets (%zu complete pairs), strength %.3f\n",
            path, lora->count, complete, (double)lora->strength);
    return lora;
}

void h3_lora_free(h3_lora *lora) {
    if (!lora) return;
    for (size_t i = 0; i < lora->count; i++) free(lora->targets[i].weight);
    free(lora->targets);
    h3_st_free_header(&lora->header);
    free(lora);
}

size_t h3_lora_targets(const h3_lora *lora) {
    return lora ? lora->count : 0;
}

static const h3_lora_target *find_target(const h3_lora *lora,
                                         const char *weight_name) {
    if (!lora || !weight_name) return NULL;
    for (size_t i = 0; i < lora->count; i++)
        if (strcmp(lora->targets[i].weight, weight_name) == 0 &&
            lora->targets[i].a && lora->targets[i].b)
            return &lora->targets[i];
    return NULL;
}

int h3_lora_has(const h3_lora *lora, const char *weight_name) {
    return find_target(lora, weight_name) != NULL;
}

int h3_lora_packed_shape(const h3_lora *lora, const char *weight_name,
                        uint64_t rows, uint64_t cols) {
    const h3_lora_target *p = find_target(lora,weight_name);
    const uint64_t cap = 32u * 1024u * 1024u;
    if (!p || !p->a || !p->b || !isfinite(lora->strength) ||
        p->a->ndim != 2 || p->b->ndim != 2 ||
        p->a->dtype != H3_DTYPE_BF16 || p->b->dtype != H3_DTYPE_BF16 ||
        !rows || !cols || rows > INT_MAX || cols > INT_MAX)
        return 0;
    const uint64_t rank = p->a->shape[0];
    return rank && rank <= 1024 && p->a->shape[1] == cols &&
           p->b->shape[0] == rows && p->b->shape[1] == rank &&
           cols <= cap / (rank * sizeof(float)) &&
           rows <= cap / (rank * sizeof(uint16_t));
}

int h3_lora_apply(const h3_lora *lora, h3_gpu *gpu, h3_gpu_tensor *weight,
                  const char *weight_name, uint64_t rows, uint64_t cols,
                  char *error, size_t error_size) {
    (void)gpu;
    const h3_lora_target *target = find_target(lora, weight_name);
    if (!target) return 1;
    if (target->a->ndim != 2 || target->b->ndim != 2) {
        fail(error, error_size, "%s: LoRA tensors are not matrices",
             weight_name);
        return 0;
    }
    uint64_t rank = target->a->shape[0];
    uint64_t a_cols = target->a->shape[1];
    uint64_t b_rows = target->b->shape[0];
    uint64_t b_rank = target->b->shape[1];
    if (a_cols != cols || b_rows != rows || b_rank != rank) {
        fail(error, error_size,
             "%s: LoRA geometry A=%llux%llu B=%llux%llu vs weight %llux%llu",
             weight_name, (unsigned long long)rank,
             (unsigned long long)a_cols, (unsigned long long)b_rows,
             (unsigned long long)b_rank, (unsigned long long)rows,
             (unsigned long long)cols);
        return 0;
    }
    if (rank == 0 || rows == 0 || cols == 0) return 1;
    float *a = read_f32(&lora->header, target->a, error, error_size);
    float *b = read_f32(&lora->header, target->b, error, error_size);
    if (!a || !b) {
        free(a);
        free(b);
        return 0;
    }
    size_t elements = (size_t)(rows * cols);
    uint16_t *base = malloc(elements * sizeof *base);
    if (!base) {
        free(a);
        free(b);
        fail(error, error_size, "out of memory folding %s", weight_name);
        return 0;
    }
    if (h3_gpu_tensor_read_bf16(weight, base, elements) != 1) {
        free(a);
        free(b);
        free(base);
        fail(error, error_size, "%s: cannot read base weight for the fold",
             weight_name);
        return 0;
    }
    /* Chunk the GEMM so the transient F32 delta stays ~16 MiB. */
    size_t chunk = 16u * 1024u * 1024u / (size_t)(cols * sizeof(float));
    if (chunk < 1) chunk = 1;
    if (chunk > (size_t)rows) chunk = (size_t)rows;
    float *delta = malloc(chunk * (size_t)cols * sizeof *delta);
    if (!delta) {
        free(a);
        free(b);
        free(base);
        fail(error, error_size, "out of memory folding %s", weight_name);
        return 0;
    }
    double started = now_seconds();
    float scale = lora->strength;
    for (size_t row = 0; row < (size_t)rows; row += chunk) {
        size_t span = (size_t)rows - row;
        if (span > chunk) span = chunk;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                    (int)span, (int)cols, (int)rank, scale,
                    b + row * (size_t)rank, (int)rank, a, (int)cols,
                    0.0f, delta, (int)cols);
        uint16_t *destination = base + row * (size_t)cols;
        const float *source = delta;
        size_t count = span * (size_t)cols;
        for (size_t i = 0; i < count; i++)
            destination[i] = from_f32(to_f32(destination[i]) + source[i]);
    }
    int ok = h3_gpu_tensor_write_bf16(weight, base, elements) == 1;
    double seconds = now_seconds() - started;
    free(delta);
    free(base);
    free(a);
    free(b);
    if (!ok) {
        fail(error, error_size, "%s: cannot write folded weight", weight_name);
        return 0;
    }
    if (getenv("H3_LORA_PROVENANCE")) {
        fprintf(stderr, "h3-lora: folded %s (%llux%llu, rank %llu, %.3fs)\n",
                weight_name, (unsigned long long)rows,
                (unsigned long long)cols, (unsigned long long)rank, seconds);
    }
    return 1;
}

enum { TILE=192, BAND=512 };
struct h3_lora_projection {
    float *a, *z, *bband, *dy, *b_f32;
    uint16_t *b;
    uint64_t rows, cols, rank;
    float strength;
};

void h3_lora_projection_free(h3_lora_projection *p) {
    if (!p) return;
    free(p->a); free(p->b); free(p->z); free(p->bband); free(p->dy); free(p->b_f32); free(p);
}

h3_lora_projection *h3_lora_projection_open(const h3_lora *lora,
        const char *weight_name, uint64_t rows, uint64_t cols,
        char *error, size_t error_size) {
    if (!h3_lora_packed_shape(lora,weight_name,rows,cols)) {
        fail(error,error_size,"%s: unsupported packed adapter shape or budget",weight_name);
        return NULL;
    }
    const h3_lora_target *target = find_target(lora, weight_name);
    const uint64_t rank = target->a->shape[0];
    h3_lora_projection *p = calloc(1,sizeof *p);
    if (!p) {
        fail(error,error_size,"%s: cannot allocate projection state",weight_name);
        return NULL;
    }
    p->a=read_f32(&lora->header,target->a,error,error_size);
    const size_t bytes=(size_t)(rows*rank)*sizeof(*p->b);
    p->b=malloc(bytes);
    p->z=malloc(TILE*(size_t)rank*sizeof(*p->z));
    p->bband=malloc(BAND*(size_t)rank*sizeof(*p->bband));
    p->dy=malloc(TILE*(size_t)BAND*sizeof(*p->dy));
    if (!p->a || !p->b || !p->z || !p->bband || !p->dy) {
        fail(error,error_size,"%s: cannot allocate bounded adapter staging",weight_name);
        goto error_out;
    }
    if (h3_st_read_data(&lora->header,target->b,p->b,bytes,error,error_size)!=1) goto error_out;
    const char *cache_b = getenv("H3_PACKED_LORA_B_CACHE");
    const size_t n = bytes/sizeof(*p->b);
    /* Limit one active projection to 40 MiB of widened adapter B.
     * Never expand the packed base weight, and release cached B with
     * the projection (at most two projections in a tiled MLP). */
    if (cache_b && !strcmp(cache_b,"1") && n <= (40u<<20)/sizeof(float)) {
        p->b_f32=malloc(n*sizeof(*p->b_f32));
        if (!p->b_f32) {
            fail(error,error_size,"%s: cannot allocate bounded adapter B cache",weight_name);
            goto error_out;
        }
        for (size_t i=0; i<n; ++i) p->b_f32[i]=to_f32(p->b[i]);
        free(p->b); p->b=NULL;
        free(p->bband); p->bband=NULL;
    }
    p->rows=rows; p->cols=cols; p->rank=rank; p->strength=lora->strength;
    return p;
error_out:
    h3_lora_projection_free(p);
    return NULL;
}

int h3_lora_projection_apply(h3_lora_projection *p, const char *weight_name,
        const float *x, const float *base, uint16_t *out, size_t tokens,
        char *error, size_t error_size) {
    if (!p || !x || !base || !out || !tokens) {
        fail(error,error_size,"%s: invalid packed adapter input",weight_name);
        return 0;
    }
    const double t0=now_seconds();
    const uint64_t rows=p->rows, cols=p->cols, rank=p->rank;
    const float *a=p->a;
    const uint16_t *b=p->b;
    float *z=p->z, *bband=p->bband, *dy=p->dy;
    double energy=0.0;
    for (size_t pos=0;pos<tokens;pos+=TILE) {
        const int m=(tokens-pos<TILE)?(int)(tokens-pos):TILE;
        cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,(int)rank,(int)cols,
                    1.f,x+pos*cols,(int)cols,a,(int)cols,0.f,z,(int)rank);
        for (size_t row=0;row<rows;row+=BAND) {
            const int k=(rows-row<BAND)?(int)(rows-row):BAND;
            const float *weights;
            if (p->b_f32) weights=p->b_f32+row*rank;
            else {
                for (size_t j=0;j<(size_t)k*rank;++j) bband[j]=to_f32(b[row*rank+j]);
                weights=bband;
            }
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,m,k,(int)rank,
                        p->strength,z,(int)rank,weights,(int)rank,0.f,dy,k);
            for (int tr=0;tr<m;++tr) for (int c=0;c<k;++c) {
                const float update=dy[(size_t)tr*(size_t)k+(size_t)c];
                if (!isfinite(update)) {
                    fail(error,error_size,"%s: nonfinite adapter update",weight_name);
                    return 0;
                }
                const size_t dst=(pos+(size_t)tr)*rows+row+(size_t)c;
                energy+=(double)update*update;
                out[dst]=from_f32(base[dst]+update);
            }
        }
    }
    fprintf(stderr,"\n[h3-packed-lora-probe] %s tokens=%zu rank=%llu delta_rms=%.9g sec=%.4f\n",
            weight_name,tokens,(unsigned long long)rank,sqrt(energy/((double)tokens*(double)rows)),now_seconds()-t0);
    return 1;
}

int h3_lora_add_activation_bf16(const h3_lora *lora, const char *weight_name,
        const float *x, const float *base, uint16_t *out, size_t tokens,
        uint64_t rows, uint64_t cols, char *error, size_t error_size) {
    h3_lora_projection *p=h3_lora_projection_open(lora,weight_name,rows,cols,error,error_size);
    if (!p) return 0;
    const int ok=h3_lora_projection_apply(p,weight_name,x,base,out,tokens,error,error_size);
    h3_lora_projection_free(p);
    return ok;
}
