/* h3_gguf_metal.m — host side of the type-driven GGUF quant matmul backend
 * for h3.c on Metal (R4).  Mirrors ggml-metal's per-type mul_mv pipeline
 * selection (sd.cpp @ e239e4b ggml-metal-device.m): the dispatch table maps
 * each tensor's GGUF element type to a kernel in h3_shaders_iq1s.metal; an
 * unregistered type fails with an explicit error naming type id, ggml type
 * name and tensor name — never a silent fallback.
 *
 * Residency model: weights stay in their packed quant layout.  Each bound
 * tensor gets a read-only mmap of exactly its payload page span in the GGUF
 * data region; newBufferWithBytesNoCopy (deallocator:nil, ctx owns the
 * mappings) makes Metal reference those pages with zero copy.  Only
 * registered fused types (currently IQ1_S) are resident GPU quant weights.
 *
 * Oracle expansion path (NOT resident): F32(0), F16(1) and Q8_0(8) are
 * expanded to fp32 on the host per call — dequant into a temp buffer, run
 * the generic f32×f32 kernel, host temp freed at once (逐 tensor 即拋).
 * This is a correctness oracle slot for mixed-quant models, not a
 * performance path; h3_gguf_metal_weight_bytes() counts packed quant
 * payloads only, so oracle temps never masquerade as residency.
 *
 * All dispatch calls block until the GPU work completes (waitUntilCompleted);
 * the engine fast path reads h3_gguf_metal_last_output() to skip the copy
 * back.  Single-threaded use per ctx (engine worker pattern).
 *
 * Compiled WITHOUT -fobjc-arc (see Makefile rule): manual retain/release,
 * create-rule ownership balanced through the goto cleanup paths below.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "h3_gguf_metal.h"
#include "scripts/iq1s_grid_gpu.h"

#include <fcntl.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define H3_F32_TYPE   0u
#define H3_F16_TYPE   1u
#define H3_Q8_0_TYPE  8u
#define H3_IQ1S_TYPE 19u

#define H3_KERNEL_IQ1S   H3_GGUF_KERNEL_IQ1S
#define H3_KERNEL_ORACLE H3_GGUF_KERNEL_ORACLE

/* ---- type -> kernel registry (mirrors ggml-metal type_traits rows) ---- */
static const uint32_t h3_gguf_registered_types[] = {
    /* declared slots with implemented kernels; every other ggml type id —
       including the iq1_m(29), q2_k(9), bf16(30) slots — has no kernel and
       the dispatcher errors by name. */
    H3_F32_TYPE, H3_F16_TYPE, H3_Q8_0_TYPE, H3_IQ1S_TYPE
};

const char *h3_gguf_kernel_lookup(uint32_t ggml_type) {
    if (ggml_type == H3_IQ1S_TYPE) return H3_KERNEL_IQ1S;
    for (size_t i = 0; i < sizeof(h3_gguf_registered_types) /
                        sizeof(h3_gguf_registered_types[0]); ++i) {
        if (h3_gguf_registered_types[i] == ggml_type) return H3_KERNEL_ORACLE;
    }
    return NULL;
}

/* ---- context ---- */
typedef struct {
    void *ptr;
    size_t len;
} h3_mmap_region;

struct h3_gguf_metal_weight {
    char name[128];
    char type_name[32];
    uint32_t ggml_type;
    int n;            /* output dim (GGUF dims[1]) */
    int k;            /* input dim  (GGUF dims[0]) */
    uint64_t nbytes;          /* packed quant payload bytes */
    uint64_t buffer_offset;   /* payload start inside `buffer` */
    id<MTLBuffer> buffer;     /* noCopy buffer over a mmap page span (+1) */
};

/* Not in this SDK's Metal headers (macOS 27.x): declare an optional-protocol
   shim so the guarded reclaim call below compiles warning-free.  MTLDevice is
   a protocol, not a class, so we cannot category it — the call site casts to
   id and guards with respondsToSelector (no-op if the driver lacks it). */
@protocol H3MTLDeviceReclaim
- (void)reclaim;
@end

struct h3_gguf_metal_ctx {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pipe_iq1s;
    id<MTLComputePipelineState> pipe_oracle;
    id<MTLBuffer> grid_buffer;  /* iq1s codebook, constant buffer 4 (+1) */
    id<MTLBuffer> out_buffer;   /* grow cache for matmul outputs (+1/nil) */
    uint64_t out_capacity;      /* floats */
    id<MTLBuffer> act_buffer;   /* grow cache for activation inputs (+1/nil)
                                   R19 low-mem: per-dispatch newBufferWithBytes
                                   churn grew the IOAccelerator pool ~5GB on
                                   top of the 3.64GiB packed weights (region
                                   dump attribution 2026-12-06); a stable
                                   grow-only buffer keeps driver scratch flat. */
    uint64_t act_capacity;      /* bytes */
    uint64_t dispatch_seq;      /* reclaim cadence counter */
    uint64_t purge_calls;       /* R21 scratch-purge stats (H3_MEM_LOG) */
    uint64_t purge_bytes;
    h3_mmap_region *regions;
    size_t region_count, region_cap;
    h3_gguf_metal_weight **weights;   /* stable pointers across growth */
    size_t weight_count, weight_cap;
    double weight_bytes;              /* packed quant payloads only */
};

static void h3_gm_err(char *error, size_t error_size, const char *fmt, ...) {
    if (!error || !error_size) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(error, error_size, fmt, ap);
    va_end(ap);
}

h3_gguf_metal_ctx *h3_gguf_metal_ctx_create(const char *shaders_source_path,
                                            char *error, size_t error_size) {
    @autoreleasepool {
        NSString *src_path = [NSString stringWithUTF8String:
            (shaders_source_path && shaders_source_path[0]) ?
                shaders_source_path : "h3_shaders_iq1s.metal"];
        NSString *source = [NSString stringWithContentsOfFile:src_path
                        encoding:NSUTF8StringEncoding error:nil];
        if (!source) {
            h3_gm_err(error, error_size, "cannot read Metal source '%s'",
                      src_path.UTF8String);
            return NULL;
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            h3_gm_err(error, error_size, "no Metal device available");
            return NULL;
        }

        NSError *nserr = nil;
        id<MTLLibrary> library =
            [device newLibraryWithSource:source options:nil error:&nserr];
        if (!library) {
            h3_gm_err(error, error_size, "Metal compile failed for '%s': %s",
                      src_path.UTF8String,
                      (nserr ? nserr.localizedDescription.UTF8String
                             : "unknown"));
            [device release];
            return NULL;
        }

        id<MTLFunction> fn_iq1s = [library newFunctionWithName:@H3_KERNEL_IQ1S];
        id<MTLFunction> fn_oracle = [library newFunctionWithName:@H3_KERNEL_ORACLE];
        if (!fn_iq1s || !fn_oracle) {
            h3_gm_err(error, error_size, "kernel function missing in '%s'",
                      src_path.UTF8String);
            [library release];
            [device release];
            return NULL;
        }

        NSError *pe = nil;
        id<MTLComputePipelineState> pipe_iq1s =
            [device newComputePipelineStateWithFunction:fn_iq1s error:&pe];
        if (!pipe_iq1s) {
            h3_gm_err(error, error_size, "pipeline (%s) failed: %s",
                      H3_KERNEL_IQ1S, pe.localizedDescription.UTF8String);
            [library release]; [device release];
            return NULL;
        }
        pe = nil;
        id<MTLComputePipelineState> pipe_oracle =
            [device newComputePipelineStateWithFunction:fn_oracle error:&pe];
        if (!pipe_oracle) {
            h3_gm_err(error, error_size, "pipeline (%s) failed: %s",
                      H3_KERNEL_ORACLE, pe.localizedDescription.UTF8String);
            [pipe_iq1s release]; [library release]; [device release];
            return NULL;
        }
        [fn_iq1s release];
        [fn_oracle release];

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLBuffer> grid = [device newBufferWithBytes:h3_iq1s_grid_gpu
                                 length:sizeof(h3_iq1s_grid_gpu) options:0];
        if (!queue || !grid) {
            h3_gm_err(error, error_size,
                      "queue/codebook setup failed");
            [grid release]; [pipe_oracle release]; [pipe_iq1s release];
            [library release]; [device release];
            return NULL;
        }

        h3_gguf_metal_ctx *ctx = calloc(1, sizeof(*ctx));
        if (!ctx) {
            h3_gm_err(error, error_size, "out of memory");
            [grid release]; [queue release]; [pipe_oracle release];
            [pipe_iq1s release]; [library release]; [device release];
            return NULL;
        }
        ctx->device = device;
        ctx->queue = queue;
        ctx->library = library;
        ctx->pipe_iq1s = pipe_iq1s;
        ctx->pipe_oracle = pipe_oracle;
        ctx->grid_buffer = grid;
        return ctx;
    }
}

void h3_gguf_metal_ctx_destroy(h3_gguf_metal_ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        /* noCopy buffers carry deallocator:nil — release them first, then
           drop every mmap in one place. */
        [ctx->out_buffer release];
        [ctx->act_buffer release];
        for (size_t i = 0; i < ctx->weight_count; ++i) {
            [ctx->weights[i]->buffer release];
            free(ctx->weights[i]);
        }
        free(ctx->weights);
        for (size_t i = 0; i < ctx->region_count; ++i)
            munmap(ctx->regions[i].ptr, ctx->regions[i].len);
        free(ctx->regions);
        [ctx->grid_buffer release];
        [ctx->pipe_iq1s release];
        [ctx->pipe_oracle release];
        [ctx->queue release];
        [ctx->library release];
        [ctx->device release];
        free(ctx);
    }
}

/* ---- zero-copy weight binding ---- */
const h3_gguf_metal_weight *h3_gguf_metal_weight_bind(
        h3_gguf_metal_ctx *ctx, const h3_gguf_file *store,
        const h3_gguf_tensor *tensor, char *error, size_t error_size) {
    if (!ctx || !store || !tensor) {
        h3_gm_err(error, error_size, "bind: NULL argument");
        return NULL;
    }

    uint64_t row_bytes = 0;
    if (!h3_ggml_row_bytes(tensor->ggml_type, tensor->elements, &row_bytes,
                           error, error_size)) {
        char inner[256] = "row-size error";
        if (error && error_size) snprintf(inner, sizeof(inner), "%s", error);
        /* reader message already names the type where known; guarantee the
           dispatcher-style contract: type id + tensor name always present. */
        h3_gm_err(error, error_size, "tensor '%s' (ggml type %u): %s",
                  tensor->name, tensor->ggml_type, inner);
        return NULL;
    }
    if (row_bytes != tensor->nbytes) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): payload %" PRIu64
                  " B != row-size %" PRIu64 " B", tensor->name,
                  tensor->ggml_type, tensor->type_name,
                  tensor->nbytes, row_bytes);
        return NULL;
    }
    /* R4: 1-D vectors bind as rank-1 rows (n=1); the same type kernels
       run them (out is tokens x 1). */
    if (tensor->ndim < 1 || tensor->dims[0] > UINT32_MAX ||
        (tensor->ndim >= 2 && tensor->dims[1] > UINT32_MAX) ||
        tensor->elements == 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): linear-layer geometry "
                  "required (ndim=%d)", tensor->name, tensor->ggml_type,
                  tensor->type_name, tensor->ndim);
        return NULL;
    }

    const int k = (int)tensor->dims[0];  /* GGUF order: dims[0] = input/k */
    const int n = tensor->ndim >= 2 ? (int)tensor->dims[1] : 1;

    if (tensor->ggml_type == H3_IQ1S_TYPE && (k % 256) != 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): iq1_s requires k %% 256 == 0 "
                  "(k=%d)", tensor->name, tensor->ggml_type,
                  tensor->type_name, k);
        return NULL;
    }

    /* mmap exactly this tensor's payload page span, read-only. */
    const uint64_t addr = store->data_start + tensor->offset;
    const long ps = sysconf(_SC_PAGESIZE);
    const uint64_t pa = addr & ~((uint64_t)ps - 1);
    const uint64_t head = addr - pa;
    uint64_t map_len = head + tensor->nbytes;
    map_len = (map_len + (uint64_t)ps - 1) & ~((uint64_t)ps - 1);
    if (pa + map_len > store->file_size) map_len = store->file_size - pa;

    int fd = open(store->path, O_RDONLY);
    if (fd < 0) {
        h3_gm_err(error, error_size, "tensor '%s': cannot open '%s'",
                  tensor->name, store->path);
        return NULL;
    }
    void *map = NULL;
    if (map_len) {
        map = mmap(NULL, map_len, PROT_READ, MAP_SHARED, fd, (off_t)pa);
    }
    close(fd);
    if (map == MAP_FAILED) {
        h3_gm_err(error, error_size, "tensor '%s': mmap failed at byte %" PRIu64,
                  tensor->name, addr);
        return NULL;
    }

    @autoreleasepool {
        id<MTLBuffer> buffer = map ? [ctx->device newBufferWithBytesNoCopy:map
                                     length:(NSUInteger)map_len options:0
                                     deallocator:nil]
                                   : [ctx->device newBufferWithLength:1 options:0];
        if (!buffer) {
            if (map) munmap(map, map_len);
            h3_gm_err(error, error_size,
                      "tensor '%s': newBufferWithBytesNoCopy rejected %" PRIu64
                      " B", tensor->name, map_len);
            return NULL;
        }

        if (ctx->weight_count == ctx->weight_cap) {
            size_t ncap = ctx->weight_cap ? ctx->weight_cap * 2 : 64;
            h3_gguf_metal_weight **nw =
                realloc(ctx->weights, ncap * sizeof(*nw));
            if (!nw) {
                [buffer release];
                if (map) munmap(map, map_len);
                h3_gm_err(error, error_size, "out of memory (weights)");
                return NULL;
            }
            ctx->weights = nw; ctx->weight_cap = ncap;
        }
        if (map && ctx->region_count == ctx->region_cap) {
            size_t ncap = ctx->region_cap ? ctx->region_cap * 2 : 64;
            h3_mmap_region *nr = realloc(ctx->regions, ncap * sizeof(*nr));
            if (!nr) {
                [buffer release];
                munmap(map, map_len);
                h3_gm_err(error, error_size, "out of memory (regions)");
                return NULL;
            }
            ctx->regions = nr; ctx->region_cap = ncap;
        }

        h3_gguf_metal_weight *w = calloc(1, sizeof(*w));
        if (!w) {
            [buffer release];
            if (map) munmap(map, map_len);
            h3_gm_err(error, error_size, "out of memory (weight)");
            return NULL;
        }
        snprintf(w->name, sizeof(w->name), "%s", tensor->name);
        snprintf(w->type_name, sizeof(w->type_name), "%s",
                 tensor->type_name ? tensor->type_name : "?");
        w->ggml_type = tensor->ggml_type;
        w->n = n; w->k = k; w->nbytes = tensor->nbytes;
        w->buffer_offset = head;
        w->buffer = buffer;   /* create-rule ownership: no extra retain */

        if (map) {
            ctx->regions[ctx->region_count].ptr = map;
            ctx->regions[ctx->region_count].len = map_len;
            ctx->region_count++;
        }
        ctx->weights[ctx->weight_count++] = w;
        ctx->weight_bytes += (double)tensor->nbytes;
        return w;
    }
}

const h3_gguf_metal_weight *h3_gguf_metal_weight_bind_copy(
        h3_gguf_metal_ctx *ctx, const h3_gguf_tensor *tensor,
        const void *payload, char *error, size_t error_size) {
    if (!ctx || !tensor || !payload) {
        h3_gm_err(error, error_size, "bind_copy: NULL argument");
        return NULL;
    }

    uint64_t row_bytes = 0;
    if (!h3_ggml_row_bytes(tensor->ggml_type, tensor->elements, &row_bytes,
                           error, error_size)) {
        char inner[256] = "row-size error";
        if (error && error_size) snprintf(inner, sizeof(inner), "%s", error);
        h3_gm_err(error, error_size, "tensor '%s' (ggml type %u): %s",
                  tensor->name, tensor->ggml_type, inner);
        return NULL;
    }
    if (row_bytes != tensor->nbytes) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): payload %" PRIu64
                  " B != row-size %" PRIu64 " B", tensor->name,
                  tensor->ggml_type, tensor->type_name,
                  tensor->nbytes, row_bytes);
        return NULL;
    }
    if (tensor->ndim < 1 || tensor->dims[0] > UINT32_MAX ||
        (tensor->ndim >= 2 && tensor->dims[1] > UINT32_MAX) ||
        tensor->elements == 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): linear-layer geometry "
                  "required (ndim=%d)", tensor->name, tensor->ggml_type,
                  tensor->type_name, tensor->ndim);
        return NULL;
    }

    const int k = (int)tensor->dims[0];
    const int n = tensor->ndim >= 2 ? (int)tensor->dims[1] : 1;

    if (tensor->ggml_type == H3_IQ1S_TYPE && (k % 256) != 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): iq1_s requires k %% 256 == 0 "
                  "(k=%d)", tensor->name, tensor->ggml_type,
                  tensor->type_name, k);
        return NULL;
    }

    @autoreleasepool {
        id<MTLBuffer> buffer =
            [ctx->device newBufferWithBytes:payload
                                     length:(NSUInteger)tensor->nbytes
                                     options:0];
        if (!buffer) {
            h3_gm_err(error, error_size,
                      "tensor '%s': newBufferWithBytes rejected %" PRIu64
                      " B", tensor->name, tensor->nbytes);
            return NULL;
        }

        if (ctx->weight_count == ctx->weight_cap) {
            size_t ncap = ctx->weight_cap ? ctx->weight_cap * 2 : 64;
            h3_gguf_metal_weight **nw =
                realloc(ctx->weights, ncap * sizeof(*nw));
            if (!nw) {
                [buffer release];
                h3_gm_err(error, error_size, "out of memory (weights)");
                return NULL;
            }
            ctx->weights = nw; ctx->weight_cap = ncap;
        }

        h3_gguf_metal_weight *w = calloc(1, sizeof(*w));
        if (!w) {
            [buffer release];
            h3_gm_err(error, error_size, "out of memory (weight)");
            return NULL;
        }
        snprintf(w->name, sizeof(w->name), "%s", tensor->name);
        snprintf(w->type_name, sizeof(w->type_name), "%s",
                 tensor->type_name ? tensor->type_name : "?");
        w->ggml_type = tensor->ggml_type;
        w->n = n; w->k = k; w->nbytes = tensor->nbytes;
        w->buffer_offset = 0;   /* fresh copy, payload starts at buffer byte 0 */
        w->buffer = buffer;     /* create-rule ownership: no extra retain */

        ctx->weights[ctx->weight_count++] = w;
        ctx->weight_bytes += (double)tensor->nbytes;
        return w;
    }
}

/* ---- oracle expansion (host, fp32, temporary — NOT resident) ---- */
static float h3_gm_f16_to_f32(uint16_t bits) {
    const uint32_t sign = (uint32_t)(bits & 0x8000u) << 16;
    const uint32_t mag = bits & 0x7fffu;
    union { uint32_t u; float f; } cvt;
    if (mag == 0) { cvt.u = sign; return cvt.f; }
    if (mag >= 0x7c00u) {
        cvt.u = sign | 0x7f800000u | (mag == 0x7c00u ? 0u : 0x00200000u);
        return cvt.f;
    }
    if (mag < 0x0400u) {
        int shift = 1; uint32_t m = mag;
        while (!(m & 0x0400u)) { m <<= 1; ++shift; }
        cvt.u = sign | (uint32_t)(112 - shift) << 23 | (m & 0x03ffu) << 13;
        return cvt.f;
    }
    cvt.u = sign | ((((mag >> 10) & 0x1fu) + 112u) << 23) |
            ((mag & 0x03ffu) << 13);
    return cvt.f;
}

/* Expands the packed payload of an oracle-slot tensor into freshly malloc'd
   fp32 (n*k floats).  Caller frees immediately after dispatch. */
static float *h3_gm_oracle_expand(uint32_t ggml_type, const char *name,
                                  int n, int k, uint64_t nbytes,
                                  const uint8_t *payload,
                                  char *error, size_t error_size) {
    const size_t elems = (size_t)n * (size_t)k;
    float *out = malloc(elems * sizeof(float));
    if (!out) { h3_gm_err(error, error_size, "oracle expand: OOM"); return NULL; }

    switch (ggml_type) {
    case H3_F32_TYPE: {
        union { uint32_t u; float f; } cvt;
        for (size_t i = 0; i < elems; ++i) {
            memcpy(&cvt.u, payload + 4 * i, 4);
            out[i] = cvt.f;
        }
        break;
    }
    case H3_F16_TYPE:
        for (size_t i = 0; i < elems; ++i) {
            uint16_t h; memcpy(&h, payload + 2 * i, 2);
            out[i] = h3_gm_f16_to_f32(h);
        }
        break;
    case H3_Q8_0_TYPE: {   /* 34 B blocks: fp16 scale + 32 int8 values */
        size_t blk;
        for (blk = 0; blk < elems / 32; ++blk) {
            const uint8_t *b = payload + blk * 34;
            uint16_t hb; memcpy(&hb, b, 2);
            const float d = h3_gm_f16_to_f32(hb);
            for (int i = 0; i < 32; ++i)
                out[blk * 32 + i] = d * (float)(int8_t)b[2 + i];
        }
        if (elems % 32 != 0 || (elems / 32) * 34 != nbytes) {
            free(out);
            h3_gm_err(error, error_size,
                      "oracle expand q8_0: trailing bytes in tensor '%s'",
                      name);
            return NULL;
        }
        break;
    }
    default:
        free(out);
        h3_gm_err(error, error_size, "oracle expand: type %u not expandable",
                  ggml_type);
        return NULL;
    }
    return out;
}

/* ---- dispatcher ---- */
int h3_dit_mm_gguf(h3_gguf_metal_ctx *ctx,
                   const h3_gguf_metal_weight *weight,
                   const float *activations, int tokens,
                   float *dst, char *error, size_t error_size) {
    if (!ctx || !weight || !activations || tokens <= 0) {
        h3_gm_err(error, error_size, "dispatch: NULL/invalid argument");
        return 0;
    }

    const char *kernel = h3_gguf_kernel_lookup(weight->ggml_type);
    if (getenv("H3_DISPATCH_TRACE"))
        fprintf(stderr, "[trace] dispatch name='%s' type=%u n=%d k=%d "
                "nbytes=%" PRIu64 " kernel=%s dst=%p\n", weight->name,
                weight->ggml_type, weight->n, weight->k, weight->nbytes,
                kernel ? kernel : "(null)", (void *)dst);
    if (!kernel) {
        h3_gm_err(error, error_size,
                  "no GGUF Metal kernel for ggml type %u (%s) on tensor '%s' "
                  "(registered: 19 iq1_s fused; 0/1/8 fp32-expansion oracle)",
                  weight->ggml_type, weight->type_name, weight->name);
        return 0;
    }
    const int oracle = (strcmp(kernel, H3_KERNEL_ORACLE) == 0);

    const int n = weight->n, k = weight->k;

    @autoreleasepool {
        int ok = 0;
        id<MTLBuffer> act_buffer = nil;
        id<MTLBuffer> wbuf_used = nil;   /* +1 only on the oracle path */
        id<MTLCommandBuffer> cmdbuf = nil;   /* autoreleased: never released */
        id<MTLComputeCommandEncoder> enc = nil;
        float *tmp_expand = NULL;

        /* R19 low-mem grow-cache (see ctx field notes): one reused activation
           buffer instead of per-dispatch newBufferWithBytes churn. */
        const uint64_t act_bytes = (uint64_t)tokens * k * sizeof(float);
        if (ctx->act_capacity < act_bytes) {
            [ctx->act_buffer release];
            ctx->act_buffer = nil;
            ctx->act_buffer = [ctx->device newBufferWithLength:
                        (NSUInteger)act_bytes options:0];
            if (!ctx->act_buffer) {
                ctx->act_capacity = 0;
                h3_gm_err(error, error_size,
                          "activation upload failed (tokens=%d k=%d)",
                          tokens, k);
                goto cleanup;
            }
            ctx->act_capacity = act_bytes;
        }
        memcpy(ctx->act_buffer.contents, activations, (size_t)act_bytes);
        act_buffer = ctx->act_buffer;   /* borrowed: never released here */

        if (oracle) {
            /* F32/F16/Q8_0 oracle slot: copy the packed payload off the
               (already-mapped) pages, expand to fp32 on the host, upload a
               throwaway device buffer, free the host temp at once.  NOT
               part of quant residency accounting by design. */
            const size_t elems = (size_t)n * (size_t)k;
            uint8_t *packed = malloc((size_t)weight->nbytes);
            if (!packed) {
                h3_gm_err(error, error_size, "oracle: OOM (payload)");
                goto cleanup;
            }
            memcpy(packed, (const uint8_t *)weight->buffer.contents +
                           weight->buffer_offset, (size_t)weight->nbytes);
            tmp_expand = h3_gm_oracle_expand(weight->ggml_type, weight->name,
                                             n, k, weight->nbytes, packed,
                                             error, error_size);
            free(packed);
            if (!tmp_expand) goto cleanup;
            wbuf_used = [ctx->device newBufferWithBytes:tmp_expand
                                 length:(NSUInteger)(elems * sizeof(float))
                                 options:0];
            free(tmp_expand); tmp_expand = NULL;   /* 即拋 */
            if (!wbuf_used) {
                h3_gm_err(error, error_size, "oracle upload failed (n=%d k=%d)",
                          n, k);
                goto cleanup;
            }
        }

        const uint64_t out_floats = (uint64_t)tokens * (uint64_t)n;
        if (ctx->out_capacity < out_floats) {
            [ctx->out_buffer release];
            ctx->out_buffer = nil;
            ctx->out_buffer = [ctx->device newBufferWithLength:
                               (NSUInteger)(out_floats * sizeof(float)) options:0];
            ctx->out_capacity = ctx->out_buffer ? out_floats : 0;
            if (!ctx->out_buffer) {
                h3_gm_err(error, error_size, "output alloc failed (%" PRIu64 " B)",
                          out_floats * (uint64_t)sizeof(float));
                goto cleanup;
            }
        }

        cmdbuf = [ctx->queue commandBuffer];
        if (!cmdbuf) {
            h3_gm_err(error, error_size, "no command buffer");
            goto cleanup;
        }
        enc = [cmdbuf computeCommandEncoder];
        if (!enc) {
            h3_gm_err(error, error_size, "no compute encoder");
            goto cleanup;
        }

        if (oracle) {
            struct h3_mm_f32_args { int n, k, tokens; uint64_t nb01; } args =
                { n, k, tokens, (uint64_t)k * (uint64_t)sizeof(float) };
            [enc setComputePipelineState:ctx->pipe_oracle];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:wbuf_used offset:0 atIndex:1];
            [enc setBuffer:act_buffer offset:0 atIndex:2];
            [enc setBuffer:ctx->out_buffer offset:0 atIndex:3];
            /* oracle kernel tiles 8 rows x 8 tokens per 64-thread group */
            [enc dispatchThreadgroups:
                    MTLSizeMake((NSUInteger)((n + 7) / 8),
                                (NSUInteger)((tokens + 7) / 8), 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            struct h3_mm_iq1s_args { int n, k, tokens; uint64_t nb01; } args =
                { n, k, tokens, (uint64_t)(k / 256) * 50u };
            [enc setComputePipelineState:ctx->pipe_iq1s];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weight->buffer offset:(NSUInteger)weight->buffer_offset
                    atIndex:1];
            [enc setBuffer:act_buffer offset:0 atIndex:2];
            [enc setBuffer:ctx->out_buffer offset:0 atIndex:3];
            [enc setBuffer:ctx->grid_buffer offset:0 atIndex:4];
            /* 8 output rows per threadgroup (2 simdgroups x 4 rows), grid.y
               = tokens — same tiling as ggml-metal mul_mv non-split.
               dispatchThreadgroups carries the threadgroup size; there is
               no separate threads-per-threadgroup encoder setter. */
            [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, (NSUInteger)tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        enc = nil;
        [cmdbuf commit];
        [cmdbuf waitUntilCompleted];
        if (cmdbuf.error) {
            h3_gm_err(error, error_size, "GPU dispatch failed: %s",
                      cmdbuf.error.localizedDescription.UTF8String);
            goto cleanup;
        }

        if (dst)
            memcpy(dst, ctx->out_buffer.contents,
                   (size_t)(out_floats * sizeof(float)));
        /* R22 A/B FACT: per-matmul purge here is neutral-negative (7120MB vs
           6911MB engine-site-only, same day) — discard->rewrite churn costs
           more than it frees at this granularity. Purge stays at engine
           command-window boundaries (h3_dit.c sites), where buffers are idle
           until the next window. */
        /* R19 low-mem: region-dump attribution (2026-12-06) showed peak
           8758MB with 8679MB in IOAccelerator — the driver coalesces freed
           dispatch scratch into a private pool far slower than we churn it.
           Ask the device to reclaim every 8 dispatches (stability > speed);
           H3_METAL_RECLAIM=off disables for perf experiments;
           H3_METAL_RECLAIM_N=<n> retunes the cadence (default 8). */
        uint64_t reclaim_cadence = 8;
        {
            const char *rn = getenv("H3_METAL_RECLAIM_N");
            if (rn) {
                long v = strtol(rn, NULL, 10);
                if (v >= 1) reclaim_cadence = (uint64_t)v;
            }
        }
        if (++ctx->dispatch_seq % reclaim_cadence == 0 &&
            (!getenv("H3_METAL_RECLAIM") ||
             strcmp(getenv("H3_METAL_RECLAIM"), "off") != 0) &&
            [ctx->device respondsToSelector:@selector(reclaim)])
            [(id)ctx->device reclaim];
        ok = 1;
    cleanup:
        [wbuf_used release];
        /* act_buffer is the ctx grow-cache — deliberately not released */
        if (tmp_expand) free(tmp_expand);
        return ok;
    }
}

const float *h3_gguf_metal_last_output(const h3_gguf_metal_ctx *ctx) {
    if (!ctx || !ctx->out_buffer) return NULL;
    return (const float *)ctx->out_buffer.contents;
}

double h3_gguf_metal_weight_bytes(const h3_gguf_metal_ctx *ctx) {
    return ctx ? ctx->weight_bytes : 0.0;
}

size_t h3_gguf_metal_weight_count(const h3_gguf_metal_ctx *ctx) {
    return ctx ? ctx->weight_count : 0;
}

/* R21 low-mem scratch purge (MI-04), called by the engine at DiT chunk
   boundaries (h3_gpu_continue / streamed-block submit sites in h3_dit.c).
   Between matmul dispatches the grow-cache act/out buffers sit idle at
   their grow-high capacity; their contents are always fully rewritten
   before anything reads them again (activations are memcpy'd in fresh;
   outputs are kernel-written in full and read back only after
   waitUntilCompleted), so marking them MTLPurgeableStateEmpty is safe even
   if the system discards the pages at once — the next write faults fresh
   ones.  The 3.64 GiB packed weight residency buffers are never marked.
   H3_METAL_PURGE=off disables the call (A/B kill-switch); a driver without
   purgeable support degrades to a no-op via the respondsToSelector guard. */
void h3_gguf_metal_scratch_purge(h3_gguf_metal_ctx *ctx) {
    if (!ctx) return;                        /* non-GGUF engine: no-op */
    const char *purge_env = getenv("H3_METAL_PURGE");
    if (purge_env && strcmp(purge_env, "off") == 0) return;
    uint64_t marked = 0;
    @autoreleasepool {
        id<MTLBuffer> scratch[2];
        scratch[0] = ctx->act_buffer;        /* borrowed refs: ctx owns */
        scratch[1] = ctx->out_buffer;
        for (int i = 0; i < 2; i++) {
            id<MTLBuffer> buf = scratch[i];
            if (!buf) continue;
            if (![buf respondsToSelector:@selector(setPurgeableState:)])
                continue;                    /* driver lacks purgeable */
            if ([buf setPurgeableState:MTLPurgeableStateEmpty] ==
                    MTLPurgeableStateEmpty)
                marked += (uint64_t)[buf length];
        }
    }
    ctx->purge_calls++;
    ctx->purge_bytes += marked;
    if (getenv("H3_MEM_LOG"))
        fprintf(stderr, "[gguf_scratch_purge] call=%llu marked=%" PRIu64
                        " MiB cumulative=%" PRIu64 " MiB\n",
                (unsigned long long)ctx->purge_calls,
                marked >> 20ULL, ctx->purge_bytes >> 20ULL);
}
