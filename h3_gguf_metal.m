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
#define H3_Q4K_TYPE  12u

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
    if (ggml_type == H3_Q4K_TYPE) return H3_GGUF_KERNEL_Q4K;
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
    int mmap_backed;
    int n;            /* output dim (GGUF dims[1]) */
    int k;            /* input dim  (GGUF dims[0]) */
    uint64_t nbytes;          /* packed quant payload bytes */
    uint64_t buffer_offset;   /* payload start inside `buffer` */
    id<MTLBuffer> buffer;     /* noCopy buffer over a mmap page span (+1) */
};

#include <time.h>
static double gguf_walltime(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}

#ifdef H3_EXPERIMENT_GGML_MM
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
enum { H3_MM_SLOTS = 4 };
typedef struct {
    const h3_gguf_metal_weight *weight;
    struct ggml_context *ctx;
    ggml_backend_buffer_t buffer, packed_view, output_view;
    void *output_pages;
    size_t output_span;
    struct ggml_tensor *x, *y;
    struct ggml_cgraph *graph;
    int rows;
    uint64_t age;
} h3_mm_slot;
#endif

struct h3_gguf_metal_ctx {
#ifdef H3_EXPERIMENT_GGML_MM
    ggml_backend_t ref_mm;
    h3_mm_slot mm_slots[H3_MM_SLOTS];
    uint64_t mm_tick, mm_calls, mm_misses;
    int use_ref_mm, use_ref_mm_mapped;
    uint64_t mm_mapped, mm_copied_bytes;
    uint64_t mm_output_view_calls, mm_output_view_bytes;
    const float *mm_output_view;
    int use_ref_mm_output_view, use_ref_mm_input_view;
    void *mm_input_pages;
    size_t mm_input_span;
    id<MTLBuffer> mm_input_mtl;
    ggml_backend_buffer_t mm_input_view;
    uint64_t mm_input_direct_calls, mm_input_copy_bytes, mm_input_elided;
    unsigned ab_seen;
#endif
    h3_gguf_metal_dispatch_time last_dispatch;
    int timing;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pipe_iq1s;
    id<MTLComputePipelineState> pipe_q4k;
    int iq1s_tok2;
    id<MTLComputePipelineState> pipe_oracle;
    id<MTLBuffer> grid_buffer;  /* iq1s codebook, constant buffer 4 (+1) */
    id<MTLBuffer> out_buffer;   /* grow cache for matmul outputs (+1/nil) */
    id<MTLBuffer> stage_input;  /* transient shared F32 input (+1/nil) */
    size_t stage_input_count;
    uint64_t out_capacity;      /* floats */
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

        const char *tok2 = getenv("H3_PACKED_METAL_TOKEN_PAIR");
        const int use_tok2 = tok2 && !strcmp(tok2,"1");
        NSString *iq1s_name = use_tok2 ? @"h3_mm_gguf_iq1_s_f32_tok2" : @H3_KERNEL_IQ1S;
        id<MTLFunction> fn_iq1s = [library newFunctionWithName:iq1s_name];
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
                      iq1s_name.UTF8String, pe.localizedDescription.UTF8String);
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
        ctx->iq1s_tok2 = use_tok2;
        ctx->timing = getenv("H3_PACKED_STAGE_TIMING") != NULL;
#ifdef H3_EXPERIMENT_GGML_MM
        const char *mm = getenv("H3_GGUF_GGML_MM");
        ctx->use_ref_mm = mm && !strcmp(mm,"1");
        const char *mapped=getenv("H3_GGUF_GGML_MAPPED");
        ctx->use_ref_mm_mapped=ctx->use_ref_mm && mapped && !strcmp(mapped,"1");
        const char *view=getenv("H3_GGUF_GGML_OUTPUT_VIEW");
        ctx->use_ref_mm_output_view=ctx->use_ref_mm && view && !strcmp(view,"1");
        const char *input_view=getenv("H3_GGUF_GGML_INPUT_VIEW");
        ctx->use_ref_mm_input_view=ctx->use_ref_mm && input_view && !strcmp(input_view,"1");
#endif
        if (use_tok2) fprintf(stderr,"[h3-packed-iq1s-token-pair] two tokens per simdgroup dispatch\n");
        ctx->pipe_oracle = pipe_oracle;
        ctx->grid_buffer = grid;
        return ctx;
    }
}

#ifdef H3_EXPERIMENT_GGML_MM
static int ref_mm_input_pool(h3_gguf_metal_ctx *ctx) {
    if (ctx->mm_input_pages) return ctx->mm_input_mtl != nil;
    const long page=sysconf(_SC_PAGESIZE);
    const size_t span=512u*32768u*sizeof(float);
    if (page<=0 || span%(size_t)page ||
        posix_memalign(&ctx->mm_input_pages,(size_t)page,span)) return 0;
    ctx->mm_input_span=span;
    ctx->mm_input_mtl=[ctx->device newBufferWithBytesNoCopy:ctx->mm_input_pages
                  length:span options:MTLResourceStorageModeShared deallocator:nil];
    return ctx->mm_input_mtl != nil;
}
#endif

float *h3_gguf_metal_stage_input(h3_gguf_metal_ctx *ctx, size_t elements) {
    if (!ctx || ctx->stage_input || !elements ||
        elements > SIZE_MAX/sizeof(float)) return NULL;
#ifdef H3_EXPERIMENT_GGML_MM
    if (ctx->use_ref_mm_input_view) {
        if (!ref_mm_input_pool(ctx) || elements*sizeof(float)>ctx->mm_input_span)
            return NULL;
        ctx->stage_input=[ctx->mm_input_mtl retain];
    } else
#endif
    ctx->stage_input = [ctx->device newBufferWithLength:elements*sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (!ctx->stage_input) return NULL;
    void *contents = ctx->stage_input.contents;
    if (!contents) {
        h3_gguf_metal_release_stage_input(ctx);
        return NULL;
    }
    ctx->stage_input_count = elements;
    return contents;
}

/* Capacity stays bounded by one projection tile. Call only after the
   preceding matmul and its synchronous host consumer have both finished. */
float *h3_gguf_metal_retarget_stage_input(h3_gguf_metal_ctx *ctx, size_t elements) {
    if (!ctx || !ctx->stage_input || !elements ||
        elements > ctx->stage_input.length/sizeof(float)) return NULL;
    ctx->stage_input_count = elements;
    return ctx->stage_input.contents;
}

void h3_gguf_metal_release_stage_input(h3_gguf_metal_ctx *ctx) {
    if (!ctx) return;
    [ctx->stage_input release];
    ctx->stage_input = nil;
    ctx->stage_input_count = 0;
}

#ifdef H3_EXPERIMENT_GGML_MM
static void ref_mm_slot_free(h3_mm_slot *s) {
    if (s->buffer) ggml_backend_buffer_free(s->buffer);
    if (s->packed_view) ggml_backend_buffer_free(s->packed_view);
    if (s->output_view) ggml_backend_buffer_free(s->output_view);
    free(s->output_pages);
    if (s->ctx) ggml_free(s->ctx);
    memset(s,0,sizeof *s);
}

static int ref_mm_ensure_slot(h3_gguf_metal_ctx *ctx, h3_mm_slot *s,
                             const h3_gguf_metal_weight *w, int capacity) {
    const struct ggml_init_params params={4u*1024u*1024u,NULL,true};
    ref_mm_slot_free(s);
    s->ctx=ggml_init(params);
    if (!s->ctx) return 0;
    struct ggml_tensor *src=ggml_new_tensor_2d(s->ctx,GGML_TYPE_IQ1_S,w->k,w->n);
    s->x=ggml_new_tensor_2d(s->ctx,GGML_TYPE_F32,w->k,capacity);
    s->y=ggml_mul_mat(s->ctx,src,s->x);
    if (ggml_nbytes(src)!=w->nbytes || !ggml_backend_supports_op(ctx->ref_mm,s->y))
        return 0;
    s->graph=ggml_new_graph(s->ctx);
    ggml_build_forward_expand(s->graph,s->y);
    unsigned char *payload=w->buffer.contents;
    if (!payload) return 0;
    if (ctx->use_ref_mm_mapped) {
        /* Both views borrow the same already-mapped, read-only pages. Never
         * pass a partial final page or an unmanaged upload to the wrapper. */
        const long page=sysconf(_SC_PAGESIZE);
        size_t span=w->buffer.length;
        if (!w->mmap_backed || page<=0 || ((uintptr_t)payload%page) ||
            (span%page) || (w->buffer_offset%32) || w->buffer_offset>span ||
            w->nbytes>span-w->buffer_offset)
            return 0;
        ggml_backend_dev_t dev=ggml_backend_get_device(ctx->ref_mm);
        s->packed_view=ggml_backend_dev_buffer_from_host_ptr(dev,payload,span,w->nbytes);
        if (!s->packed_view ||
            ggml_backend_tensor_alloc(s->packed_view,src,payload+w->buffer_offset)!=GGML_STATUS_SUCCESS)
            return 0;
        ggml_backend_buffer_set_usage(s->packed_view,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    if (ctx->use_ref_mm_output_view) {
        /* All GGML Metal buffer types advertise non-host to generic schedulers,
           even the explicit mapped view. Own the host pages ourselves rather
           than treating an opaque backend address as a CPU pointer. */
        const long page=sysconf(_SC_PAGESIZE);
        const size_t bytes=ggml_nbytes(s->y);
        if (page<=0 || !bytes || bytes>SIZE_MAX-(size_t)page+1) return 0;
        s->output_span=(bytes+(size_t)page-1)/(size_t)page*(size_t)page;
        if (posix_memalign(&s->output_pages,(size_t)page,s->output_span))
            return 0;
        ggml_backend_dev_t dev=ggml_backend_get_device(ctx->ref_mm);
        s->output_view=ggml_backend_dev_buffer_from_host_ptr(
            dev,s->output_pages,s->output_span,bytes);
        if (!s->output_view || ggml_backend_tensor_alloc(
                s->output_view,s->y,s->output_pages)!=GGML_STATUS_SUCCESS)
            return 0;
    }
    if (ctx->use_ref_mm_input_view) {
        if (!ref_mm_input_pool(ctx) || ggml_nbytes(s->x)>ctx->mm_input_span) return 0;
        if (!ctx->mm_input_view) {
            ggml_backend_dev_t dev=ggml_backend_get_device(ctx->ref_mm);
            ctx->mm_input_view=ggml_backend_dev_buffer_from_host_ptr(
                dev,ctx->mm_input_pages,ctx->mm_input_span,ctx->mm_input_span);
        }
        if (!ctx->mm_input_view || ggml_backend_tensor_alloc(
                ctx->mm_input_view,s->x,ctx->mm_input_pages)!=GGML_STATUS_SUCCESS)
            return 0;
    }
    if (!(s->packed_view && s->output_view && ctx->mm_input_view)) {
        s->buffer=ggml_backend_alloc_ctx_tensors(s->ctx,ctx->ref_mm);
        if (!s->buffer) return 0;
    }
    if (!s->packed_view) {
        ggml_backend_tensor_set(src,payload+w->buffer_offset,0,w->nbytes);
        ctx->mm_copied_bytes+=w->nbytes;
    } else {
        if (src->buffer!=s->packed_view) return 0;
        ++ctx->mm_mapped;
    }
    s->weight=w;
    s->rows=capacity;
    return 1;
}
#endif

void h3_gguf_metal_ctx_destroy(h3_gguf_metal_ctx *ctx) {
#ifdef H3_EXPERIMENT_GGML_MM
    if (ctx && ctx->ref_mm) {
        if (ctx->use_ref_mm_input_view)
            fprintf(stderr,"[h3-ggml-mm-input-view] borrowed_calls=%llu upload_bytes_elided=%llu fallback_copy_bytes=%llu bounded_span=%zu\n",
                    (unsigned long long)ctx->mm_input_direct_calls,
                    (unsigned long long)ctx->mm_input_elided,
                    (unsigned long long)ctx->mm_input_copy_bytes,ctx->mm_input_span);
        if (ctx->use_ref_mm_output_view)
            fprintf(stderr,"[h3-ggml-mm-output-view] borrowed_calls=%llu internal_readback_bytes_elided=%llu\n",
                    (unsigned long long)ctx->mm_output_view_calls,
                    (unsigned long long)ctx->mm_output_view_bytes);
        fprintf(stderr,"[h3-ggml-mm] calls=%llu cache_misses=%llu slots=%d\n",
                (unsigned long long)ctx->mm_calls,
                (unsigned long long)ctx->mm_misses,H3_MM_SLOTS);
        fprintf(stderr,"[h3-ggml-mm-residency] mapped_slots=%llu copied_bytes=%llu\n",
                (unsigned long long)ctx->mm_mapped,(unsigned long long)ctx->mm_copied_bytes);
        for (unsigned i=0;i<H3_MM_SLOTS;++i) ref_mm_slot_free(&ctx->mm_slots[i]);
        if (ctx->mm_input_view) ggml_backend_buffer_free(ctx->mm_input_view);
        ggml_backend_free(ctx->ref_mm);
    }
#endif
    h3_gguf_metal_release_stage_input(ctx);
    if (!ctx) return;
#ifdef H3_EXPERIMENT_GGML_MM
    [ctx->mm_input_mtl release];
    free(ctx->mm_input_pages);
#endif
    @autoreleasepool {
        /* noCopy buffers carry deallocator:nil — release them first, then
           drop every mmap in one place. */
        [ctx->out_buffer release];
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
        [ctx->pipe_q4k release];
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

    if ((tensor->ggml_type == H3_IQ1S_TYPE || tensor->ggml_type == H3_Q4K_TYPE) && (k % 256) != 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): packed K-block requires k %% 256 == 0 "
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
        w->mmap_backed = map != NULL;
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

    if ((tensor->ggml_type == H3_IQ1S_TYPE || tensor->ggml_type == H3_Q4K_TYPE) && (k % 256) != 0) {
        h3_gm_err(error, error_size,
                  "tensor '%s' (ggml type %u %s): packed K-block requires k %% 256 == 0 "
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

#ifdef H3_EXPERIMENT_GGML_MM
/* Match the caller's existing packed weight and return the F32 product
 * through the same scratch. Separate slots avoid FC1/FC2 upload thrash.
 * Reuse a larger graph for a shorter terminal tile: extra inputs are
 * zeroed and no extra output is returned. */
static int ref_mm_product(h3_gguf_metal_ctx *ctx, const h3_gguf_metal_weight *w,
                          const float *x, int tokens, float *dst,
                          char *error, size_t error_size) {
    if (ctx->use_ref_mm_output_view && getenv("H3_GGUF_GGML_AB")) {
        h3_gm_err(error,error_size,"GGML output view cannot share live A/B recursion");
        return 0;
    }
    if (w->nbytes > 40u*1024u*1024u || w->k > 32768 || w->n > 32768) {
        h3_gm_err(error,error_size,"GGML MM exceeds guarded slot limits"); return 0;
    }
    const double t=ctx->timing?gguf_walltime():0;
    if (!ctx->ref_mm) ctx->ref_mm=ggml_backend_metal_init();
    if (!ctx->ref_mm) {
        h3_gm_err(error,error_size,"GGML Metal backend unavailable"); return 0;
    }
    h3_mm_slot *s=NULL, *lru=&ctx->mm_slots[0];
    for (unsigned i=0;i<H3_MM_SLOTS;++i) {
        h3_mm_slot *q=&ctx->mm_slots[i];
        if (q->weight==w) { s=q; break; }
        if (q->age<lru->age) lru=q;
    }
    if (!s) s=lru;
    if (s->weight!=w || tokens>s->rows) {
        const int capacity=(tokens+31)&~31;
        ++ctx->mm_misses;
        if (!ref_mm_ensure_slot(ctx,s,w,capacity)) {
            ref_mm_slot_free(s);
            h3_gm_err(error,error_size,"GGML MM allocation or setup failed"); return 0;
        }
    }
    s->age=++ctx->mm_tick;
    const size_t in_bytes=(size_t)w->k*tokens*sizeof(float);
    const size_t out_count=(size_t)w->n*tokens;
    const size_t out_bytes=out_count*sizeof(float);
    const float *view=NULL;
    if (ctx->use_ref_mm_output_view) {
        if (!s->output_view || !s->output_pages ||
            s->y->buffer!=s->output_view || s->y->data!=s->output_pages ||
            s->y->type!=GGML_TYPE_F32 || !ggml_is_contiguous(s->y) ||
            s->y->ne[0]!=w->n || s->y->ne[1]!=s->rows ||
            ggml_nbytes(s->y)<out_bytes || s->output_span<out_bytes) {
            h3_gm_err(error,error_size,"GGML output view lost its owned F32 span");
            return 0;
        }
        view=(const float *)s->output_pages;
    }
    if (ctx->use_ref_mm_input_view) {
        const size_t tensor_bytes=ggml_nbytes(s->x);
        if (s->x->buffer!=ctx->mm_input_view || s->x->data!=ctx->mm_input_pages ||
            !ggml_is_contiguous(s->x) || s->x->type!=GGML_TYPE_F32 ||
            s->x->ne[0]!=w->k || s->x->ne[1]!=s->rows ||
            in_bytes>tensor_bytes || tensor_bytes>ctx->mm_input_span ||
            (ctx->stage_input && x==ctx->mm_input_pages &&
             ctx->stage_input_count!=in_bytes/sizeof(float))) {
            h3_gm_err(error,error_size,"GGML input view has invalid staged extent");
            return 0;
        }
        if (x!=ctx->mm_input_pages) {
            memmove(ctx->mm_input_pages,x,in_bytes);
            ctx->mm_input_copy_bytes+=in_bytes;
        } else {
            ++ctx->mm_input_direct_calls;
            ctx->mm_input_elided+=in_bytes;
        }
        memset((unsigned char *)ctx->mm_input_pages+in_bytes,0,tensor_bytes-in_bytes);
    } else {
    ggml_backend_tensor_set(s->x,x,0,in_bytes);
    if (tokens<s->rows) {
        const size_t tail=(size_t)w->k*(s->rows-tokens)*sizeof(float);
        const int reusable=ctx->stage_input && ctx->stage_input.contents==x &&
                           ctx->stage_input.length>=in_bytes+tail;
        float *zeros=reusable ? (float *)((unsigned char *)ctx->stage_input.contents+in_bytes) :
                               calloc(1,tail);
        if (!zeros) {
            h3_gm_err(error,error_size,"GGML MM tail allocation failed"); return 0;
        }
        if (reusable) memset(zeros,0,tail);
        ggml_backend_tensor_set(s->x,zeros,in_bytes,tail);
        if (!reusable) free(zeros);
    }
    }
    if (!view && ctx->out_capacity<out_count) {
        [ctx->out_buffer release];
        ctx->out_buffer=[ctx->device newBufferWithLength:out_count*sizeof(float) options:0];
        ctx->out_capacity=ctx->out_buffer?out_count:0;
    }
    if (!view && !ctx->out_buffer) {
        h3_gm_err(error,error_size,"GGML MM output scratch allocation failed"); return 0;
    }
    const double submit=ctx->timing?gguf_walltime():0;
    if (ggml_backend_graph_compute(ctx->ref_mm,s->graph)!=GGML_STATUS_SUCCESS) {
        h3_gm_err(error,error_size,"GGML Metal graph execution failed"); return 0;
    }
    if (ctx->timing) ctx->last_dispatch=(h3_gguf_metal_dispatch_time){
        .setup_s=submit-t,.wait_s=gguf_walltime()-submit,.device_s=0,.device_valid=0};
    if (view) {
        /* graph_compute above synchronizes. The caller must finish reading
           before reentering the dispatcher, which can replace this graph. */
        ctx->mm_output_view=view;
        ++ctx->mm_output_view_calls;
        ctx->mm_output_view_bytes+=out_bytes;
    } else ggml_backend_tensor_get(s->y,ctx->out_buffer.contents,0,out_bytes);
    if (getenv("H3_GGUF_GGML_AB") && strstr(w->name,"diffusion_model.blocks.0.")) {
        const char *ops[]={"attn.qkv_proj.weight","attn.out_proj.weight","mlp.fc1.weight","mlp.fc2.weight"};
        for (unsigned i=0;i<sizeof ops/sizeof *ops;++i) {
            if ((ctx->ab_seen&(1u<<i)) || !strstr(w->name,ops[i])) continue;
            float *candidate=malloc(out_count*sizeof(float));
            if (!candidate) {
                h3_gm_err(error,error_size,"GGML live A/B scratch allocation failed"); return 0;
            }
            memcpy(candidate,ctx->out_buffer.contents,out_count*sizeof(float));
            const h3_gguf_metal_dispatch_time saved=ctx->last_dispatch;
            ctx->use_ref_mm=0;
            int ok=h3_dit_mm_gguf(ctx,w,x,tokens,NULL,error,error_size);
            ctx->use_ref_mm=1;
            ctx->last_dispatch=saved;
            double e2=0,r2=0,max=0;
            if (ok) {
                const float *ref=ctx->out_buffer.contents;
                for (size_t j=0;j<out_count;++j) {
                    if (!isfinite(ref[j]) || !isfinite(candidate[j])) {ok=0;break;}
                    const double d=(double)ref[j]-candidate[j];
                    e2+=d*d; r2+=(double)ref[j]*ref[j];
                    if (fabs(d)>max) max=fabs(d);
                }
            }
            memcpy(ctx->out_buffer.contents,candidate,out_count*sizeof(float));
            free(candidate);
            if (!ok) {
                h3_gm_err(error,error_size,"GGML live input comparison failed"); return 0;
            }
            fprintf(stderr,"[h3-ggml-mm-ab] %s tokens=%d checked=%zu relative_l2=%.9g max_abs=%.9g\n",
                    ops[i],tokens,out_count,sqrt(e2/fmax(r2,1e-30)),max);
            ctx->ab_seen|=1u<<i;
            break;
        }
    }
    if (dst) memcpy(dst,view ? view : ctx->out_buffer.contents,out_bytes);
    ++ctx->mm_calls;
    return 1;
}
#endif

/* ---- dispatcher ---- */
int h3_dit_mm_gguf(h3_gguf_metal_ctx *ctx,
                   const h3_gguf_metal_weight *weight,
                   const float *activations, int tokens,
                   float *dst, char *error, size_t error_size) {
#ifdef H3_EXPERIMENT_GGML_MM
    if (ctx) ctx->mm_output_view=NULL;
#endif
    if (!ctx || !weight || !activations || tokens <= 0) {
        h3_gm_err(error, error_size, "dispatch: NULL/invalid argument");
        return 0;
    }

#ifdef H3_EXPERIMENT_GGML_MM
    if (ctx->use_ref_mm && weight->ggml_type==19 && tokens>=32 && tokens<=512)
        return ref_mm_product(ctx,weight,activations,tokens,dst,error,error_size);
#endif
    const char *kernel = h3_gguf_kernel_lookup(weight->ggml_type);
    if (getenv("H3_DISPATCH_TRACE"))
        fprintf(stderr, "[trace] dispatch name='%s' type=%u n=%d k=%d "
                "nbytes=%" PRIu64 " kernel=%s dst=%p\n", weight->name,
                weight->ggml_type, weight->n, weight->k, weight->nbytes,
                kernel ? kernel : "(null)", (void *)dst);
    if (!kernel) {
        h3_gm_err(error, error_size,
                  "no GGUF Metal kernel for ggml type %u (%s) on tensor '%s' "
                  "(registered: 12 q4_k/19 iq1_s fused; 0/1/8 fp32-expansion oracle)",
                  weight->ggml_type, weight->type_name, weight->name);
        return 0;
    }
    const int oracle = (strcmp(kernel, H3_KERNEL_ORACLE) == 0);

    const int n = weight->n, k = weight->k;
    const double dispatch_start = ctx->timing ? gguf_walltime() : 0;

    @autoreleasepool {
        int ok = 0;
        id<MTLBuffer> act_buffer = nil;
        id<MTLBuffer> wbuf_used = nil;   /* +1 only on the oracle path */
        id<MTLCommandBuffer> cmdbuf = nil;   /* autoreleased: never released */
        id<MTLComputeCommandEncoder> enc = nil;
        float *tmp_expand = NULL;

        const size_t act_count = (size_t)tokens * (size_t)k;
        if (ctx->stage_input && activations == ctx->stage_input.contents) {
            if (act_count != ctx->stage_input_count) {
                h3_gm_err(error, error_size, "staged activation size mismatch");
                goto cleanup;
            }
            act_buffer = [ctx->stage_input retain];
        } else {
            act_buffer = [ctx->device newBufferWithBytes:activations
                                length:(NSUInteger)(act_count*sizeof(float))
                                               options:0];
        }
        if (!act_buffer) {
            h3_gm_err(error, error_size, "activation upload failed (tokens=%d k=%d)",
                      tokens, k);
            goto cleanup;
        }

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
        } else if (weight->ggml_type == H3_Q4K_TYPE) {
            if (!ctx->pipe_q4k) {
                id<MTLFunction> fn = [ctx->library newFunctionWithName:@H3_GGUF_KERNEL_Q4K];
                NSError *e = nil;
                if (fn) ctx->pipe_q4k = [ctx->device newComputePipelineStateWithFunction:fn error:&e];
                [fn release];
                if (!ctx->pipe_q4k || ctx->pipe_q4k.threadExecutionWidth != 32 ||
                    ctx->pipe_q4k.maxTotalThreadsPerThreadgroup < 128) {
                    [ctx->pipe_q4k release];
                    ctx->pipe_q4k = nil;
                    h3_gm_err(error, error_size, "Q4_K Metal pipeline unavailable: %s",
                              e ? e.localizedDescription.UTF8String : "geometry or kernel");
                    [enc endEncoding];
                    enc = nil;
                    goto cleanup;
                }
            }
            struct h3_mm_q4k_args { int n, k, tokens; uint64_t nb01; } args =
                { n, k, tokens, (uint64_t)(k / 256) * 144u };
            [enc setComputePipelineState:ctx->pipe_q4k];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:weight->buffer offset:(NSUInteger)weight->buffer_offset atIndex:1];
            [enc setBuffer:act_buffer offset:0 atIndex:2];
            [enc setBuffer:ctx->out_buffer offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n+3)/4, (NSUInteger)tokens, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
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
            const NSUInteger token_groups = ctx->iq1s_tok2 ?
                (NSUInteger)tokens/2 + (NSUInteger)tokens%2 : (NSUInteger)tokens;
            [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, token_groups, 1)
               threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
        [enc endEncoding];
        enc = nil;
        const double commit_at = ctx->timing ? gguf_walltime() : 0;
        [cmdbuf commit];
        [cmdbuf waitUntilCompleted];
        if (ctx->timing) {
            h3_gguf_metal_dispatch_time *out=&ctx->last_dispatch;
            out->setup_s=commit_at-dispatch_start;
            out->wait_s=gguf_walltime()-commit_at;
            const double start=cmdbuf.GPUStartTime,end=cmdbuf.GPUEndTime;
            out->device_valid=start>0 && end>=start;
            out->device_s=out->device_valid ? end-start : 0;
        }
        if (cmdbuf.error) {
            h3_gm_err(error, error_size, "GPU dispatch failed: %s",
                      cmdbuf.error.localizedDescription.UTF8String);
            goto cleanup;
        }

        if (dst)
            memcpy(dst, ctx->out_buffer.contents,
                   (size_t)(out_floats * sizeof(float)));
        ok = 1;
    cleanup:
        [wbuf_used release];
        [act_buffer release];
        if (tmp_expand) free(tmp_expand);
        return ok;
    }
}

h3_gguf_metal_dispatch_time h3_gguf_metal_last_dispatch_time(const h3_gguf_metal_ctx *ctx) {
    return ctx ? ctx->last_dispatch : (h3_gguf_metal_dispatch_time){0};
}

const float *h3_gguf_metal_last_output(const h3_gguf_metal_ctx *ctx) {
#ifdef H3_EXPERIMENT_GGML_MM
    if (ctx && ctx->mm_output_view) return ctx->mm_output_view;
#endif
    if (!ctx || !ctx->out_buffer) return NULL;
    return (const float *)ctx->out_buffer.contents;
}

double h3_gguf_metal_weight_bytes(const h3_gguf_metal_ctx *ctx) {
    return ctx ? ctx->weight_bytes : 0.0;
}

size_t h3_gguf_metal_weight_count(const h3_gguf_metal_ctx *ctx) {
    return ctx ? ctx->weight_count : 0;
}
