// Spark R04-B: native SDPA dispatch harness (Objective-C++, Mac only).
//
// STATUS: NOT COMPILED. This session runs on an Android host with no Metal
// toolchain and no Mac worker authentication. The exact Mac commands that
// build it and validate it are in docs/spark/R04_METAL_KERNEL.md.
//
// The harness owns a small pipeline cache and encodes
// h3_spark_sdpa_v2 (shaders/spark/h3_sdpa_v2.metal) into a command buffer
// supplied by h3_gpu.m. It is inert unless H3_SPARK_SDPA_V2 is set.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "h3_spark_sdpa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Must match struct spark_sdpa_args in shaders/spark/h3_sdpa_v2.metal.
typedef struct {
    uint32_t q_len;
    uint32_t kv_len;
    uint32_t kv_blocks;
    uint32_t q_blocks;
    uint32_t heads;
    uint32_t use_page_table;
    uint32_t use_block_map;
    float scale;
} spark_sdpa_args;

static_assert(sizeof(spark_sdpa_args) == 32,
              "spark_sdpa_args must match the MSL struct layout");

static NSString *const kSparkSdpaKernel = @"h3_spark_sdpa_v2";
static NSString *const kSparkSdpaDefaultSource = @"shaders/spark/h3_sdpa_v2.metal";
static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *gPipelines;

static void spark_set_error(char *error, size_t error_size, NSString *message) {
    if (!error || !error_size) return;
    const char *text = message ? message.UTF8String : "unknown error";
    snprintf(error, error_size, "%s", text ? text : "unknown error");
}

static NSMutableDictionary<NSString *, id<MTLComputePipelineState>> *spark_pipelines(void) {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gPipelines = [NSMutableDictionary dictionary];
    });
    return gPipelines;
}

static id<MTLComputePipelineState> spark_lookup(id<MTLDevice> device) {
    NSString *key = [NSString stringWithFormat:@"%llu",
                     (unsigned long long)device.registryID];
    return spark_pipelines()[key];
}

int h3_spark_sdpa_v2_enabled(void) {
    const char *value = getenv("H3_SPARK_SDPA_V2");
    return value && *value && strcmp(value, "0") != 0;
}

int h3_spark_sdpa_v2_prepare(void *device_handle, const char *shader_source_path,
                            char *error, size_t error_size) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
    if (!device) {
        spark_set_error(error, error_size, @"no Metal device");
        return 0;
    }
    if (spark_lookup(device)) return 1;

    const char *path = shader_source_path && *shader_source_path ?
        shader_source_path : kSparkSdpaDefaultSource;
    NSString *source = [NSString stringWithContentsOfFile:
                            [NSString stringWithUTF8String:path]
                                                encoding:NSUTF8StringEncoding
                                                   error:nil];
    if (!source) {
        spark_set_error(error, error_size,
                        [NSString stringWithFormat:@"cannot read %s", path]);
        return 0;
    }
    MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
    options.mathMode = MTLMathModeSafe;
    NSError *library_error = nil;
    id<MTLLibrary> library = [device newLibraryWithSource:source
                                                options:options
                                                  error:&library_error];
    if (!library) {
        spark_set_error(error, error_size, library_error.localizedDescription);
        return 0;
    }
    id<MTLFunction> function = [library newFunctionWithName:kSparkSdpaKernel];
    if (!function) {
        spark_set_error(error, error_size, @"kernel h3_spark_sdpa_v2 is missing");
        return 0;
    }
    NSError *pipeline_error = nil;
    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function
                                              error:&pipeline_error];
    if (!pipeline) {
        spark_set_error(error, error_size, pipeline_error.localizedDescription);
        return 0;
    }
    if (pipeline.maxTotalThreadsPerThreadgroup < H3_SPARK_THREADS) {
        spark_set_error(error, error_size,
                        @"kernel cannot run 128 threads per threadgroup");
        return 0;
    }
    if (pipeline.threadExecutionWidth != 32) {
        spark_set_error(error, error_size,
                        @"unexpected threadExecutionWidth (expected 32)");
        return 0;
    }
    NSString *key = [NSString stringWithFormat:@"%llu",
                     (unsigned long long)device.registryID];
    spark_pipelines()[key] = pipeline;
    return 1;
}

int h3_spark_sdpa_v2_try(void *device_handle, void *command_handle,
                        void *query, void *key, void *value, void *output,
                        void *page_table, void *block_map,
                        uint32_t q_len, uint32_t kv_len, uint32_t heads,
                        uint32_t head_dim, float scale,
                        char *error, size_t error_size) {
    if (!h3_spark_sdpa_v2_enabled()) return 0;
    id<MTLDevice> device = (__bridge id<MTLDevice>)device_handle;
    id<MTLCommandBuffer> command = (__bridge id<MTLCommandBuffer>)command_handle;
    if (!device || !command || !query || !key || !value || !output) return 0;
    if (head_dim != H3_SPARK_HEAD_DIM || heads == 0 || q_len == 0 || kv_len == 0)
        return 0;

    id<MTLComputePipelineState> pipeline = spark_lookup(device);
    if (!pipeline) {
        const char *path = getenv("H3_SPARK_SDPA_V2_SHADER");
        if (!h3_spark_sdpa_v2_prepare(device_handle, path, error, error_size))
            return 0;
        pipeline = spark_lookup(device);
    }
    if (!pipeline) return 0;

    spark_sdpa_args args;
    args.q_len = q_len;
    args.kv_len = kv_len;
    args.kv_blocks = (kv_len + H3_SPARK_PAGE_TOKENS - 1) / H3_SPARK_PAGE_TOKENS;
    args.q_blocks = (q_len + H3_SPARK_BLOCK_Q - 1) / H3_SPARK_BLOCK_Q;
    args.heads = heads;
    args.use_page_table = page_table ? 1u : 0u;
    args.use_block_map = block_map ? 1u : 0u;
    args.scale = scale;

    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (!encoder) return 0;
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:(__bridge id<MTLBuffer>)query offset:0 atIndex:0];
    [encoder setBuffer:(__bridge id<MTLBuffer>)key offset:0 atIndex:1];
    [encoder setBuffer:(__bridge id<MTLBuffer>)value offset:0 atIndex:2];
    // Unused argument-table slots still need a valid binding; the kernel never
    // reads them when the corresponding flag is 0.
    [encoder setBuffer:page_table ? (__bridge id<MTLBuffer>)page_table
                                 : (__bridge id<MTLBuffer>)query
                offset:0 atIndex:3];
    [encoder setBuffer:block_map ? (__bridge id<MTLBuffer>)block_map
                                 : (__bridge id<MTLBuffer>)query
                offset:0 atIndex:4];
    [encoder setBuffer:(__bridge id<MTLBuffer>)output offset:0 atIndex:5];
    [encoder setBytes:&args length:sizeof(args) atIndex:6];
    [encoder dispatchThreadgroups:MTLSizeMake(args.q_blocks, heads, 1)
            threadsPerThreadgroup:MTLSizeMake(H3_SPARK_THREADS, 1, 1)];
    [encoder endEncoding];
    return 1;
}
