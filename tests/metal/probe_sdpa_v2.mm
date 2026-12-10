// Spark R04-B: Mac-side numerical probe for h3_spark_sdpa_v2.
//
// STATUS: NOT COMPILED. No Mac access this session. Build and run command:
//   make -C tests/metal probe && ./tests/metal/probe_sdpa_v2
//
// What it does:
//   1. creates a Metal device and the h3_spark_sdpa_v2 pipeline (the same
//      pipeline-creation checks h3_spark_sdpa_v2_prepare performs),
//   2. runs the kernel in dense-fallback mode and in routed+evicted mode,
//   3. compares the GPU output against paged_attention_ref_v2 (the CPU mirror
//      validated on Android).
//
// It is the Mac half of the verification; the Android half is test_protos.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "h3_spark_sdpa.h"
#include "paged_attention_ref.h"
#include "proto_common.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

enum {
    Q_LEN = 64,
    KV_LEN = 180,
    HEADS = 2,
    HEAD_DIM = 128,
    KV_BLOCKS = (KV_LEN + H3_REF_PAGE_TOKENS - 1) / H3_REF_PAGE_TOKENS,
    Q_BLOCKS = (Q_LEN + H3_REF_BLOCK_Q - 1) / H3_REF_BLOCK_Q,
};

static uint16_t to_bf16(float value) {
    float rounded = proto_bf16_round(value);
    uint32_t bits;
    memcpy(&bits, &rounded, sizeof(bits));
    return (uint16_t)(bits >> 16);
}

static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

static id<MTLBuffer> make_buffer(id<MTLDevice> device, size_t bytes) {
    return [device newBufferWithLength:bytes
                              options:MTLResourceStorageModeShared];
}

static int run_case(id<MTLDevice> device, id<MTLCommandQueue> queue,
                    id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v,
                    id<MTLBuffer> out, id<MTLBuffer> page_table,
                    id<MTLBuffer> block_map) {
    id<MTLCommandBuffer> command = [queue commandBuffer];
    char error[256] = {0};
    if (!h3_spark_sdpa_v2_try((__bridge void *)device,
                             (__bridge void *)command,
                             (__bridge void *)q, (__bridge void *)k,
                             (__bridge void *)v, (__bridge void *)out,
                             (__bridge void *)page_table,
                             (__bridge void *)block_map,
                             Q_LEN, KV_LEN, HEADS, HEAD_DIM,
                             1.0f / sqrtf((float)HEAD_DIM), error,
                             sizeof(error))) {
        printf("  dispatch failed: %s\n", error);
        return 0;
    }
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted) {
        const char *message = command.error ?
            command.error.localizedDescription.UTF8String : "unknown";
        printf("  command buffer status %ld: %s\n", (long)command.status,
               message);
        return 0;
    }
    return 1;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *shader = argc > 1 ? argv[1] : "shaders/spark/h3_sdpa_v2.metal";
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            printf("FAIL: no Metal device\n");
            return 1;
        }
        printf("device: %s, max threadgroup memory %lu\n",
               device.name.UTF8String,
               (unsigned long)device.maxThreadgroupMemoryLength);
        char error[256] = {0};
        if (!h3_spark_sdpa_v2_prepare((__bridge void *)device, shader, error,
                                     sizeof(error))) {
            printf("FAIL: pipeline creation: %s\n", error);
            return 1;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        proto_rng rng; proto_rng_seed(&rng, 0x5A5A);
        float q_host[Q_LEN * HEADS * HEAD_DIM];
        float k_host[KV_LEN * HEADS * HEAD_DIM];
        float v_host[KV_LEN * HEADS * HEAD_DIM];
        for (size_t index = 0; index < sizeof(q_host) / sizeof(float); index++)
            q_host[index] = proto_rng_uniform(&rng, -1.0f, 1.0f);
        for (size_t index = 0; index < sizeof(k_host) / sizeof(float); index++)
            k_host[index] = proto_rng_uniform(&rng, -1.0f, 1.0f);
        for (size_t index = 0; index < sizeof(v_host) / sizeof(float); index++)
            v_host[index] = proto_rng_uniform(&rng, -1.0f, 1.0f);

        id<MTLBuffer> q = make_buffer(device, sizeof(q_host));
        id<MTLBuffer> k = make_buffer(device, sizeof(k_host));
        id<MTLBuffer> v = make_buffer(device, sizeof(v_host));
        id<MTLBuffer> out = make_buffer(device, sizeof(q_host));
        uint16_t *q_ptr = (uint16_t *)q.contents;
        uint16_t *k_ptr = (uint16_t *)k.contents;
        uint16_t *v_ptr = (uint16_t *)v.contents;
        for (size_t index = 0; index < sizeof(q_host) / sizeof(float); index++) {
            q_ptr[index] = to_bf16(q_host[index]);
            k_ptr[index] = to_bf16(k_host[index]);
            v_ptr[index] = to_bf16(v_host[index]);
        }

        int failures = 0;
        paged_ref_config config = {Q_LEN, KV_LEN, HEADS, HEAD_DIM, KV_BLOCKS,
                                   Q_BLOCKS, 0, 1.0f / sqrtf((float)HEAD_DIM), 0};

        /* Case 1: dense fallback (no page table, no block map). */
        memset(out.contents, 0, sizeof(q_host));
        if (!run_case(device, queue, q, k, v, out, nil, nil)) return 1;
        float reference[Q_LEN * HEADS * HEAD_DIM];
        paged_attention_ref_v2(q_host, k_host, v_host, NULL, NULL, reference,
                               &config);
        const uint16_t *out_ptr = (const uint16_t *)out.contents;
        double worst = 0.0;
        for (size_t index = 0; index < sizeof(reference) / sizeof(float); index++) {
            double expected = reference[index];
            double actual = from_bf16(out_ptr[index]);
            double scale = fabs(expected) > 1.0 ? fabs(expected) : 1.0;
            double relative = fabs(actual - expected) / scale;
            if (isnan(actual)) relative = INFINITY;
            if (relative > worst) worst = relative;
        }
        printf("dense:    worst relative error %.3e %s\n", worst,
               worst <= 6e-3 ? "PASS" : "FAIL");
        failures += worst > 6e-3;

        /* Case 2: routed + evicted. Logical block 1 lives in page 2, block 2 is
         * evicted, and the block map drops block 0 for half of the rows. */
        uint32_t table_host[KV_BLOCKS] = {0, 2, 0xffffffffu};
        uint8_t map_host[HEADS * Q_BLOCKS * KV_BLOCKS];
        for (int head = 0; head < HEADS; head++)
            for (int qb = 0; qb < Q_BLOCKS; qb++)
                for (int kb = 0; kb < KV_BLOCKS; kb++)
                    map_host[(head * Q_BLOCKS + qb) * KV_BLOCKS + kb] =
                        (kb == 0 && qb == 0) ? 0 : 1;
        id<MTLBuffer> page_table = make_buffer(device, sizeof(table_host));
        id<MTLBuffer> block_map = make_buffer(device, sizeof(map_host));
        memcpy(page_table.contents, table_host, sizeof(table_host));
        memcpy(block_map.contents, map_host, sizeof(map_host));
        memset(out.contents, 0, sizeof(q_host));
        if (!run_case(device, queue, q, k, v, out, page_table, block_map))
            return 1;
        config.use_block_map = 1;
        config.use_page_table = 1;
        paged_attention_ref_v2(q_host, k_host, v_host, table_host, map_host,
                               reference, &config);
        worst = 0.0;
        for (size_t index = 0; index < sizeof(reference) / sizeof(float); index++) {
            double expected = reference[index];
            double actual = from_bf16(out_ptr[index]);
            double scale = fabs(expected) > 1.0 ? fabs(expected) : 1.0;
            double relative = fabs(actual - expected) / scale;
            if (isnan(actual)) relative = INFINITY;
            if (relative > worst) worst = relative;
        }
        printf("routed:   worst relative error %.3e %s\n", worst,
               worst <= 6e-3 ? "PASS" : "FAIL");
        failures += worst > 6e-3;

        printf("%s\n", failures ? "PROBE FAILED" : "PROBE PASSED");
        return failures ? 1 : 0;
    }
}
