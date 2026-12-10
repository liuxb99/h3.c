/* Spark R03-B shared helpers for the CPU references and their tests.
 *
 * The references in this directory mirror the two Metal prototypes in
 * shaders/spark/ structurally (same blocking, same online-softmax recurrence,
 * same threadgroup tile layouts) so that an indexing bug in the shader design
 * shows up as a numerical mismatch here, on an Android/Linux host, without a
 * Mac.
 */
#ifndef H3_PROTO_COMMON_H
#define H3_PROTO_COMMON_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Round-to-nearest-even conversion to BF16 and back, matching the
 * h3_f32_to_bf16 helper in h3_shaders.metal. */
static inline float proto_bf16_round(float value) {
    union { float f; uint32_t u; } bits;
    bits.f = value;
    if (isnan(value)) return value;
    uint32_t rounded = bits.u + 0x7fffu + ((bits.u >> 16) & 1u);
    bits.u = rounded & 0xffff0000u;
    return bits.f;
}

/* Deterministic xorshift RNG so failures reproduce exactly. */
typedef struct { uint64_t state; } proto_rng;

static inline void proto_rng_seed(proto_rng *rng, uint64_t seed) {
    rng->state = seed ? seed : 0x9e3779b97f4a7c15ull;
}

static inline uint64_t proto_rng_next(proto_rng *rng) {
    uint64_t x = rng->state;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    rng->state = x;
    return x * 0x2545f4914f6cdd1dull;
}

static inline float proto_rng_uniform(proto_rng *rng, float low, float high) {
    double unit = (double)(proto_rng_next(rng) >> 11) / 9007199254740992.0;
    return (float)(low + (high - low) * unit);
}

typedef struct {
    const char *name;
    int failures;
    int checks;
} proto_test_state;

#define PROTO_CHECK(state, condition, ...) do {                              \
    (state)->checks++;                                                       \
    if (!(condition)) {                                                      \
        (state)->failures++;                                                 \
        printf("  FAIL %s:%d: ", __FILE__, __LINE__);                         \
        printf(__VA_ARGS__);                                                 \
        printf("\n");                                                        \
    }                                                                        \
} while (0)

/* Relative comparison with an absolute floor for near-zero values. */
static inline int proto_close(double actual, double expected, double tolerance) {
    double scale = fabs(expected) > 1.0 ? fabs(expected) : 1.0;
    return fabs(actual - expected) <= tolerance * scale;
}

#endif
