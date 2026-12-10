/* Spark R04-C: W4A8 block format, fused reference matmul and packed
 * container. See h3_spark_w4a8.h for the format contract. */

/* fseeko()/off_t are POSIX, and glibc hides them under strict -std=c11 unless
 * a feature macro is set. The engine Makefile passes -D_DARWIN_C_SOURCE,
 * which is a no-op on Linux/Android, so request POSIX here before any system
 * header. On Darwin the existing feature set is left untouched. */
#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#if !defined(__APPLE__) && !defined(_FILE_OFFSET_BITS)
#define _FILE_OFFSET_BITS 64
#endif

#include "h3_spark_w4a8.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>


static uint8_t nibble_at(const uint8_t *packed, uint32_t k) {
    uint8_t byte = packed[k >> 1];
    return (k & 1u) ? (uint8_t)(byte >> 4) : (uint8_t)(byte & 0x0Fu);
}

uint32_t h3_w4a8_quantize_row(const float *row, uint32_t columns,
                             uint32_t group_size, uint8_t *packed,
                             float *scales, uint8_t *zeros) {
    uint32_t groups = (columns + group_size - 1u) / group_size;
    uint32_t saturated = 0;
    memset(packed, 0, (columns + 1u) / 2u);
    for (uint32_t g = 0; g < groups; g++) {
        uint32_t start = g * group_size;
        uint32_t count = columns - start < group_size ? columns - start
                                                      : group_size;
        float minimum = row[start], maximum = row[start];
        for (uint32_t i = 1; i < count; i++) {
            float value = row[start + i];
            if (value < minimum) minimum = value;
            if (value > maximum) maximum = value;
        }
        float scale;
        uint8_t zero;
        if (maximum == minimum) {
            if (maximum > 0.0f) {
                scale = maximum / 15.0f;
                zero = 0;
            } else if (maximum < 0.0f) {
                scale = -maximum / 15.0f;
                zero = 15;
            } else {
                scale = 0.0f;
                zero = 0;
            }
        } else {
            scale = (maximum - minimum) / 15.0f;
            float zero_value = -minimum / scale;
            zero_value = floorf(zero_value + 0.5f);
            if (zero_value < 0.0f) zero_value = 0.0f;
            if (zero_value > 15.0f) zero_value = 15.0f;
            zero = (uint8_t)zero_value;
        }
        scales[g] = scale;
        zeros[g] = zero;
        for (uint32_t i = 0; i < count; i++) {
            float scaled = scale > 0.0f ? row[start + i] / scale : 0.0f;
            int value = (int)floorf(scaled + 0.5f) + (int)zero;
            if (value < 0) {
                value = 0;
                saturated++;
            } else if (value > 15) {
                value = 15;
                saturated++;
            }
            uint32_t k = start + i;
            uint8_t *byte = packed + (k >> 1);
            if (k & 1u)
                *byte = (uint8_t)((*byte & 0x0Fu) | ((uint8_t)value << 4));
            else
                *byte = (uint8_t)((*byte & 0xF0u) | (uint8_t)value);
        }
    }
    return saturated;
}

void h3_w4a8_dequant_row(const h3_w4a8_matrix *matrix, uint32_t row,
                        float *out) {
    const uint8_t *packed = matrix->packed + (size_t)row * ((matrix->columns + 1u) / 2u);
    const float *scales = matrix->scales + (size_t)row * matrix->groups;
    const uint8_t *zeros = matrix->zeros + (size_t)row * matrix->groups;
    for (uint32_t k = 0; k < matrix->columns; k++) {
        uint32_t g = k / matrix->group_size;
        out[k] = ((float)nibble_at(packed, k) - (float)zeros[g]) * scales[g];
    }
}

void h3_w4a8_quantize_activation(const float *x, uint32_t columns, int8_t *q,
                                float *scale) {
    float maximum = 0.0f;
    for (uint32_t i = 0; i < columns; i++) {
        float magnitude = fabsf(x[i]);
        if (magnitude > maximum) maximum = magnitude;
    }
    float s = maximum > 0.0f ? maximum / 127.0f : 0.0f;
    *scale = s;
    if (s == 0.0f) {
        memset(q, 0, columns);
        return;
    }
    for (uint32_t i = 0; i < columns; i++) {
        float value = floorf(x[i] / s + 0.5f);
        if (value > 127.0f) value = 127.0f;
        if (value < -127.0f) value = -127.0f;
        q[i] = (int8_t)value;
    }
}

void h3_w4a8_matmul_ref(const h3_w4a8_matrix *weights, const int8_t *a8,
                       const float *activation_scales,
                       uint32_t activation_rows, float *y,
                       uint32_t y_stride) {
    uint32_t group = weights->group_size;
    uint32_t groups = weights->groups;
    uint32_t columns = weights->columns;
    uint8_t nibbles[H3_W4A8_MAX_GROUP];
    float *accumulator = (float *)malloc((size_t)activation_rows * sizeof(float));
    if (!accumulator) return;

    for (uint32_t n = 0; n < weights->rows; n++) {
        const uint8_t *packed =
            weights->packed + (size_t)n * ((columns + 1u) / 2u);
        const float *scales = weights->scales + (size_t)n * groups;
        const uint8_t *zeros = weights->zeros + (size_t)n * groups;
        memset(accumulator, 0, (size_t)activation_rows * sizeof(float));
        for (uint32_t g = 0; g < groups; g++) {
            uint32_t start = g * group;
            uint32_t count =
                columns - start < group ? columns - start : group;
            float scale = scales[g];
            int32_t zero = (int32_t)zeros[g];
            for (uint32_t i = 0; i < count; i++)
                nibbles[i] = nibble_at(packed, start + i);
            for (uint32_t m = 0; m < activation_rows; m++) {
                const int8_t *a = a8 + (size_t)m * columns + start;
                int32_t dot = 0;
                int32_t sum = 0;
                for (uint32_t i = 0; i < count; i++) {
                    dot += (int32_t)a[i] * (int32_t)nibbles[i];
                    sum += (int32_t)a[i];
                }
                accumulator[m] += scale * (float)(dot - zero * sum);
            }
        }
        for (uint32_t m = 0; m < activation_rows; m++)
            y[(size_t)m * y_stride + n] = accumulator[m] * activation_scales[m];
    }
    free(accumulator);
}

float h3_w4a8_bf16_to_float(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

uint16_t h3_w4a8_float_to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

h3_w4a8_error h3_w4a8_measure_error(const float *got, const float *want,
                                   size_t count) {
    h3_w4a8_error error = {0.0, 0.0, 0.0, count};
    double squared_difference = 0.0;
    double squared_want = 0.0;
    for (size_t i = 0; i < count; i++) {
        double difference = fabs((double)got[i] - (double)want[i]);
        double magnitude = fabs((double)want[i]);
        double denominator = magnitude > 1e-6 ? magnitude : 1e-6;
        if (difference / denominator > error.max_relative)
            error.max_relative = difference / denominator;
        if (difference > error.max_absolute) error.max_absolute = difference;
        squared_difference += difference * difference;
        squared_want += magnitude * magnitude;
    }
    error.rms_relative =
        squared_want > 0.0 ? sqrt(squared_difference / squared_want) : 0.0;
    return error;
}

/* ------------------------------------------------------------------ */
/* Container                                                           */
/* ------------------------------------------------------------------ */

static const uint8_t g_magic[8] = {'H', '3', 'W', '4', 'A', '8', '0', '1'};

uint64_t h3_w4a8_align(uint64_t value) {
    return (value + H3_W4A8_ALIGNMENT - 1u) & ~(uint64_t)(H3_W4A8_ALIGNMENT - 1u);
}

static uint32_t fnv_update(uint32_t hash, const void *data, size_t size) {
    const uint8_t *bytes = (const uint8_t *)data;
    for (size_t i = 0; i < size; i++) {
        hash ^= bytes[i];
        hash *= 16777619u;
    }
    return hash;
}

uint32_t h3_w4a8_checksum(const void *data, size_t size) {
    return fnv_update(2166136261u, data, size);
}

uint32_t h3_w4a8_tensor_checksum(const void *packed, size_t packed_bytes,
                                const void *scales, size_t scales_bytes,
                                const void *zeros, size_t zeros_bytes) {
    uint32_t hash = fnv_update(2166136261u, packed, packed_bytes);
    hash = fnv_update(hash, scales, scales_bytes);
    return fnv_update(hash, zeros, zeros_bytes);
}

static void put_u32(uint8_t *out, uint32_t value) {
    out[0] = (uint8_t)value;
    out[1] = (uint8_t)(value >> 8);
    out[2] = (uint8_t)(value >> 16);
    out[3] = (uint8_t)(value >> 24);
}

static void put_u64(uint8_t *out, uint64_t value) {
    put_u32(out, (uint32_t)value);
    put_u32(out + 4, (uint32_t)(value >> 32));
}

static uint32_t get_u32(const uint8_t *in) {
    return (uint32_t)in[0] | ((uint32_t)in[1] << 8) | ((uint32_t)in[2] << 16) |
           ((uint32_t)in[3] << 24);
}

static uint64_t get_u64(const uint8_t *in) {
    return (uint64_t)get_u32(in) | ((uint64_t)get_u32(in + 4) << 32);
}

static void fail(char *error, size_t error_size, const char *message,
                 const char *detail) {
    if (!error || !error_size) return;
    if (detail)
        snprintf(error, error_size, "%s: %s", message, detail);
    else
        snprintf(error, error_size, "%s", message);
}

int h3_w4a8_write_header(FILE *file, const h3_w4a8_manifest *manifest,
                         char *error, size_t error_size) {
    uint8_t header[H3_W4A8_HEADER_BYTES];
    if (!file || !manifest || manifest->count == 0 || !manifest->entries) {
        fail(error, error_size, "nothing to write", NULL);
        return 0;
    }
    memcpy(header, g_magic, sizeof(g_magic));
    put_u32(header + 8, H3_W4A8_VERSION);
    put_u32(header + 12, manifest->count);
    if (fwrite(header, 1, sizeof(header), file) != sizeof(header)) {
        fail(error, error_size, "cannot write container header", NULL);
        return 0;
    }
    for (uint32_t i = 0; i < manifest->count; i++) {
        const h3_w4a8_entry *entry = &manifest->entries[i];
        uint8_t serialized[H3_W4A8_ENTRY_BYTES];
        memset(serialized, 0, sizeof(serialized));
        memcpy(serialized, entry->name, H3_W4A8_NAME_MAX);
        uint8_t *p = serialized + H3_W4A8_NAME_MAX;
        put_u32(p + 0, entry->rows);
        put_u32(p + 4, entry->columns);
        put_u32(p + 8, entry->group_size);
        put_u32(p + 12, entry->groups);
        put_u64(p + 16, entry->packed_offset);
        put_u64(p + 24, entry->scales_offset);
        put_u64(p + 32, entry->zeros_offset);
        put_u64(p + 40, entry->packed_bytes);
        put_u64(p + 48, entry->scales_bytes);
        put_u64(p + 56, entry->zeros_bytes);
        put_u32(p + 64, entry->checksum);
        put_u32(p + 68, entry->reserved);
        if (fwrite(serialized, 1, sizeof(serialized), file) !=
            sizeof(serialized)) {
            fail(error, error_size, "cannot write tensor entry", entry->name);
            return 0;
        }
    }
    return 1;
}

int h3_w4a8_read_header(FILE *file, h3_w4a8_manifest *manifest, char *error,
                        size_t error_size) {
    uint8_t header[H3_W4A8_HEADER_BYTES];
    memset(manifest, 0, sizeof(*manifest));
    if (!file) {
        fail(error, error_size, "no container file", NULL);
        return 0;
    }
    if (fread(header, 1, sizeof(header), file) != sizeof(header) ||
        memcmp(header, g_magic, sizeof(g_magic)) != 0) {
        fail(error, error_size, "not an H3W4A8 container", NULL);
        return 0;
    }
    if (get_u32(header + 8) != H3_W4A8_VERSION) {
        fail(error, error_size, "unsupported container version", NULL);
        return 0;
    }
    uint32_t count = get_u32(header + 12);
    if (count == 0 || count > 65536u) {
        fail(error, error_size, "implausible tensor count", NULL);
        return 0;
    }
    manifest->entries = (h3_w4a8_entry *)calloc(count, sizeof(h3_w4a8_entry));
    if (!manifest->entries) {
        fail(error, error_size, "out of memory reading manifest", NULL);
        return 0;
    }
    manifest->count = count;
    for (uint32_t i = 0; i < count; i++) {
        uint8_t serialized[H3_W4A8_ENTRY_BYTES];
        h3_w4a8_entry *entry = &manifest->entries[i];
        if (fread(serialized, 1, sizeof(serialized), file) !=
            sizeof(serialized)) {
            fail(error, error_size, "truncated tensor entry", NULL);
            h3_w4a8_manifest_free(manifest);
            return 0;
        }
        memcpy(entry->name, serialized, H3_W4A8_NAME_MAX);
        entry->name[H3_W4A8_NAME_MAX - 1] = '\0';
        const uint8_t *p = serialized + H3_W4A8_NAME_MAX;
        entry->rows = get_u32(p + 0);
        entry->columns = get_u32(p + 4);
        entry->group_size = get_u32(p + 8);
        entry->groups = get_u32(p + 12);
        entry->packed_offset = get_u64(p + 16);
        entry->scales_offset = get_u64(p + 24);
        entry->zeros_offset = get_u64(p + 32);
        entry->packed_bytes = get_u64(p + 40);
        entry->scales_bytes = get_u64(p + 48);
        entry->zeros_bytes = get_u64(p + 56);
        entry->checksum = get_u32(p + 64);
        entry->reserved = get_u32(p + 68);
        if (entry->name[0] == '\0') {
            fail(error, error_size, "empty tensor name in manifest", NULL);
            h3_w4a8_manifest_free(manifest);
            return 0;
        }
    }
    return 1;
}

static int regions_overlap(uint64_t a_start, uint64_t a_bytes,
                           uint64_t b_start, uint64_t b_bytes) {
    return a_start < b_start + b_bytes && b_start < a_start + a_bytes;
}

int h3_w4a8_validate_manifest(const h3_w4a8_manifest *manifest,
                             uint64_t file_size, char *error,
                             size_t error_size) {
    if (!manifest || !manifest->entries || manifest->count == 0) {
        fail(error, error_size, "empty manifest", NULL);
        return 0;
    }
    for (uint32_t i = 0; i < manifest->count; i++) {
        const h3_w4a8_entry *e = &manifest->entries[i];
        uint64_t expected_packed =
            (uint64_t)e->rows * ((e->columns + 1u) / 2u);
        uint64_t expected_scales = (uint64_t)e->rows * e->groups * 4u;
        uint64_t expected_zeros = (uint64_t)e->rows * e->groups;
        if (e->rows == 0 || e->columns == 0 || e->group_size == 0 ||
            e->group_size > H3_W4A8_MAX_GROUP ||
            (e->group_size & (e->group_size - 1u)) != 0) {
            fail(error, error_size, "invalid tensor shape", e->name);
            return 0;
        }
        if (e->groups != (e->columns + e->group_size - 1u) / e->group_size) {
            fail(error, error_size, "group count does not match shape", e->name);
            return 0;
        }
        if (e->packed_bytes != expected_packed ||
            e->scales_bytes != expected_scales ||
            e->zeros_bytes != expected_zeros) {
            fail(error, error_size, "region size does not match shape", e->name);
            return 0;
        }
        if (e->packed_offset % H3_W4A8_ALIGNMENT ||
            e->scales_offset % H3_W4A8_ALIGNMENT ||
            e->zeros_offset % H3_W4A8_ALIGNMENT) {
            fail(error, error_size, "unaligned tensor region", e->name);
            return 0;
        }
        if (e->zeros_offset + e->zeros_bytes > file_size) {
            fail(error, error_size, "tensor region past end of file", e->name);
            return 0;
        }
        if (regions_overlap(e->packed_offset, e->packed_bytes,
                            e->scales_offset, e->scales_bytes) ||
            regions_overlap(e->packed_offset, e->packed_bytes,
                            e->zeros_offset, e->zeros_bytes) ||
            regions_overlap(e->scales_offset, e->scales_bytes,
                            e->zeros_offset, e->zeros_bytes)) {
            fail(error, error_size, "overlapping tensor regions", e->name);
            return 0;
        }
        for (uint32_t j = i + 1; j < manifest->count; j++) {
            const h3_w4a8_entry *o = &manifest->entries[j];
            if (regions_overlap(e->packed_offset, e->packed_bytes,
                                o->packed_offset, o->packed_bytes) ||
                regions_overlap(e->scales_offset, e->scales_bytes,
                                o->scales_offset, o->scales_bytes) ||
                regions_overlap(e->zeros_offset, e->zeros_bytes,
                                o->zeros_offset, o->zeros_bytes)) {
                fail(error, error_size, "tensor regions overlap", e->name);
                return 0;
            }
        }
    }
    return 1;
}

const h3_w4a8_entry *h3_w4a8_find(const h3_w4a8_manifest *manifest,
                                 const char *name) {
    for (uint32_t i = 0; i < manifest->count; i++)
        if (strcmp(manifest->entries[i].name, name) == 0)
            return &manifest->entries[i];
    return NULL;
}

void h3_w4a8_manifest_free(h3_w4a8_manifest *manifest) {
    if (!manifest) return;
    free(manifest->entries);
    manifest->entries = NULL;
    manifest->count = 0;
}

static int pread_region(FILE *file, uint64_t offset, void *destination,
                        uint64_t bytes) {
    if (bytes == 0) return 1;
    if (fseeko(file, (off_t)offset, SEEK_SET) != 0) return 0;
    return fread(destination, 1, (size_t)bytes, file) == (size_t)bytes;
}

int h3_w4a8_tensor_load(FILE *file, const h3_w4a8_entry *entry,
                        h3_w4a8_tensor *tensor, char *error,
                        size_t error_size) {
    memset(tensor, 0, sizeof(*tensor));
    if (!entry || entry->packed_bytes > SIZE_MAX ||
        entry->scales_bytes > SIZE_MAX || entry->zeros_bytes > SIZE_MAX) {
        fail(error, error_size, "tensor too large", entry ? entry->name : "?");
        return 0;
    }
    tensor->packed = (uint8_t *)malloc((size_t)entry->packed_bytes);
    tensor->scales = (float *)malloc((size_t)entry->scales_bytes);
    tensor->zeros = (uint8_t *)malloc((size_t)entry->zeros_bytes);
    if (!tensor->packed || !tensor->scales || !tensor->zeros) {
        fail(error, error_size, "out of memory loading tensor", entry->name);
        h3_w4a8_tensor_free(tensor);
        return 0;
    }
    if (!pread_region(file, entry->packed_offset, tensor->packed,
                      entry->packed_bytes) ||
        !pread_region(file, entry->scales_offset, tensor->scales,
                      entry->scales_bytes) ||
        !pread_region(file, entry->zeros_offset, tensor->zeros,
                      entry->zeros_bytes)) {
        fail(error, error_size, "cannot read tensor regions", entry->name);
        h3_w4a8_tensor_free(tensor);
        return 0;
    }
    uint32_t checksum = h3_w4a8_tensor_checksum(
        tensor->packed, (size_t)entry->packed_bytes, tensor->scales,
        (size_t)entry->scales_bytes, tensor->zeros, (size_t)entry->zeros_bytes);
    if (checksum != entry->checksum) {
        fail(error, error_size, "checksum mismatch", entry->name);
        h3_w4a8_tensor_free(tensor);
        return 0;
    }
    tensor->matrix.rows = entry->rows;
    tensor->matrix.columns = entry->columns;
    tensor->matrix.group_size = entry->group_size;
    tensor->matrix.groups = entry->groups;
    tensor->matrix.packed = tensor->packed;
    tensor->matrix.scales = tensor->scales;
    tensor->matrix.zeros = tensor->zeros;
    return 1;
}

void h3_w4a8_tensor_free(h3_w4a8_tensor *tensor) {
    if (!tensor) return;
    free(tensor->packed);
    free(tensor->scales);
    free(tensor->zeros);
    memset(tensor, 0, sizeof(*tensor));
}

int h3_w4a8_mlp_load(FILE *file, const h3_w4a8_manifest *manifest,
                    const char *prefix, h3_w4a8_mlp *mlp, char *error,
                    size_t error_size) {
    char name[H3_W4A8_NAME_MAX];
    memset(mlp, 0, sizeof(*mlp));
    snprintf(name, sizeof(name), "%sfc1.weight", prefix);
    const h3_w4a8_entry *fc1 = h3_w4a8_find(manifest, name);
    if (!fc1) {
        fail(error, error_size, "missing tensor", name);
        return 0;
    }
    snprintf(name, sizeof(name), "%sfc2.weight", prefix);
    const h3_w4a8_entry *fc2 = h3_w4a8_find(manifest, name);
    if (!fc2) {
        fail(error, error_size, "missing tensor", name);
        return 0;
    }
    if (!h3_w4a8_tensor_load(file, fc1, &mlp->fc1, error, error_size)) return 0;
    if (!h3_w4a8_tensor_load(file, fc2, &mlp->fc2, error, error_size)) {
        h3_w4a8_tensor_free(&mlp->fc1);
        return 0;
    }
    return 1;
}

void h3_w4a8_mlp_free(h3_w4a8_mlp *mlp) {
    if (!mlp) return;
    h3_w4a8_tensor_free(&mlp->fc1);
    h3_w4a8_tensor_free(&mlp->fc2);
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

int h3_w4a8_mlp_forward_ref(const h3_w4a8_mlp *mlp, const float *hidden,
                           uint32_t rows, uint32_t hidden_dim,
                           uint32_t ffn_dim, float *out) {
    if (mlp->fc1.matrix.columns != hidden_dim ||
        mlp->fc1.matrix.rows != 2u * ffn_dim ||
        mlp->fc2.matrix.columns != ffn_dim ||
        mlp->fc2.matrix.rows != hidden_dim)
        return 0;
    if (rows == 0) return 1;
    size_t activation_count = (size_t)rows * hidden_dim;
    int8_t *a8 = (int8_t *)malloc(activation_count);
    float *a_scale = (float *)malloc((size_t)rows * sizeof(float));
    float *fc1_out = (float *)malloc((size_t)rows * 2u * ffn_dim * sizeof(float));
    float *activated = (float *)malloc((size_t)rows * ffn_dim * sizeof(float));
    if (!a8 || !a_scale || !fc1_out || !activated) {
        free(a8); free(a_scale); free(fc1_out); free(activated);
        return 0;
    }
    for (uint32_t m = 0; m < rows; m++)
        h3_w4a8_quantize_activation(hidden + (size_t)m * hidden_dim,
                                   hidden_dim, a8 + (size_t)m * hidden_dim,
                                   &a_scale[m]);
    h3_w4a8_matmul_ref(&mlp->fc1.matrix, a8, a_scale, rows, fc1_out,
                       2u * ffn_dim);
    for (uint32_t m = 0; m < rows; m++) {
        const float *source = fc1_out + (size_t)m * 2u * ffn_dim;
        float *destination = activated + (size_t)m * ffn_dim;
        for (uint32_t i = 0; i < ffn_dim; i++)
            destination[i] = silu(source[i]) * source[ffn_dim + i];
    }
    for (uint32_t m = 0; m < rows; m++)
        h3_w4a8_quantize_activation(activated + (size_t)m * ffn_dim, ffn_dim,
                                   a8 + (size_t)m * ffn_dim, &a_scale[m]);
    h3_w4a8_matmul_ref(&mlp->fc2.matrix, a8, a_scale, rows, out, hidden_dim);
    free(a8);
    free(a_scale);
    free(fc1_out);
    free(activated);
    return 1;
}
