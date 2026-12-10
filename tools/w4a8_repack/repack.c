/* Spark R04-C: H3 weight repacker to the W4A8 block layout.
 *
 * Converts 2D (or flattened) tensors from H3 safetensors shards or GGUF files
 * into the packed H3W4A8 container read by h3_spark_w4a8.c. Tensors are
 * processed ONE ROW AT A TIME with pread: the tool never holds a whole tensor
 * (let alone the whole model) as FP16/FP32, and the output is written straight
 * into precomputed aligned regions.
 *
 * Input dtypes: safetensors F32/F16/BF16; GGUF F32/F16/BF16/Q8_0.
 *
 * Usage:
 *   repack --input model-00001.safetensors [--input ...] --output dit.w4a8
 *          [--group-size 32] [--tensor blocks.0.mlp.fc1.weight]
 *          [--dry-run] [--manifest dit.json] [--max-rel-error 0.1]
 *          [--skip-unsupported] [--allow-nonfinite] [--no-verify]
 *
 * Exit status: 0 success, 1 conversion/integrity failure, 2 usage error.
 */
#define _POSIX_C_SOURCE 200809L
#include "../../h3_spark_w4a8.h"

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_TENSORS 65536u
#define MAX_PATH_BYTES 1024u

/* ------------------------------------------------------------------ */
/* Small utilities                                                     */
/* ------------------------------------------------------------------ */

static void die_usage(const char *message) {
    fprintf(stderr, "repack: %s\n", message);
    exit(2);
}

static void fail(const char *format, ...) {
    va_list args;
    va_start(args, format);
    fprintf(stderr, "repack: ");
    vfprintf(stderr, format, args);
    fputc('\n', stderr);
    va_end(args);
}

static uint32_t read_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_u64(const uint8_t *p) {
    return (uint64_t)read_u32(p) | ((uint64_t)read_u32(p + 4) << 32);
}

static uint16_t read_u16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int pread_full(int fd, void *buffer, size_t bytes, uint64_t offset) {
    uint8_t *p = (uint8_t *)buffer;
    size_t done = 0;
    while (done < bytes) {
        ssize_t got = pread(fd, p + done, bytes - done,
                            (off_t)(offset + done));
        if (got < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        if (got == 0) return 0;
        done += (size_t)got;
    }
    return 1;
}

static int pwrite_full(int fd, const void *buffer, size_t bytes,
                       uint64_t offset) {
    const uint8_t *p = (const uint8_t *)buffer;
    size_t done = 0;
    while (done < bytes) {
        ssize_t put = pwrite(fd, p + done, bytes - done,
                             (off_t)(offset + done));
        if (put < 0) {
            if (errno == EINTR) continue;
            return 0;
        }
        done += (size_t)put;
    }
    return 1;
}

static int read_file_range(int fd, uint64_t offset, uint64_t bytes,
                           uint8_t **out) {
    if (bytes > SIZE_MAX) return 0;
    uint8_t *data = (uint8_t *)malloc(bytes ? (size_t)bytes : 1);
    if (!data) return 0;
    if (!pread_full(fd, data, (size_t)bytes, offset)) {
        free(data);
        return 0;
    }
    *out = data;
    return 1;
}

/* ------------------------------------------------------------------ */
/* Source descriptors                                                  */
/* ------------------------------------------------------------------ */

typedef enum {
    SRC_F32 = 0,
    SRC_F16,
    SRC_BF16,
    SRC_GGUF_Q8_0
} source_dtype;

typedef struct {
    char name[H3_W4A8_NAME_MAX];
    char path[MAX_PATH_BYTES];
    uint64_t file_offset;
    uint64_t rows;
    uint64_t columns;
    uint64_t nbytes;
    source_dtype dtype;
} source_tensor;

typedef struct {
    source_tensor *items;
    uint32_t count;
    uint32_t capacity;
} source_list;

static const char *dtype_name(source_dtype dtype) {
    switch (dtype) {
    case SRC_F32: return "f32";
    case SRC_F16: return "f16";
    case SRC_BF16: return "bf16";
    case SRC_GGUF_Q8_0: return "q8_0";
    }
    return "?";
}

static uint32_t dtype_row_bytes(source_dtype dtype, uint64_t columns) {
    switch (dtype) {
    case SRC_F32: return (uint32_t)(columns * 4);
    case SRC_F16:
    case SRC_BF16: return (uint32_t)(columns * 2);
    case SRC_GGUF_Q8_0: return (uint32_t)((columns / 32) * 34);
    }
    return 0;
}

static void source_push(source_list *list, const source_tensor *tensor) {
    if (list->count == list->capacity) {
        uint32_t capacity = list->capacity ? list->capacity * 2 : 64;
        source_tensor *grown = realloc(list->items,
                                       (size_t)capacity * sizeof(*grown));
        if (!grown) {
            fail("out of memory building tensor list");
            exit(1);
        }
        list->items = grown;
        list->capacity = capacity;
    }
    list->items[list->count++] = *tensor;
}

/* ------------------------------------------------------------------ */
/* Minimal JSON scanner (safetensors header)                           */
/* ------------------------------------------------------------------ */

typedef struct {
    const char *p;
    const char *end;
} json_cursor;

static void skip_space(json_cursor *c) {
    while (c->p < c->end &&
           (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r'))
        c->p++;
}

static int parse_string(json_cursor *c, char *out, size_t out_size) {
    skip_space(c);
    if (c->p >= c->end || *c->p != '"') return 0;
    c->p++;
    size_t length = 0;
    while (c->p < c->end && *c->p != '"') {
        char ch = *c->p++;
        if (ch == '\\' && c->p < c->end) ch = *c->p++;
        if (length + 1 < out_size) out[length++] = ch;
    }
    if (c->p >= c->end) return 0;
    c->p++; /* closing quote */
    if (out_size) out[length] = '\0';
    return 1;
}

static int skip_value(json_cursor *c);

static int skip_container(json_cursor *c, char open, char close) {
    if (c->p >= c->end || *c->p != open) return 0;
    c->p++;
    for (;;) {
        skip_space(c);
        if (c->p >= c->end) return 0;
        if (*c->p == close) {
            c->p++;
            return 1;
        }
        if (open == '{') {
            char key[256];
            if (!parse_string(c, key, sizeof(key))) return 0;
            skip_space(c);
            if (c->p >= c->end || *c->p != ':') return 0;
            c->p++;
        }
        if (!skip_value(c)) return 0;
        skip_space(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
}

static int skip_value(json_cursor *c) {
    skip_space(c);
    if (c->p >= c->end) return 0;
    if (*c->p == '"') {
        char scratch[8];
        (void)scratch;
        /* strings can be long; parse without storing */
        c->p++;
        while (c->p < c->end && *c->p != '"') {
            if (*c->p == '\\' && c->p + 1 < c->end) c->p++;
            c->p++;
        }
        if (c->p >= c->end) return 0;
        c->p++;
        return 1;
    }
    if (*c->p == '{') return skip_container(c, '{', '}');
    if (*c->p == '[') return skip_container(c, '[', ']');
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           *c->p != ' ' && *c->p != '\n' && *c->p != '\r' && *c->p != '\t')
        c->p++;
    return 1;
}

static int parse_number_list(json_cursor *c, uint64_t *values, int max,
                             int *count) {
    skip_space(c);
    if (c->p >= c->end || *c->p != '[') return 0;
    c->p++;
    int n = 0;
    for (;;) {
        skip_space(c);
        if (c->p >= c->end) return 0;
        if (*c->p == ']') {
            c->p++;
            *count = n;
            return 1;
        }
        if (n >= max) return 0;
        char *end = NULL;
        unsigned long long value = strtoull(c->p, &end, 10);
        if (end == c->p) return 0;
        values[n++] = (uint64_t)value;
        c->p = end;
        skip_space(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
}

typedef struct {
    char dtype[16];
    uint64_t shape[8];
    int shape_count;
    uint64_t offsets[2];
    int offset_count;
    int have_dtype;
    int have_shape;
    int have_offsets;
} safetensors_entry;

static int parse_safetensors_entry(json_cursor *c, safetensors_entry *entry) {
    memset(entry, 0, sizeof(*entry));
    skip_space(c);
    if (c->p >= c->end || *c->p != '{') return 0;
    c->p++;
    for (;;) {
        char key[64];
        skip_space(c);
        if (c->p >= c->end) return 0;
        if (*c->p == '}') {
            c->p++;
            return 1;
        }
        if (!parse_string(c, key, sizeof(key))) return 0;
        skip_space(c);
        if (c->p >= c->end || *c->p != ':') return 0;
        c->p++;
        skip_space(c);
        if (strcmp(key, "dtype") == 0) {
            if (!parse_string(c, entry->dtype, sizeof(entry->dtype))) return 0;
            entry->have_dtype = 1;
        } else if (strcmp(key, "shape") == 0) {
            if (!parse_number_list(c, entry->shape, 8,
                                   &entry->shape_count)) return 0;
            entry->have_shape = 1;
        } else if (strcmp(key, "data_offsets") == 0) {
            if (!parse_number_list(c, entry->offsets, 2,
                                   &entry->offset_count)) return 0;
            entry->have_offsets = 1;
        } else if (!skip_value(c)) {
            return 0;
        }
        skip_space(c);
        if (c->p < c->end && *c->p == ',') c->p++;
    }
}

static int parse_safetensors(const char *path, source_list *list,
                             int skip_unsupported) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fail("cannot open %s: %s", path, strerror(errno));
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fail("cannot stat %s", path);
        close(fd);
        return 0;
    }
    uint8_t length_bytes[8];
    if (!pread_full(fd, length_bytes, 8, 0)) {
        fail("%s: truncated header", path);
        close(fd);
        return 0;
    }
    uint64_t header_len = read_u64(length_bytes);
    if (header_len == 0 || header_len > (uint64_t)st.st_size - 8) {
        fail("%s: invalid header length", path);
        close(fd);
        return 0;
    }
    uint8_t *header = NULL;
    if (!read_file_range(fd, 8, header_len, &header)) {
        fail("%s: cannot read header", path);
        close(fd);
        return 0;
    }
    uint64_t data_start = 8 + header_len;
    json_cursor c = {(const char *)header, (const char *)header + header_len};
    uint32_t converted = 0, unsupported = 0;
    skip_space(&c);
    if (c.p >= c.end || *c.p != '{') {
        fail("%s: header is not a JSON object", path);
        free(header);
        close(fd);
        return 0;
    }
    c.p++;
    for (;;) {
        char key[H3_W4A8_NAME_MAX];
        skip_space(&c);
        if (c.p >= c.end) break;
        if (*c.p == '}') break;
        if (!parse_string(&c, key, sizeof(key))) break;
        skip_space(&c);
        if (c.p >= c.end || *c.p != ':') break;
        c.p++;
        if (strcmp(key, "__metadata__") == 0) {
            if (!skip_value(&c)) break;
        } else {
            safetensors_entry entry;
            if (!parse_safetensors_entry(&c, &entry)) {
                fail("%s: malformed entry for %s", path, key);
                free(header);
                close(fd);
                return 0;
            }
            if (!entry.have_dtype || !entry.have_shape ||
                entry.offset_count != 2) {
                fail("%s: incomplete entry for %s", path, key);
                free(header);
                close(fd);
                return 0;
            }
            source_dtype dtype;
            int supported = 1;
            if (strcmp(entry.dtype, "F32") == 0) dtype = SRC_F32;
            else if (strcmp(entry.dtype, "F16") == 0) dtype = SRC_F16;
            else if (strcmp(entry.dtype, "BF16") == 0) dtype = SRC_BF16;
            else {
                supported = 0;
                dtype = SRC_F32;
            }
            uint64_t elements = 1;
            for (int i = 0; i < entry.shape_count; i++)
                elements *= entry.shape[i];
            uint64_t columns = entry.shape_count ? entry.shape[entry.shape_count - 1] : elements;
            uint64_t rows = columns ? elements / columns : 0;
            uint64_t nbytes = entry.offsets[1] - entry.offsets[0];
            uint64_t expected = elements *
                (dtype == SRC_F32 ? 4u : 2u);
            if (!supported) {
                unsupported++;
                if (!skip_unsupported) {
                    fail("%s: %s has unsupported dtype %s (use "
                         "--skip-unsupported)", path, key, entry.dtype);
                    free(header);
                    close(fd);
                    return 0;
                }
                fprintf(stderr, "repack: skip %s: dtype %s\n", key,
                        entry.dtype);
            } else if (elements == 0 || columns == 0 ||
                       entry.offsets[1] < entry.offsets[0] ||
                       data_start + entry.offsets[1] > (uint64_t)st.st_size ||
                       nbytes != expected) {
                fail("%s: %s has inconsistent shape/offsets", path, key);
                free(header);
                close(fd);
                return 0;
            } else if (list->count >= MAX_TENSORS) {
                fail("too many tensors");
                free(header);
                close(fd);
                return 0;
            } else {
                source_tensor tensor;
                memset(&tensor, 0, sizeof(tensor));
                snprintf(tensor.name, sizeof(tensor.name), "%s", key);
                snprintf(tensor.path, sizeof(tensor.path), "%s", path);
                tensor.file_offset = data_start + entry.offsets[0];
                tensor.rows = rows;
                tensor.columns = columns;
                tensor.nbytes = nbytes;
                tensor.dtype = dtype;
                source_push(list, &tensor);
                converted++;
            }
        }
        skip_space(&c);
        if (c.p < c.end && *c.p == ',') c.p++;
    }
    fprintf(stderr, "repack: %s: %u tensors queued, %u unsupported\n", path,
            converted, unsupported);
    free(header);
    close(fd);
    return 1;
}

/* ------------------------------------------------------------------ */
/* GGUF reader                                                         */
/* ------------------------------------------------------------------ */

static int skip_gguf_value(int fd, uint64_t *cursor, uint32_t type) {
    uint8_t buffer[8];
    uint64_t size = 0;
    switch (type) {
    case 0: case 1: case 7: size = 1; break;
    case 2: case 3: size = 2; break;
    case 4: case 5: case 6: size = 4; break;
    case 10: case 11: case 12: size = 8; break;
    case 8: {
        if (!pread_full(fd, buffer, 8, *cursor)) return 0;
        size = 8 + read_u64(buffer);
        break;
    }
    case 9: {
        if (!pread_full(fd, buffer, 8, *cursor)) return 0;
        uint32_t element = read_u32(buffer);
        uint64_t count = read_u64(buffer + 4);
        *cursor += 12;
        for (uint64_t i = 0; i < count; i++)
            if (!skip_gguf_value(fd, cursor, element)) return 0;
        return 1;
    }
    default:
        return 0;
    }
    *cursor += size;
    return 1;
}

static int parse_gguf(const char *path, source_list *list,
                      int skip_unsupported) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fail("cannot open %s: %s", path, strerror(errno));
        return 0;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        fail("cannot stat %s", path);
        close(fd);
        return 0;
    }
    uint8_t buffer[32];
    if (!pread_full(fd, buffer, 24, 0) || memcmp(buffer, "GGUF", 4) != 0) {
        fail("%s: not a GGUF file", path);
        close(fd);
        return 0;
    }
    uint32_t version = read_u32(buffer + 4);
    uint64_t tensor_count = read_u64(buffer + 8);
    uint64_t kv_count = read_u64(buffer + 16);
    if (version < 1 || version > 3 || tensor_count > MAX_TENSORS) {
        fail("%s: unsupported GGUF version/count", path);
        close(fd);
        return 0;
    }
    uint64_t cursor = 24;
    uint32_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; i++) {
        uint8_t length_bytes[8];
        if (!pread_full(fd, length_bytes, 8, cursor)) {
            fail("%s: truncated key", path);
            close(fd);
            return 0;
        }
        uint64_t key_len = read_u64(length_bytes);
        cursor += 8;
        if (key_len > 4096) {
            fail("%s: implausible key length", path);
            close(fd);
            return 0;
        }
        char key[4097];
        if (key_len && !pread_full(fd, key, (size_t)key_len, cursor)) {
            fail("%s: truncated key", path);
            close(fd);
            return 0;
        }
        key[key_len] = '\0';
        cursor += key_len;
        uint8_t type_bytes[4];
        if (!pread_full(fd, type_bytes, 4, cursor)) {
            fail("%s: truncated value type", path);
            close(fd);
            return 0;
        }
        uint32_t type = read_u32(type_bytes);
        cursor += 4;
        if (strcmp(key, "general.alignment") == 0 && type == 4) {
            uint8_t value[4];
            if (!pread_full(fd, value, 4, cursor)) {
                fail("%s: truncated alignment", path);
                close(fd);
                return 0;
            }
            alignment = read_u32(value);
        }
        if (!skip_gguf_value(fd, &cursor, type)) {
            fail("%s: unsupported metadata type", path);
            close(fd);
            return 0;
        }
    }
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        fail("%s: invalid alignment", path);
        close(fd);
        return 0;
    }
    uint64_t data_start = (cursor + alignment - 1) & ~(uint64_t)(alignment - 1);
    typedef struct {
        char name[H3_W4A8_NAME_MAX];
        uint32_t type;
        uint32_t dims;
        uint64_t shape[4];
        uint64_t offset;
    } gguf_tensor;
    gguf_tensor *tensors = calloc((size_t)tensor_count, sizeof(*tensors));
    if (!tensors) {
        fail("out of memory");
        close(fd);
        return 0;
    }
    for (uint64_t i = 0; i < tensor_count; i++) {
        uint8_t length_bytes[8];
        if (!pread_full(fd, length_bytes, 8, cursor)) goto truncated;
        uint64_t name_len = read_u64(length_bytes);
        cursor += 8;
        if (name_len == 0 || name_len >= H3_W4A8_NAME_MAX) goto truncated;
        if (!pread_full(fd, tensors[i].name, (size_t)name_len, cursor))
            goto truncated;
        tensors[i].name[name_len] = '\0';
        cursor += name_len;
        uint8_t info[4];
        if (!pread_full(fd, info, 4, cursor)) goto truncated;
        tensors[i].dims = read_u32(info);
        cursor += 4;
        if (tensors[i].dims == 0 || tensors[i].dims > 4) goto truncated;
        for (uint32_t d = 0; d < tensors[i].dims; d++) {
            if (!pread_full(fd, length_bytes, 8, cursor)) goto truncated;
            tensors[i].shape[d] = read_u64(length_bytes);
            cursor += 8;
        }
        uint8_t tail[12];
        if (!pread_full(fd, tail, 12, cursor)) goto truncated;
        tensors[i].type = read_u32(tail);
        tensors[i].offset = read_u64(tail + 4);
        cursor += 12;
    }
    uint32_t converted = 0, unsupported = 0;
    for (uint64_t i = 0; i < tensor_count; i++) {
        gguf_tensor *t = &tensors[i];
        uint64_t columns = t->shape[0];
        uint64_t elements = 1;
        for (uint32_t d = 0; d < t->dims; d++) elements *= t->shape[d];
        uint64_t rows = columns ? elements / columns : 0;
        source_dtype dtype;
        uint64_t nbytes;
        int supported = 1;
        switch (t->type) {
        case 0: dtype = SRC_F32; nbytes = elements * 4; break;
        case 1: dtype = SRC_F16; nbytes = elements * 2; break;
        case 30: dtype = SRC_BF16; nbytes = elements * 2; break;
        case 8: dtype = SRC_GGUF_Q8_0; nbytes = (elements / 32) * 34; break;
        default:
            supported = 0;
            dtype = SRC_F32;
            nbytes = 0;
            break;
        }
        if (!supported) {
            unsupported++;
            if (!skip_unsupported) {
                fail("%s: %s has unsupported GGML type %u (use "
                     "--skip-unsupported)", path, t->name, t->type);
                free(tensors);
                close(fd);
                return 0;
            }
            fprintf(stderr, "repack: skip %s: ggml type %u\n", t->name,
                    t->type);
            continue;
        }
        if (elements == 0 || columns == 0 ||
            data_start + t->offset + nbytes > (uint64_t)st.st_size) {
            fail("%s: %s has inconsistent GGUF metadata", path, t->name);
            free(tensors);
            close(fd);
            return 0;
        }
        source_tensor tensor;
        memset(&tensor, 0, sizeof(tensor));
        snprintf(tensor.name, sizeof(tensor.name), "%s", t->name);
        snprintf(tensor.path, sizeof(tensor.path), "%s", path);
        tensor.file_offset = data_start + t->offset;
        tensor.rows = rows;
        tensor.columns = columns;
        tensor.nbytes = nbytes;
        tensor.dtype = dtype;
        source_push(list, &tensor);
        converted++;
    }
    fprintf(stderr, "repack: %s: %u tensors queued, %u unsupported\n", path,
            converted, unsupported);
    free(tensors);
    close(fd);
    return 1;
truncated:
    fail("%s: truncated GGUF header", path);
    free(tensors);
    close(fd);
    return 0;
}

/* ------------------------------------------------------------------ */
/* Conversion                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    double squared_error;
    double squared_signal;
    double max_absolute;
    uint64_t saturated;
    uint64_t nonfinite;
} convert_stats;

static float half_to_float(uint16_t half) {
    uint32_t sign = (uint32_t)(half >> 15) & 1u;
    uint32_t exponent = (uint32_t)(half >> 10) & 0x1Fu;
    uint32_t mantissa = (uint32_t)half & 0x3FFu;
    uint32_t bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign << 31;
        } else {
            int shift = 0;
            while (!(mantissa & 0x400u)) {
                mantissa <<= 1;
                shift++;
            }
            mantissa &= 0x3FFu;
            bits = (sign << 31) |
                   ((uint32_t)(127 - 15 + 1 - shift) << 23) |
                   (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = (sign << 31) | 0x7F800000u | (mantissa << 13);
    } else {
        bits = (sign << 31) | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static float bf16_to_float(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16;
    float result;
    memcpy(&result, &bits, sizeof(result));
    return result;
}

/* Decode one source row into `out[columns]` floats. */
static void decode_row(const uint8_t *row_bytes, source_dtype dtype,
                       uint64_t columns, float *out) {
    switch (dtype) {
    case SRC_F32:
        memcpy(out, row_bytes, (size_t)columns * 4);
        break;
    case SRC_F16:
        for (uint64_t i = 0; i < columns; i++)
            out[i] = half_to_float(read_u16(row_bytes + i * 2));
        break;
    case SRC_BF16:
        for (uint64_t i = 0; i < columns; i++)
            out[i] = bf16_to_float(read_u16(row_bytes + i * 2));
        break;
    case SRC_GGUF_Q8_0:
        for (uint64_t b = 0; b < columns / 32; b++) {
            const uint8_t *block = row_bytes + b * 34;
            float d = half_to_float(read_u16(block));
            for (int i = 0; i < 32; i++)
                out[b * 32 + i] = (float)(int8_t)block[2 + i] * d;
        }
        break;
    }
}

typedef struct {
    int dry_run;
    int skip_unsupported;
    int allow_nonfinite;
    int verify;
    uint32_t group_size;
    double max_rel_error;
    const char *output;
    const char *manifest;
    const char **wanted;
    uint32_t wanted_count;
} options;

static int tensor_wanted(const options *opts, const char *name) {
    if (opts->wanted_count == 0) return 1;
    for (uint32_t i = 0; i < opts->wanted_count; i++)
        if (strcmp(opts->wanted[i], name) == 0) return 1;
    return 0;
}

static int convert_tensor(const source_tensor *source, int fd_in, int fd_out,
                          const h3_w4a8_entry *entry, const options *opts,
                          convert_stats *stats, uint32_t *checksum_out) {
    uint32_t row_bytes = dtype_row_bytes(source->dtype, source->columns);
    uint32_t groups = entry->groups;
    uint32_t packed_row = (uint32_t)((source->columns + 1) / 2);
    uint8_t *row_raw = malloc(row_bytes ? row_bytes : 1);
    float *row = malloc((size_t)source->columns * sizeof(float));
    uint8_t *packed = malloc(packed_row);
    float *scales = malloc((size_t)source->rows * groups * sizeof(float));
    uint8_t *zeros = malloc((size_t)source->rows * groups);
    if (!row_raw || !row || !packed || !scales || !zeros) {
        fail("%s: out of memory", source->name);
        free(row_raw); free(row); free(packed); free(scales); free(zeros);
        return 0;
    }
    memset(stats, 0, sizeof(*stats));
    uint32_t hash = 2166136261u;
    for (uint64_t r = 0; r < source->rows; r++) {
        if (!pread_full(fd_in, row_raw, row_bytes,
                        source->file_offset + r * row_bytes)) {
            fail("%s: cannot read row %" PRIu64, source->name, r);
            goto failed;
        }
        decode_row(row_raw, source->dtype, source->columns, row);
        for (uint64_t k = 0; k < source->columns; k++) {
            if (!isfinite(row[k])) {
                stats->nonfinite++;
                if (!opts->allow_nonfinite) {
                    fail("%s: non-finite value at row %" PRIu64 " column %" PRIu64,
                         source->name, r, k);
                    goto failed;
                }
                row[k] = 0.0f;
            }
        }
        float *row_scales = scales + (size_t)r * groups;
        uint8_t *row_zeros = zeros + (size_t)r * groups;
        stats->saturated += h3_w4a8_quantize_row(
            row, (uint32_t)source->columns, opts->group_size, packed,
            row_scales, row_zeros);
        for (uint32_t g = 0; g < groups; g++) {
            uint32_t start = g * opts->group_size;
            uint32_t count = (uint32_t)source->columns - start < opts->group_size
                                 ? (uint32_t)source->columns - start
                                 : opts->group_size;
            for (uint32_t i = 0; i < count; i++) {
                uint32_t k = start + i;
                uint8_t q = (k & 1u) ? (uint8_t)(packed[k >> 1] >> 4)
                                    : (uint8_t)(packed[k >> 1] & 0x0Fu);
                double dequantized =
                    ((double)q - (double)row_zeros[g]) * (double)row_scales[g];
                double difference = (double)row[k] - dequantized;
                if (fabs(difference) > stats->max_absolute)
                    stats->max_absolute = fabs(difference);
                stats->squared_error += difference * difference;
                stats->squared_signal += (double)row[k] * (double)row[k];
            }
        }
        if (!pwrite_full(fd_out, packed, packed_row,
                         entry->packed_offset + r * packed_row)) {
            fail("%s: cannot write packed row", source->name);
            goto failed;
        }
        for (uint32_t i = 0; i < packed_row; i++) {
            hash ^= packed[i];
            hash *= 16777619u;
        }
    }
    if (!pwrite_full(fd_out, scales,
                     (size_t)source->rows * groups * sizeof(float),
                     entry->scales_offset) ||
        !pwrite_full(fd_out, zeros, (size_t)source->rows * groups,
                     entry->zeros_offset)) {
        fail("%s: cannot write scales/zeros", source->name);
        goto failed;
    }
    {
        const uint8_t *scale_bytes = (const uint8_t *)scales;
        size_t scale_count = (size_t)source->rows * groups * sizeof(float);
        size_t zero_count = (size_t)source->rows * groups;
        for (size_t i = 0; i < scale_count; i++) {
            hash ^= scale_bytes[i];
            hash *= 16777619u;
        }
        for (size_t i = 0; i < zero_count; i++) {
            hash ^= zeros[i];
            hash *= 16777619u;
        }
    }
    *checksum_out = hash;
    free(row_raw); free(row); free(packed); free(scales); free(zeros);
    return 1;
failed:
    free(row_raw); free(row); free(packed); free(scales); free(zeros);
    return 0;
}

/* Re-read a converted tensor and compare it with its stored checksum. */
static int verify_tensor(int fd, const h3_w4a8_entry *entry) {
    uint8_t *packed = malloc((size_t)entry->packed_bytes);
    float *scales = malloc((size_t)entry->scales_bytes);
    uint8_t *zeros = malloc((size_t)entry->zeros_bytes);
    int ok = packed && scales && zeros &&
        pread_full(fd, packed, (size_t)entry->packed_bytes,
                   entry->packed_offset) &&
        pread_full(fd, scales, (size_t)entry->scales_bytes,
                   entry->scales_offset) &&
        pread_full(fd, zeros, (size_t)entry->zeros_bytes,
                   entry->zeros_offset) &&
        h3_w4a8_tensor_checksum(packed, (size_t)entry->packed_bytes, scales,
                                (size_t)entry->scales_bytes, zeros,
                                (size_t)entry->zeros_bytes) == entry->checksum;
    free(packed);
    free(scales);
    free(zeros);
    if (!ok) fail("%s: read-back verification failed", entry->name);
    return ok;
}

static void write_manifest_json(const char *path, const h3_w4a8_manifest *m,
                               const convert_stats *stats, uint32_t group_size) {
    FILE *out = fopen(path, "w");
    if (!out) {
        fail("cannot write manifest %s", path);
        return;
    }
    fprintf(out, "{\n  \"format\": \"H3W4A8\",\n  \"version\": %u,\n"
                 "  \"group_size\": %u,\n  \"tensors\": [\n",
            H3_W4A8_VERSION, group_size);
    for (uint32_t i = 0; i < m->count; i++) {
        const h3_w4a8_entry *e = &m->entries[i];
        double rms = stats[i].squared_signal > 0
            ? sqrt(stats[i].squared_error / stats[i].squared_signal) : 0.0;
        fprintf(out, "    {\"name\": \"%s\", \"rows\": %u, \"columns\": %u, "
                     "\"group_size\": %u, \"groups\": %u, "
                     "\"packed_offset\": %" PRIu64 ", \"scales_offset\": %" PRIu64 ", "
                     "\"zeros_offset\": %" PRIu64 ", \"checksum\": %u, "
                     "\"rms_relative_error\": %.6g, \"max_absolute_error\": %.6g, "
                     "\"saturated\": %" PRIu64 "}%s\n",
                e->name, e->rows, e->columns, e->group_size, e->groups,
                e->packed_offset, e->scales_offset, e->zeros_offset,
                e->checksum, rms, stats[i].max_absolute, stats[i].saturated,
                i + 1 == m->count ? "" : ",");
    }
    fprintf(out, "  ]\n}\n");
    fclose(out);
}

int main(int argc, char **argv) {
    const char *inputs[64];
    uint32_t input_count = 0;
    const char *wanted[256];
    uint32_t wanted_count = 0;
    options opts;
    memset(&opts, 0, sizeof(opts));
    opts.group_size = H3_W4A8_DEFAULT_GROUP;
    opts.max_rel_error = 0.10;
    opts.verify = 1;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--input") == 0 && i + 1 < argc) {
            if (input_count >= 64) die_usage("too many --input files");
            inputs[input_count++] = argv[++i];
        } else if (strcmp(arg, "--output") == 0 && i + 1 < argc) {
            opts.output = argv[++i];
        } else if (strcmp(arg, "--group-size") == 0 && i + 1 < argc) {
            opts.group_size = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(arg, "--tensor") == 0 && i + 1 < argc) {
            if (wanted_count >= 256) die_usage("too many --tensor filters");
            wanted[wanted_count++] = argv[++i];
        } else if (strcmp(arg, "--dry-run") == 0) {
            opts.dry_run = 1;
        } else if (strcmp(arg, "--manifest") == 0 && i + 1 < argc) {
            opts.manifest = argv[++i];
        } else if (strcmp(arg, "--max-rel-error") == 0 && i + 1 < argc) {
            opts.max_rel_error = strtod(argv[++i], NULL);
        } else if (strcmp(arg, "--skip-unsupported") == 0) {
            opts.skip_unsupported = 1;
        } else if (strcmp(arg, "--allow-nonfinite") == 0) {
            opts.allow_nonfinite = 1;
        } else if (strcmp(arg, "--no-verify") == 0) {
            opts.verify = 0;
        } else if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            printf("usage: repack --input FILE [--input FILE ...] "
                   "--output OUT [--group-size N] [--tensor NAME] [--dry-run] "
                   "[--manifest JSON] [--max-rel-error R] "
                   "[--skip-unsupported] [--allow-nonfinite] [--no-verify]\n");
            return 0;
        } else {
            die_usage("unknown or incomplete argument");
        }
    }
    if (input_count == 0) die_usage("at least one --input is required");
    if (!opts.dry_run && !opts.output) die_usage("--output is required");
    if (opts.group_size == 0 || opts.group_size > H3_W4A8_MAX_GROUP ||
        (opts.group_size & (opts.group_size - 1)) != 0)
        die_usage("--group-size must be a power of two up to 128");
    opts.wanted = wanted;
    opts.wanted_count = wanted_count;

    source_list sources;
    memset(&sources, 0, sizeof(sources));
    for (uint32_t i = 0; i < input_count; i++) {
        int fd = open(inputs[i], O_RDONLY);
        if (fd < 0) {
            fail("cannot open %s: %s", inputs[i], strerror(errno));
            return 1;
        }
        uint8_t magic[4];
        int is_gguf = pread_full(fd, magic, 4, 0) && memcmp(magic, "GGUF", 4) == 0;
        close(fd);
        int ok = is_gguf
            ? parse_gguf(inputs[i], &sources, opts.skip_unsupported)
            : parse_safetensors(inputs[i], &sources, opts.skip_unsupported);
        if (!ok) return 1;
    }

    /* Filter and build the manifest with aligned offsets. */
    uint32_t selected = 0;
    for (uint32_t i = 0; i < sources.count; i++)
        if (tensor_wanted(&opts, sources.items[i].name)) selected++;
    if (selected == 0) {
        fail("no tensors selected");
        return 1;
    }
    h3_w4a8_manifest manifest;
    manifest.count = selected;
    manifest.entries = calloc(selected, sizeof(h3_w4a8_entry));
    if (!manifest.entries) {
        fail("out of memory");
        return 1;
    }
    source_tensor *order = calloc(selected, sizeof(source_tensor));
    if (!order) {
        fail("out of memory");
        return 1;
    }
    uint32_t at = 0;
    uint64_t cursor = h3_w4a8_align(16u + (uint64_t)selected * 200u);
    for (uint32_t i = 0; i < sources.count; i++) {
        const source_tensor *s = &sources.items[i];
        if (!tensor_wanted(&opts, s->name)) continue;
        h3_w4a8_entry *e = &manifest.entries[at];
        snprintf(e->name, sizeof(e->name), "%s", s->name);
        e->rows = (uint32_t)s->rows;
        e->columns = (uint32_t)s->columns;
        if (s->rows > UINT32_MAX || s->columns > UINT32_MAX) {
            fail("%s: tensor too large for the container", s->name);
            return 1;
        }
        e->group_size = opts.group_size;
        e->groups = (e->columns + opts.group_size - 1u) / opts.group_size;
        e->packed_bytes = (uint64_t)e->rows * ((e->columns + 1u) / 2u);
        e->scales_bytes = (uint64_t)e->rows * e->groups * 4u;
        e->zeros_bytes = (uint64_t)e->rows * e->groups;
        e->packed_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->packed_bytes);
        e->scales_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->scales_bytes);
        e->zeros_offset = cursor;
        cursor = h3_w4a8_align(cursor + e->zeros_bytes);
        order[at] = *s;
        at++;
    }
    uint64_t total_bytes = cursor;

    printf("repack: %u tensors, group %u, output %.2f MiB "
           "(payload %.2f MiB)\n",
           selected, opts.group_size, (double)total_bytes / (1024.0 * 1024.0),
           (double)(total_bytes - h3_w4a8_align(16u + (uint64_t)selected * 200u))
               / (1024.0 * 1024.0));
    if (opts.dry_run) {
        for (uint32_t i = 0; i < selected; i++) {
            const h3_w4a8_entry *e = &manifest.entries[i];
            printf("  %-60s %6u x %-6u %-5s -> packed %8" PRIu64
                   " scales %8" PRIu64 "\n",
                   e->name, e->rows, e->columns,
                   dtype_name(order[i].dtype), e->packed_bytes,
                   e->scales_bytes);
        }
        printf("repack: dry run, nothing written\n");
        return 0;
    }

    int fd_out = open(opts.output, O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd_out < 0) {
        fail("cannot create %s: %s", opts.output, strerror(errno));
        return 1;
    }
    if (ftruncate(fd_out, (off_t)total_bytes) != 0) {
        fail("cannot size %s", opts.output);
        close(fd_out);
        return 1;
    }

    convert_stats *stats = calloc(selected, sizeof(convert_stats));
    if (!stats) {
        fail("out of memory");
        close(fd_out);
        return 1;
    }
    int result = 1;
    for (uint32_t i = 0; i < selected; i++) {
        int fd_in = open(order[i].path, O_RDONLY);
        if (fd_in < 0) {
            fail("cannot reopen %s", order[i].path);
            result = 0;
            break;
        }
        h3_w4a8_entry *e = &manifest.entries[i];
        int ok = convert_tensor(&order[i], fd_in, fd_out, e, &opts, &stats[i],
                                &e->checksum);
        close(fd_in);
        if (!ok) { result = 0; break; }
        double rms = stats[i].squared_signal > 0
            ? sqrt(stats[i].squared_error / stats[i].squared_signal) : 0.0;
        if (rms > opts.max_rel_error) {
            fail("%s: RMS relative error %.4f exceeds %.4f", e->name, rms,
                 opts.max_rel_error);
            result = 0;
            break;
        }
        printf("  %-60s rms %.5f maxabs %.6g sat %" PRIu64 "\n", e->name, rms,
               stats[i].max_absolute, stats[i].saturated);
    }
    if (result) {
        /* Checksums are known only after conversion, so the header goes in
         * last; the data regions were written at their precomputed offsets. */
        FILE *header_file = fdopen(dup(fd_out), "r+b");
        char error[512];
        if (!header_file ||
            !h3_w4a8_write_header(header_file, &manifest, error,
                                  sizeof(error))) {
            fail("cannot write container header");
            if (header_file) fclose(header_file);
            result = 0;
        } else {
            fclose(header_file);
        }
    }
    if (result && opts.verify) {
        for (uint32_t i = 0; i < selected; i++) {
            if (!verify_tensor(fd_out, &manifest.entries[i])) {
                result = 0;
                break;
            }
        }
    }
    if (result && opts.manifest)
        write_manifest_json(opts.manifest, &manifest, stats, opts.group_size);
    close(fd_out);
    if (result) {
        printf("repack: wrote %s\n", opts.output);
    } else {
        unlink(opts.output);
    }
    free(stats);
    free(order);
    h3_w4a8_manifest_free(&manifest);
    free(sources.items);
    return result ? 0 : 1;
}
