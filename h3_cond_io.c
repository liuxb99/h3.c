#include "h3_cond_io.h"

#include <CommonCrypto/CommonDigest.h>

#include <dirent.h>
#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <mach/mach.h>

#define H3_COND_MAGIC0 'H'
#define H3_COND_MAGIC1 '3'
#define H3_COND_MAGIC2 'C'
#define H3_COND_MAGIC3 '1'
#define H3_COND_VERSION 2u

#define DTYPE_BF16 1u
#define DTYPE_F32 2u
#define DTYPE_U8 3u
#define DTYPE_U32 4u

#define MAX_META_KV 16u
#define MAX_TENSORS 8u
#define META_KEY_MAX 64u
#define META_VAL_MAX 16384u
#define TAP_MAX 128u

static void h3_cond_fail(char *error, size_t error_size, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    if (error && error_size) vsnprintf(error, error_size, fmt, args);
    va_end(args);
}

static int h3_cond_dtype_bytes(uint32_t dtype) {
    switch (dtype) {
        case DTYPE_BF16: return 2;
        case DTYPE_F32: return 4;
        case DTYPE_U8: return 1;
        case DTYPE_U32: return 4;
        default: return -1;
    }
}

static void h3_cond_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static void h3_cond_le64(uint8_t *p, uint64_t v) {
    for (int i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (8 * i)) & 0xffu);
}

static uint32_t h3_cond_rd32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t h3_cond_rd64(const uint8_t *p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) v |= (uint64_t)p[i] << (8 * i);
    return v;
}

static void h3_cond_hex(const uint8_t digest[32], char out[65]) {
    for (int i = 0; i < 32; i++) sprintf(out + 2 * i, "%02x", digest[i]);
    out[64] = '\0';
}

/* Feed one whole file into an in-progress SHA256 context. */
static int h3_cond_feed_file(CC_SHA256_CTX *ctx, const char *path,
                             uint64_t *bytes_fed, char *error,
                             size_t error_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        h3_cond_fail(error, error_size, "cannot open %s", path);
        return 0;
    }
    static const size_t CHUNK = 1u << 22;
    uint8_t *chunk = malloc(CHUNK);
    if (!chunk) {
        fclose(f);
        h3_cond_fail(error, error_size, "out of memory hashing %s", path);
        return 0;
    }
    uint64_t total = 0;
    size_t got;
    while ((got = fread(chunk, 1, CHUNK, f)) > 0) {
        CC_SHA256_Update(ctx, chunk, (CC_LONG)got);
        total += got;
        if (got < CHUNK) break;
    }
    free(chunk);
    if (ferror(f)) {
        fclose(f);
        h3_cond_fail(error, error_size, "read error on %s", path);
        return 0;
    }
    fclose(f);
    if (bytes_fed) *bytes_fed = total;
    return 1;
}

static int h3_cond_sha_file(const char *path, char hex[65], uint64_t *size_out,
                            char *error, size_t error_size) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    uint64_t bytes = 0;
    if (!h3_cond_feed_file(&ctx, path, &bytes, error, error_size)) return 0;
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    h3_cond_hex(digest, hex);
    if (size_out) *size_out = bytes;
    return 1;
}

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_cond_grow;

static int h3_cond_grow_append(h3_cond_grow *buf, const char *src,
                               size_t extra) {
    if (extra > 0 && buf->length + extra + 1 > buf->capacity) {
        size_t want = (buf->length + extra + 1 + 4095) & ~(size_t)4095;
        if (want < buf->length + extra + 1) return 0;
        char *grown = realloc(buf->text, want);
        if (!grown) return 0;
        buf->text = grown;
        buf->capacity = want;
    }
    if (extra) {
        memcpy(buf->text + buf->length, src, extra);
        buf->length += extra;
    }
    if (buf->text) buf->text[buf->length] = '\0';
    return 1;
}

/* TE directory manifest: every regular file except the engine shader,
 * name-sorted, as "name\tsize_bytes\tsha256hex\n". */
static int h3_cond_te_manifest(const char *te_dir, char **manifest_out,
                               char model_hex[65], char *error,
                               size_t error_size) {
    DIR *dir = opendir(te_dir);
    if (!dir) {
        h3_cond_fail(error, error_size, "cannot open TE directory %s", te_dir);
        return 0;
    }
    char **names = NULL;
    size_t count = 0, cap = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) != NULL) {
        if (!strcmp(entry->d_name, ".") || !strcmp(entry->d_name, ".."))
            continue;
        if (!strcmp(entry->d_name, "h3_shaders.metal")) continue;
        char full[4096];
        if (snprintf(full, sizeof(full), "%s/%s", te_dir, entry->d_name) >=
            (int)sizeof(full))
            continue;
        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (count == cap) {
            cap = cap ? cap * 2 : 16;
            char **grown = realloc(names, cap * sizeof(*names));
            if (!grown) {
                for (size_t i = 0; i < count; i++) free(names[i]);
                free(names);
                closedir(dir);
                h3_cond_fail(error, error_size,
                             "out of memory reading TE manifest");
                return 0;
            }
            names = grown;
        }
        names[count++] = strdup(entry->d_name);
        if (!names[count - 1]) {
            for (size_t i = 0; i < count - 1; i++) free(names[i]);
            free(names);
            closedir(dir);
            h3_cond_fail(error, error_size, "out of memory reading TE manifest");
            return 0;
        }
    }
    closedir(dir);
    for (size_t a = 1; a < count; a++) {
        char *key = names[a];
        size_t b = a;
        while (b > 0 && strcmp(names[b - 1], key) > 0) {
            names[b] = names[b - 1];
            b--;
        }
        names[b] = key;
    }
    h3_cond_grow manifest = {malloc(4096), 0, 4096};
    if (!manifest.text) {
        for (size_t i = 0; i < count; i++) free(names[i]);
        free(names);
        h3_cond_fail(error, error_size, "out of memory building TE manifest");
        return 0;
    }
    for (size_t i = 0; i < count; i++) {
        char full[4096];
        if (snprintf(full, sizeof(full), "%s/%s", te_dir, names[i]) >=
            (int)sizeof(full)) {
            h3_cond_fail(error, error_size, "TE file path too long: %s",
                         names[i]);
            goto manifest_cleanup;
        }
        char hex[65];
        uint64_t bytes = 0;
        struct stat st;
        /* H3_COND_MANIFEST_HASH=off: name+size manifest without the
         * per-file content hash. A 66.7 GB native TE dir otherwise costs
         * half an hour of pure IO on every --dump-cond / replay pair,
         * defeating the whole point of the cond-file path (TE is never
         * loaded there). Symmetric: dump and load must BOTH run with the
         * same setting or the strict manifest compare fails closed. */
        static int manifest_hash_off = -1;
        if (manifest_hash_off < 0) {
            const char *flag = getenv("H3_COND_MANIFEST_HASH");
            manifest_hash_off = flag && !strcmp(flag, "off");
        }
        if (stat(full, &st) != 0)
            goto manifest_cleanup;
        if (manifest_hash_off) {
            strcpy(hex, "na");
        } else if (!h3_cond_sha_file(full, hex, &bytes, error, error_size)) {
            goto manifest_cleanup;
        }
        char line[4400];
        int n = snprintf(line, sizeof(line), "%s\t%llu\t%s\n", names[i],
                         (unsigned long long)(st.st_size >= 0
                                                  ? (unsigned long long)
                                                        st.st_size
                                                  : 0ull),
                         hex);
        if (n < 0 || !h3_cond_grow_append(&manifest, line, (size_t)n)) {
            h3_cond_fail(error, error_size, "out of memory building TE manifest");
            goto manifest_cleanup;
        }
    }
    for (size_t i = 0; i < count; i++) free(names[i]);
    free(names);
    names = NULL;
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(manifest.text, (CC_LONG)manifest.length, digest);
    h3_cond_hex(digest, model_hex);
    *manifest_out = manifest.text;
    return 1;
manifest_cleanup:
    for (size_t i = 0; i < count; i++) free(names[i]);
    free(names);
    free(manifest.text);
    return 0;
}

static int h3_cond_tokenizer_sha(const char *tokenizer_json, char hex[65],
                                 const char **source_out, char *error,
                                 size_t error_size) {
    char dir[4096];
    const char *slash = strrchr(tokenizer_json, '/');
    if (!slash) strcpy(dir, ".");
    else if (snprintf(dir, sizeof(dir), "%.*s", (int)(slash - tokenizer_json),
                      tokenizer_json) >= (int)sizeof(dir)) {
        h3_cond_fail(error, error_size, "tokenizer path too long");
        return 0;
    }
    char vocab[4200], merges[4200];
    if (snprintf(vocab, sizeof(vocab), "%s/vocab.json", dir) >=
            (int)sizeof(vocab) ||
        snprintf(merges, sizeof(merges), "%s/merges.txt", dir) >=
            (int)sizeof(merges)) {
        h3_cond_fail(error, error_size, "tokenizer path too long");
        return 0;
    }
    struct stat st_v, st_m;
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    if (stat(vocab, &st_v) == 0 && S_ISREG(st_v.st_mode) &&
        stat(merges, &st_m) == 0 && S_ISREG(st_m.st_mode)) {
        if (!h3_cond_feed_file(&ctx, vocab, NULL, error, error_size) ||
            !h3_cond_feed_file(&ctx, merges, NULL, error, error_size))
            return 0;
        *source_out = "vocab+merges";
    } else {
        if (!h3_cond_feed_file(&ctx, tokenizer_json, NULL, error, error_size))
            return 0;
        *source_out = "tokenizer_json";
    }
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &ctx);
    h3_cond_hex(digest, hex);
    return 1;
}

/* Extract the first "model_type" string value from config.json (no full
 * JSON parser needed for one scalar). */
static int h3_cond_model_type(const char *te_dir, char out[64],
                              char *error, size_t error_size) {
    char path[4200];
    if (snprintf(path, sizeof(path), "%s/config.json", te_dir) >=
        (int)sizeof(path)) {
        h3_cond_fail(error, error_size, "config path too long");
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    static const size_t CAP = 256u * 1024u;
    char *buf = malloc(CAP);
    if (!buf) {
        fclose(f);
        h3_cond_fail(error, error_size, "out of memory reading config.json");
        return 0;
    }
    size_t n = fread(buf, 1, CAP - 1, f);
    fclose(f);
    buf[n] = '\0';
    const char *key = strstr(buf, "\"model_type\"");
    int found = 0;
    if (key) {
        const char *colon = strchr(key + 12, ':');
        if (colon) {
            const char *quote = strchr(colon, '"');
            if (quote) {
                size_t i = 0;
                const char *p = quote + 1;
                while (*p && *p != '"' && i < 63) out[i++] = *p++;
                out[i] = '\0';
                found = 1;
            }
        }
    }
    free(buf);
    return found;
}

typedef struct {
    const char *name;
    uint32_t dtype;
    uint64_t dims[2];
    uint32_t n_dims;
    const char *tap;
    const void *bytes;
    uint64_t nbytes;
} h3_cond_tensor;

typedef struct {
    uint8_t *b;
    size_t n, cap;
} h3_cond_hdr;

static int h3_cond_hdr_put(h3_cond_hdr *h, const void *src, size_t extra) {
    if (h->n + extra > h->cap) {
        size_t want = (h->n + extra + (1u << 16)) & ~(size_t)4095;
        uint8_t *grown = realloc(h->b, want);
        if (!grown) return 0;
        h->b = grown;
        h->cap = want;
    }
    memcpy(h->b + h->n, src, extra);
    h->n += extra;
    return 1;
}

static int h3_cond_hdr_kv(h3_cond_hdr *h, const char *key, const char *val) {
    /* lengths include the terminating NUL (shared spec convention) */
    uint32_t kl = (uint32_t)strlen(key) + 1, vl = (uint32_t)strlen(val) + 1;
    uint8_t scratch[8];
    h3_cond_le32(scratch, kl);
    if (!h3_cond_hdr_put(h, scratch, 4)) return 0;
    if (!h3_cond_hdr_put(h, key, kl)) return 0;
    h3_cond_le32(scratch, vl);
    if (!h3_cond_hdr_put(h, scratch, 4)) return 0;
    if (!h3_cond_hdr_put(h, val, vl)) return 0;
    return 1;
}

static int h3_cond_sha_payload(FILE *f, const void *src, uint64_t nbytes,
                               CC_SHA256_CTX *ctx) {
    static const size_t CHUNK = 1u << 22;
    const uint8_t *p = src;
    uint64_t left = nbytes;
    while (left) {
        size_t take = left > CHUNK ? CHUNK : (size_t)left;
        CC_SHA256_Update(ctx, p, (CC_LONG)take);
        if (fwrite(p, 1, take, f) != take) return 0;
        p += take;
        left -= take;
    }
    return 1;
}

int h3_cond_io_dump(const char *path, const char *te_dir,
                    const char *tokenizer_json, const char *prompt,
                    const char *negative_prompt,
                    const uint32_t *token_ids, size_t token_id_count,
                    const h3_text_embedding *text,
                    const float *video_rows, size_t video_elements,
                    const float *audio_rows, size_t audio_elements,
                    const char *mask_note,
                    char out_sha_hex[65], size_t *out_bytes,
                    size_t *out_tensors,
                    char *error, size_t error_size) {
    error[0] = '\0';
    if (!path || !path[0] || !text || !text->values || !text->tokens ||
        !text->width) {
        h3_cond_fail(error, error_size, "dump-cond: nothing to dump");
        return 0;
    }
    if (!prompt || !prompt[0]) {
        h3_cond_fail(error, error_size, "dump-cond: prompt required");
        return 0;
    }
    if (!te_dir || !tokenizer_json) {
        h3_cond_fail(error, error_size,
                     "dump-cond: TE model and tokenizer paths are required "
                     "for the identity header");
        return 0;
    }
    char te_manifest_hex[65], tokenizer_hex[65];
    char *te_manifest_text = NULL;
    const char *tokenizer_source = "none";
    char tokenizer_id[64] = "unknown";
    if (!h3_cond_te_manifest(te_dir, &te_manifest_text, te_manifest_hex,
                             error, error_size))
        return 0;
    if (!h3_cond_tokenizer_sha(tokenizer_json, tokenizer_hex, &tokenizer_source,
                               error, error_size)) {
        free(te_manifest_text);
        return 0;
    }
    {
        char probe[64];
        if (h3_cond_model_type(te_dir, probe, error, error_size))
            memcpy(tokenizer_id, probe, sizeof(probe));
    }
    h3_cond_tensor tensors[MAX_TENSORS];
    size_t tensor_count = 0;
    tensors[tensor_count++] = (h3_cond_tensor){"cond_text_values", DTYPE_BF16,
        {(uint64_t)text->width, (uint64_t)text->tokens}, 2,
        "te.final_language_hidden", text->values,
        (uint64_t)text->width * (uint64_t)text->tokens * 2ull};
    if (text->tags)
        tensors[tensor_count++] = (h3_cond_tensor){"cond_text_tags", DTYPE_U8,
            {(uint64_t)text->tokens, 0}, 1, "tokenizer.span_marks",
            text->tags, (uint64_t)text->tokens};
    if (video_rows && video_elements)
        tensors[tensor_count++] = (h3_cond_tensor){"cond_video_rows", DTYPE_F32,
            {(uint64_t)video_elements, 0}, 1, "video_vae.encoder.patchify96",
            video_rows, (uint64_t)video_elements * 4ull};
    if (audio_rows && audio_elements)
        tensors[tensor_count++] = (h3_cond_tensor){"cond_audio_rows", DTYPE_F32,
            {(uint64_t)audio_elements, 0}, 1, "audio_vae.encoder.latents",
            audio_rows, (uint64_t)audio_elements * 4ull};
    if (token_ids && token_id_count)
        tensors[tensor_count++] = (h3_cond_tensor){"cond_token_ids", DTYPE_U32,
            {(uint64_t)token_id_count, 0}, 1,
            "tokenizer.encode(audit copy, not consumed by DiT)",
            token_ids, (uint64_t)token_id_count * 4ull};

    char conditioned[2] = {(char)('0' + (video_elements || audio_elements ?
                                             1 : 0)), 0};
    h3_cond_hdr header = {malloc(8192), 0, 8192};
    if (!header.b) {
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "out of memory building cond header");
        return 0;
    }
    static const char magic[4] = {H3_COND_MAGIC0, H3_COND_MAGIC1,
                                  H3_COND_MAGIC2, H3_COND_MAGIC3};
    uint8_t scratch[8];
    h3_cond_hdr_put(&header, magic, 4);
    h3_cond_le32(scratch, H3_COND_VERSION);
    h3_cond_hdr_put(&header, scratch, 4);
    const char *format_note =
        "H3C1 conditioning exchange for the distributed TE service: "
        "engine has no negative-prompt conditioning branch this revision; "
        "negative_prompt is stored verbatim and empty means none";
    h3_cond_le32(scratch, 11);
    h3_cond_hdr_put(&header, scratch, 4);
    if (!h3_cond_hdr_kv(&header, "engine", "h3c r17_te_lifecycle") ||
        !h3_cond_hdr_kv(&header, "format_note", format_note) ||
        !h3_cond_hdr_kv(&header, "prompt", prompt) ||
        !h3_cond_hdr_kv(&header, "negative_prompt",
                        negative_prompt ? negative_prompt : "") ||
        !h3_cond_hdr_kv(&header, "tokenizer_id", tokenizer_id) ||
        !h3_cond_hdr_kv(&header, "tokenizer_sha256", tokenizer_hex) ||
        !h3_cond_hdr_kv(&header, "tokenizer_sha256_source", tokenizer_source) ||
        !h3_cond_hdr_kv(&header, "te_model_sha256", te_manifest_hex) ||
        !h3_cond_hdr_kv(&header, "te_manifest", te_manifest_text) ||
        !h3_cond_hdr_kv(&header, "mask", mask_note ? mask_note : "none") ||
        !h3_cond_hdr_kv(&header, "conditioned", conditioned)) {
        free(header.b);
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "out of memory building cond header");
        return 0;
    }
    h3_cond_le32(scratch, (uint32_t)tensor_count);
    h3_cond_hdr_put(&header, scratch, 4);
    for (size_t t = 0; t < tensor_count; t++) {
        const h3_cond_tensor *spec = &tensors[t];
        h3_cond_le32(scratch, (uint32_t)strlen(spec->name) + 1);
        h3_cond_hdr_put(&header, scratch, 4);
        h3_cond_hdr_put(&header, spec->name, strlen(spec->name) + 1);
        h3_cond_le32(scratch, spec->dtype);
        h3_cond_hdr_put(&header, scratch, 4);
        h3_cond_le32(scratch, spec->n_dims);
        h3_cond_hdr_put(&header, scratch, 4);
        for (uint32_t d = 0; d < spec->n_dims; d++) {
            uint8_t dim_le[8];
            h3_cond_le64(dim_le, spec->dims[d]);
            h3_cond_hdr_put(&header, dim_le, 8);
        }
        h3_cond_le32(scratch, (uint32_t)strlen(spec->tap) + 1);
        h3_cond_hdr_put(&header, scratch, 4);
        h3_cond_hdr_put(&header, spec->tap, strlen(spec->tap) + 1);
        uint8_t len_le[8];
        h3_cond_le64(len_le, spec->nbytes);
        h3_cond_hdr_put(&header, len_le, 8);
    }

    char tmp_path[4300];
    if (snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld", path,
                 (long)getpid()) >= (int)sizeof(tmp_path)) {
        free(header.b);
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "cond path too long");
        return 0;
    }
    remove(tmp_path);
    FILE *f = fopen(tmp_path, "wb");
    if (!f) {
        free(header.b);
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "cannot open %s for writing", tmp_path);
        return 0;
    }
    int wrote = fwrite(header.b, 1, header.n, f) == header.n;
    free(header.b);
    CC_SHA256_CTX payload_ctx;
    CC_SHA256_Init(&payload_ctx);
    if (wrote) {
        for (size_t t = 0; t < tensor_count; t++)
            h3_cond_sha_payload(f, tensors[t].bytes, tensors[t].nbytes,
                                &payload_ctx);
        uint8_t tail = 0x01;
        wrote = fwrite(&tail, 1, 1, f) == 1;
        uint8_t digest[CC_SHA256_DIGEST_LENGTH];
        CC_SHA256_Final(digest, &payload_ctx);
        wrote = wrote && fwrite(digest, 1, 32, f) == 32;
        h3_cond_hex(digest, out_sha_hex);
    }
    fflush(f);
    long total_bytes = ftell(f);
    int close_ok = fclose(f) == 0;
    if (!wrote || !close_ok) {
        remove(tmp_path);
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "write error on %s", tmp_path);
        return 0;
    }
    if (rename(tmp_path, path) != 0) {
        remove(tmp_path);
        free(te_manifest_text);
        h3_cond_fail(error, error_size, "cannot install %s: errno %d", path,
                     errno);
        return 0;
    }
    free(te_manifest_text);
    if (out_bytes) *out_bytes = (size_t)(total_bytes > 0 ? total_bytes : 0);
    if (out_tensors) *out_tensors = tensor_count;
    return 1;
}

#define H3_COND_NEED(bytes)                                              \
    do {                                                                 \
        if ((size_t)(end - at) < (size_t)(bytes)) goto malformed;        \
    } while (0)

typedef struct {
    const char *key;
    const char *val;
} h3_cond_kv;

static const char *h3_cond_meta_get(const h3_cond_kv *meta, size_t count,
                                    const char *key) {
    for (size_t i = 0; i < count; i++)
        if (!strcmp(meta[i].key, key)) return meta[i].val;
    return NULL;
}

int h3_cond_io_load(const char *path, const char *te_dir,
                    const char *tokenizer_json,
                    const char *expected_prompt,
                    h3_cond_io_result *out,
                    char *error, size_t error_size) {
    error[0] = '\0';
    memset(out, 0, sizeof(*out));
    size_t parsed_count = 0;
    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < 64) {
        h3_cond_fail(error, error_size, "cond-file: cannot stat %s", path);
        return 0;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    static const uint64_t FILE_CAP = 1ull << 31;
    if (file_size > FILE_CAP) {
        h3_cond_fail(error, error_size, "cond-file: file too large (%llu B)",
                     (unsigned long long)file_size);
        return 0;
    }
    FILE *f = fopen(path, "rb");
    if (!f) {
        h3_cond_fail(error, error_size, "cond-file: cannot open %s", path);
        return 0;
    }
    uint8_t *base = malloc((size_t)file_size);
    if (!base) {
        fclose(f);
        h3_cond_fail(error, error_size, "out of memory reading cond file");
        return 0;
    }
    if (fread(base, 1, (size_t)file_size, f) != (size_t)file_size) {
        fclose(f);
        free(base);
        h3_cond_fail(error, error_size, "cond-file: short read on %s", path);
        return 0;
    }
    fclose(f);
    uint8_t *at = base, *end = base + file_size;
    if (at[0] != H3_COND_MAGIC0 || at[1] != H3_COND_MAGIC1 ||
        at[2] != H3_COND_MAGIC2 || at[3] != H3_COND_MAGIC3)
        goto malformed;
    at += 4;
    if (h3_cond_rd32(at) != H3_COND_VERSION) goto malformed;
    at += 4;
    uint32_t n_meta = h3_cond_rd32(at);
    at += 4;
    if (n_meta > MAX_META_KV || n_meta < 11) goto malformed;
    h3_cond_kv meta[MAX_META_KV];
    size_t meta_count = 0;
    for (uint32_t i = 0; i < n_meta; i++) {
        H3_COND_NEED(4);
        uint32_t kl = h3_cond_rd32(at);
        at += 4;
        /* string lengths include the terminating NUL (shared spec) */
        H3_COND_NEED(kl + 4);
        if (kl < 2 || kl >= META_KEY_MAX) goto malformed;
        meta[meta_count].key = (const char *)at;
        at += kl;
        uint32_t vl = h3_cond_rd32(at);
        at += 4;
        H3_COND_NEED(vl + 1);
        if (vl < 1 || vl >= META_VAL_MAX) goto malformed;
        meta[meta_count].val = (const char *)at;
        at += vl;
        meta_count++;
    }
    if (meta_count != n_meta) goto malformed;
    static const char *const required[] = {"engine", "format_note", "prompt",
        "negative_prompt", "tokenizer_id", "tokenizer_sha256",
        "tokenizer_sha256_source", "te_model_sha256", "te_manifest", "mask",
        "conditioned"};
    /* negative_prompt is present-but-may-be-empty: the writer (above, the
     * h3_cond_hdr_kv "negative_prompt" call) documents "empty means none"
     * and emits "" verbatim, so demanding a non-empty value here rejected
     * every prompt-only dump the engine itself produces (first seen on the
     * r06_te_q5_k_m_full64.cond first-MP4 run 2026-12-06). All other keys
     * stay fail-closed non-empty. */
    for (size_t r = 0; r < sizeof(required) / sizeof(required[0]); r++) {
        const char *value = h3_cond_meta_get(meta, meta_count, required[r]);
        if (!value ||
            (!value[0] && strcmp(required[r], "negative_prompt") != 0)) {
            h3_cond_fail(error, error_size,
                         "cond-file: required meta key '%s' missing or empty",
                         required[r]);
            goto fail;
        }
    }
    if (expected_prompt &&
        strcmp(h3_cond_meta_get(meta, meta_count, "prompt"),
               expected_prompt) != 0) {
        h3_cond_fail(error, error_size,
                     "cond-file: prompt mismatch (file was dumped for a "
                     "different prompt)");
        goto fail;
    }
    H3_COND_NEED(4);
    uint32_t n_tensors = h3_cond_rd32(at);
    at += 4;
    if (n_tensors == 0 || n_tensors > MAX_TENSORS) goto malformed;
    typedef struct {
        const char *name;
        uint32_t dtype;
        uint64_t dims[2];
        uint32_t n_dims;
        uint64_t nbytes;
        const uint8_t *payload;
    } h3_cond_parsed;
    h3_cond_parsed parsed[MAX_TENSORS];
    for (uint32_t t = 0; t < n_tensors; t++) {
        H3_COND_NEED(4);
        uint32_t nl = h3_cond_rd32(at);
        at += 4;
        H3_COND_NEED(nl + 8);
        if (nl < 2 || nl > 65) goto malformed; /* length includes NUL */
        char name[66];
        memcpy(name, at, nl - 1);
        name[nl - 1] = '\0';
        at += nl;
        uint32_t dtype = h3_cond_rd32(at);
        at += 4;
        int elem = h3_cond_dtype_bytes(dtype);
        if (elem < 0) goto malformed;
        uint32_t n_dims = h3_cond_rd32(at);
        at += 4;
        if (n_dims != 1 && n_dims != 2) goto malformed;
        H3_COND_NEED(n_dims * 8 + 4);
        uint64_t dims[2] = {1, 1};
        for (uint32_t d = 0; d < n_dims; d++) dims[d] = h3_cond_rd64(at + d * 8);
        at += n_dims * 8;
        uint32_t tl = h3_cond_rd32(at);
        at += 4;
        H3_COND_NEED(tl + 8);
        if (tl < 1 || tl >= TAP_MAX) goto malformed; /* length includes NUL */
        at += tl;
        uint64_t nbytes = h3_cond_rd64(at);
        at += 8;
        if (strcmp(name, "cond_text_values") == 0) {
            if (dtype != DTYPE_BF16 || n_dims != 2 || dims[0] == 0 ||
                dims[1] == 0)
                goto malformed;
        } else if (strcmp(name, "cond_text_tags") == 0) {
            if (dtype != DTYPE_U8 || n_dims != 1) goto malformed;
        } else if (strcmp(name, "cond_video_rows") == 0 ||
                   strcmp(name, "cond_audio_rows") == 0) {
            if (dtype != DTYPE_F32 || n_dims != 1) goto malformed;
        } else if (strcmp(name, "cond_token_ids") == 0) {
            if (dtype != DTYPE_U32 || n_dims != 1) goto malformed;
        } else {
            h3_cond_fail(error, error_size,
                         "cond-file: unknown tensor '%s' (fail closed)", name);
            goto fail;
        }
        for (size_t d = 0; d < parsed_count; d++)
            if (!strcmp(parsed[d].name, name)) {
                h3_cond_fail(error, error_size,
                             "cond-file: duplicate tensor '%s'", name);
                goto fail;
            }
        if (nbytes % (uint64_t)elem != 0) goto malformed;
        uint64_t elements = nbytes / (uint64_t)elem;
        uint64_t expect = 1;
        for (uint32_t d = 0; d < n_dims; d++) {
            if (dims[d] != 0 && expect > FILE_CAP / dims[d]) goto malformed;
            expect *= dims[d] ? dims[d] : 1;
        }
        if (expect != elements) goto malformed;
        char *name_heap = strdup(name);
        if (!name_heap) goto malformed;
        parsed[parsed_count++] = (h3_cond_parsed){name_heap, dtype,
            {dims[0], dims[1]}, n_dims, nbytes, NULL};
    }
    /* payload blob follows the whole tensor table (shared spec) */
    uint64_t payload_bytes = 0;
    for (size_t t = 0; t < parsed_count; t++) {
        payload_bytes += parsed[t].nbytes;
        if (payload_bytes > FILE_CAP) goto malformed;
    }
    const uint8_t *payload = at;
    if (payload + payload_bytes + 33 != end) goto malformed;
    if (payload[payload_bytes] != 0x01) goto malformed;
    {
        const uint8_t *off = payload;
        for (size_t t = 0; t < parsed_count; t++) {
            parsed[t].payload = off;
            off += parsed[t].nbytes;
        }
    }
    at = (uint8_t *)payload + payload_bytes; /* trailer */
    CC_SHA256_CTX payload_ctx;
    CC_SHA256_Init(&payload_ctx);
    CC_SHA256_Update(&payload_ctx, payload, (CC_LONG)payload_bytes);
    uint8_t digest[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(digest, &payload_ctx);
    if (memcmp(digest, at + 1, 32) != 0) {
        h3_cond_fail(error, error_size,
                     "cond-file: payload SHA256 mismatch (file corrupted)");
        goto fail;
    }
    const h3_cond_parsed *values = NULL, *tags = NULL, *video = NULL,
                          *audio = NULL, *ids = NULL;
    for (size_t t = 0; t < parsed_count; t++) {
        const char *name = parsed[t].name;
        if (!strcmp(name, "cond_text_values")) values = &parsed[t];
        else if (!strcmp(name, "cond_text_tags")) tags = &parsed[t];
        else if (!strcmp(name, "cond_video_rows")) video = &parsed[t];
        else if (!strcmp(name, "cond_audio_rows")) audio = &parsed[t];
        else ids = &parsed[t];
    }
    if (!values) goto malformed;
    if (tags && (tags->dims[0] != values->dims[1] ||
                 tags->nbytes != values->dims[1]))
        goto malformed;
    out->text.tokens = (size_t)values->dims[1];
    out->text.width = (size_t)values->dims[0];
    out->text.values = malloc((size_t)values->nbytes);
    if (!out->text.values) goto oom;
    memcpy(out->text.values, values->payload, (size_t)values->nbytes);
    if (tags) {
        out->text.tags = malloc((size_t)tags->nbytes);
        if (!out->text.tags) goto oom;
        memcpy(out->text.tags, tags->payload, (size_t)tags->nbytes);
    }
    if (video) {
        out->video_elements = (size_t)video->dims[0];
        out->video_rows = malloc((size_t)video->nbytes);
        if (!out->video_rows) goto oom;
        memcpy(out->video_rows, video->payload, (size_t)video->nbytes);
    }
    if (audio) {
        out->audio_elements = (size_t)audio->dims[0];
        out->audio_rows = malloc((size_t)audio->nbytes);
        if (!out->audio_rows) goto oom;
        memcpy(out->audio_rows, audio->payload, (size_t)audio->nbytes);
    }
    if (ids) out->token_id_count = (size_t)ids->dims[0];
    out->conditioned = (video || audio) ? 1 : 0;

    /* Identity verification (fail closed where recomputable). */
    int trust_mode = 0;
    char note[192] = "";
    if (tokenizer_json) {
        char hex[65];
        const char *source = "none";
        if (!h3_cond_tokenizer_sha(tokenizer_json, hex, &source, error,
                                   error_size))
            goto fail;
        if (strcmp(hex, h3_cond_meta_get(meta, meta_count,
                                         "tokenizer_sha256")) != 0) {
            h3_cond_fail(error, error_size,
                         "cond-file: tokenizer SHA256 mismatch (computed %s)",
                         hex);
            goto fail;
        }
        strcat(note, "tokenizer verified; ");
    }
    const char *identity_env = getenv("H3_R17_IDENTITY");
    if (te_dir && identity_env && !strcmp(identity_env, "off")) {
        strcat(note, "TE re-hash skipped (H3_R17_IDENTITY=off)");
    } else if (te_dir) {
        DIR *probe = opendir(te_dir);
        if (probe) {
            closedir(probe);
            char *manifest_text = NULL;
            char hex[65];
            if (!h3_cond_te_manifest(te_dir, &manifest_text, hex, error,
                                     error_size))
                goto fail;
            int bad_model = strcmp(
                hex, h3_cond_meta_get(meta, meta_count,
                                      "te_model_sha256")) != 0;
            int bad_manifest = strcmp(
                manifest_text, h3_cond_meta_get(meta, meta_count,
                                                "te_manifest")) != 0;
            free(manifest_text);
            if (bad_model || bad_manifest) {
                h3_cond_fail(error, error_size,
                             "cond-file: TE weight manifest mismatch "
                             "(computed %s) — local TE differs from the TE "
                             "that produced this conditioning", hex);
                goto fail;
            }
            strcat(note, "TE manifest verified");
        } else {
            trust_mode = 1;
            strcat(note, "TE directory absent: identity trusted from file "
                          "(remote consumer mode)");
        }
    } else {
        trust_mode = 1;
        strcat(note, "identity trusted from file header (no local TE given)");
    }
    (void)trust_mode;
    snprintf(out->identity_note, sizeof(out->identity_note), "%s", note);
    for (size_t t = 0; t < parsed_count; t++) free((void *)parsed[t].name);
    free(base);
    return 1;
oom:
    h3_cond_fail(error, error_size, "out of memory materializing cond file");
    goto fail;
malformed:
    h3_cond_fail(error, error_size, "cond-file: malformed H3C1 container");
fail:
    for (size_t t = 0; t < parsed_count; t++) free((void *)parsed[t].name);
    if (out->text.values) { free(out->text.values); out->text.values = NULL; }
    if (out->text.tags) { free(out->text.tags); out->text.tags = NULL; }
    if (out->video_rows) { free(out->video_rows); out->video_rows = NULL; }
    if (out->audio_rows) { free(out->audio_rows); out->audio_rows = NULL; }
    free(base);
    return 0;
}

size_t h3_cond_io_resident_mib(void) {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info,
                  &count) != KERN_SUCCESS)
        return 0;
    return (size_t)((uint64_t)info.phys_footprint >> 20);
}
