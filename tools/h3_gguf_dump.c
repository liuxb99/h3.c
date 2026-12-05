/* tools/h3_gguf_dump.c — R08: dequantize GGUF tensors to plain f32 raw files.
 *
 * Feeds the NumPy oracle-semantics emulation: every tensor the h3.c weight
 * registry carries (h3_dit_gguf_scan map) is expanded through the bit-exact
 * CPU reference path h3_dit_gguf_expand_f32 (IQ1_S via the R3 dequant
 * reference, f16/bf16/f32 widened element-wise) and written as
 *   <engine_name with '.'->'_'>.f32.raw
 * in GGUF file row order (rows = output features; no engine interleave map).
 * A manifest.tsv lists name, ggml type, rows, cols, element count.
 *
 * Usage:
 *   h3_gguf_dump <model.gguf> --list
 *   h3_gguf_dump <model.gguf> --dump <outdir> [substr ...]
 * Substrings filter engine names (name WITHOUT the model.diffusion_model.
 * prefix); with none, every registry entry is dumped.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "h3_dit_gguf.h"

static int write_raw(const char *out_dir, const char *engine_name,
                     const float *data, size_t elements, char **manifest,
                     size_t *manifest_len, const h3_dit_gguf_entry *e) {
    char path[1024], line[1024];
    char safe[512];
    size_t i;
    for (i = 0; engine_name[i] != '\0' && i < sizeof(safe) - 64u; i++) {
        safe[i] = engine_name[i] == '.' ? '_' : engine_name[i];
    }
    safe[i] = '\0';
    snprintf(path, sizeof(path), "%s/%s.f32.raw", out_dir, safe);
    FILE *f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return 0;
    }
    if (elements != fwrite(data, sizeof(float), elements, f)) {
        fprintf(stderr, "short write %s\n", path);
        fclose(f);
        return 0;
    }
    fclose(f);
    *manifest_len += (size_t)snprintf(line, sizeof(line), "%s.f32.raw\t%s\t%u\t%llu\t%llu\t%llu\n",
                                      safe, e->gguf_name, e->ggml_type,
                                      (unsigned long long)e->rows,
                                      (unsigned long long)e->cols,
                                      (unsigned long long)elements);
    *manifest = realloc(*manifest, *manifest_len + 1u);
    memcpy(*manifest + *manifest_len - strlen(line), line, strlen(line) + 1u);
    return 1;
}

int main(int argc, char **argv) {
    char error[512];
    const char *gguf_path, *mode;
    h3_dit_gguf *g;
    size_t n, i, k;
    char *manifest = NULL;
    size_t manifest_len = 0;

    if (argc < 3) {
        fprintf(stderr, "usage: %s <model.gguf> --list | --dump <outdir> [substr ...]\n", argv[0]);
        return 2;
    }
    gguf_path = argv[1];
    mode = argv[2];

    g = h3_dit_gguf_scan(gguf_path, error, sizeof(error));
    if (!g) {
        fprintf(stderr, "scan failed: %s\n", error);
        return 1;
    }
    n = h3_dit_gguf_entry_count(g);

    if (strcmp(mode, "--list") == 0) {
        for (i = 0; i < n; i++) {
            const h3_dit_gguf_entry *e = h3_dit_gguf_entry_at(g, i);
            printf("%-64s\t%s\t%-8s\t%llu\t%llu\tdisp=%d\n",
                   e->engine_name, e->gguf_name, e->type_name,
                   (unsigned long long)e->rows, (unsigned long long)e->cols, (int)e->disp);
        }
        h3_dit_gguf_free(g);
        return 0;
    }

    if (strcmp(mode, "--dump") != 0) {
        fprintf(stderr, "unknown mode '%s'\n", mode);
        h3_dit_gguf_free(g);
        return 2;
    }
    if (argc < 4) {
        fprintf(stderr, "--dump needs <outdir>\n");
        h3_dit_gguf_free(g);
        return 2;
    }

    for (i = 0; i < n; i++) {
        const h3_dit_gguf_entry *e = h3_dit_gguf_entry_at(g, i);
        int wanted = (argc <= 4);
        size_t elements = (size_t)e->rows * (size_t)e->cols;
        float *buf;

        for (k = 4; k < (size_t)argc; k++) {
            if (strstr(e->engine_name, argv[k])) {
                wanted = 1;
                break;
            }
        }
        if (!wanted) {
            continue;
        }
        if (e->disp == H3_GGUF_DISP_ADALN_TABLE || e->disp == H3_GGUF_DISP_META_TTABLE ||
            e->disp == H3_GGUF_DISP_META_ROPE) {
            /* metadata stays out of the emulation payload */
        }
        buf = malloc(elements * sizeof(float));
        if (!buf) {
            fprintf(stderr, "oom for %s (%zu floats)\n", e->engine_name, elements);
            h3_dit_gguf_free(g);
            return 1;
        }
        if (!h3_dit_gguf_expand_f32(g, e->engine_name, buf, elements, error, sizeof(error))) {
            fprintf(stderr, "expand %s: %s\n", e->engine_name, error);
            free(buf);
            h3_dit_gguf_free(g);
            return 1;
        }
        if (!write_raw(argv[3], e->engine_name, buf, elements, &manifest, &manifest_len, e)) {
            free(buf);
            h3_dit_gguf_free(g);
            return 1;
        }
        printf("dumped %-58s %llu x %llu %s\n", e->engine_name,
               (unsigned long long)e->rows, (unsigned long long)e->cols, e->type_name);
        free(buf);
    }

    if (manifest) {
        char path[1024];
        FILE *f;
        snprintf(path, sizeof(path), "%s/manifest.tsv", argv[3]);
        f = fopen(path, "wb");
        if (f) {
            fwrite(manifest, 1, manifest_len, f);
            fclose(f);
        }
        free(manifest);
    }
    h3_dit_gguf_free(g);
    return 0;
}
