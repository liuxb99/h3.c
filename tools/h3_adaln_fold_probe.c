/* Actual engine fold probe on a bounded deterministic AdaLN row sample. */
#include "h3_dit_gguf.h"
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { HIDDEN = 5376, ROWS = 18 * HIDDEN, CHANNELS = 16 };
int main(int argc, char **argv) {
    if (argc < 3 || argc > 34) {
        fprintf(stderr, "usage: %s DiT.gguf t [t ...]\n", argv[0]);
        return 2;
    }
    float t[32];
    for (int i = 2; i < argc; ++i) {
        char *end = NULL;
        errno = 0;
        t[i - 2] = strtof(argv[i], &end);
        if (errno || end == argv[i] || *end || !isfinite(t[i-2]) ||
            t[i-2] < 0 || t[i-2] > 1) return 2;
    }
    char error[512];
    h3_dit_gguf *g = h3_dit_gguf_scan(argv[1], error, sizeof(error));
    if (!g) { fprintf(stderr, "%s\n", error); return 1; }
    uint16_t *out = malloc(ROWS * sizeof(*out));
    if (!out) { h3_dit_gguf_free(g); return 1; }
    int rc = 0;
    const uint32_t blocks[] = {0, 25, 49};
    puts("block,time_index,row,bf16_u16");
    for (size_t b=0;b<sizeof(blocks)/sizeof(*blocks);++b) {
        for(int i=0;i<argc-2;++i) {
            if (!h3_dit_gguf_adaln_fold_row(g, blocks[b], t[i], out, ROWS, error, sizeof(error))) {
                fprintf(stderr, "%s\n", error); rc=1; goto done;
            }
            for(unsigned gidx=0;gidx<18;++gidx)
                for(unsigned j=0;j<CHANNELS;++j) {
                    unsigned row=gidx*HIDDEN+j*(HIDDEN-1)/(CHANNELS-1);
                    printf("%u,%d,%u,%u\n", blocks[b],i,row,(unsigned)out[row]);
                }
        }
    }
done:
    free(out); h3_dit_gguf_free(g); return rc;
}
