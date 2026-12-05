/* R10-iter: synthesize an H3C1 conditioning file without the text encoder.
 *
 * The mainline ladder runs the DiT/VAE side of the engine with --cond-file;
 * the 62 GB Qwen TE cannot be admitted on a shared box, and no TE dump
 * exists yet.  This tool produces a deterministic stand-in conditioning:
 * same width (TEXT_HIDDEN 5120), same tensor set a text-only dump writes
 * (cond_text_values / cond_text_tags / cond_token_ids audit copy), values
 * from a seeded splitmix64 stream so every round replays byte-identical
 * conditioning, and the real TE-directory + tokenizer identity manifest so
 * the engine's fail-closed reader accepts it exactly like a TE dump.
 *
 * It is plumbing, not a model result: DiT numerics validated against it
 * (Metal vs CPU reference, same weights) are legitimate; generated image
 * semantics are not claimed until a real TE dump replaces it.
 *
 *   cond_synth --model-dir DIR --out FILE --prompt TEXT
 *              [--tokens N (1..256, default 24)] [--seed S] [--amp F]
 *
 * Manifest note: hashing the TE directory reads ~62 GB (minutes on SSD). */
#include "h3_cond_io.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SYNTH_WIDTH 5120u   /* engine TEXT_HIDDEN, h3_text_encoder.c:15 */
#define SYNTH_ID_BASE 1000u /* audit ids; < TEXT_VOCAB for any tokens <= 256 */

static uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static uint16_t f32_to_bf16_rne(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof bits);
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return (uint16_t)(bits >> 16);
}

int main(int argc, char **argv) {
    const char *model_dir = NULL, *out = NULL, *prompt = NULL;
    size_t tokens = 24;
    uint64_t seed = 42;
    double amplitude = 0.02;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (i + 1 >= argc) {
            fprintf(stderr, "cond_synth: %s needs a value\n", arg);
            return 2;
        }
        if (!strcmp(arg, "--model-dir")) model_dir = argv[++i];
        else if (!strcmp(arg, "--out")) out = argv[++i];
        else if (!strcmp(arg, "--prompt")) prompt = argv[++i];
        else if (!strcmp(arg, "--tokens")) {
            tokens = strtoul(argv[++i], NULL, 10);
        } else if (!strcmp(arg, "--seed")) {
            seed = strtoull(argv[++i], NULL, 10);
        } else if (!strcmp(arg, "--amp")) {
            amplitude = strtod(argv[++i], NULL);
        } else {
            fprintf(stderr, "cond_synth: unknown argument %s\n", arg);
            return 2;
        }
    }
    if (!model_dir || !out || !prompt || !*model_dir || !*out || !*prompt ||
        tokens < 1 || tokens > 256 || amplitude <= 0.0 || amplitude > 1.0) {
        fprintf(stderr, "usage: cond_synth --model-dir DIR --out FILE "
                        "--prompt TEXT [--tokens 1..256] [--seed S] "
                        "[--amp F]\n");
        return 2;
    }

    char te_dir[1024], tokenizer[1024];
    if (snprintf(te_dir, sizeof(te_dir), "%s/FL2VA/text_encoder", model_dir) >=
            (int)sizeof(te_dir) ||
        snprintf(tokenizer, sizeof(tokenizer),
                 "%s/FL2VA/tokenizer/tokenizer.json", model_dir) >=
            (int)sizeof(tokenizer)) {
        fprintf(stderr, "cond_synth: path too long\n");
        return 2;
    }

    size_t elements = tokens * SYNTH_WIDTH;
    uint16_t *values = malloc(elements * sizeof(*values));
    uint8_t *tags = malloc(tokens);
    uint32_t *ids = malloc(tokens * sizeof(*ids));
    if (!values || !tags || !ids) {
        fprintf(stderr, "cond_synth: out of memory\n");
        return 1;
    }
    /* Deterministic per (seed, position): independent of host RNG. */
    uint64_t state = seed ^ 0x1234567890ABCDEFull;
    for (size_t i = 0; i < elements; i++) {
        double unit = (double)(splitmix64(&state) >> 11) / 9007199254740992.0;
        values[i] = f32_to_bf16_rne((float)((unit - 0.5) * 2.0 * amplitude));
    }
    memset(tags, 1, tokens); /* 1 = language row, no vision spans */
    for (size_t i = 0; i < tokens; i++) ids[i] = SYNTH_ID_BASE + (uint32_t)i;

    h3_text_embedding text = {0};
    text.tokens = tokens;
    text.width = SYNTH_WIDTH;
    text.values = values;
    text.tags = tags;

    fprintf(stderr, "cond_synth: hashing TE manifest in %s "
                    "(reads the whole directory, may take minutes)...\n",
            te_dir);
    fflush(stderr);

    char sha[65], error[1024];
    size_t bytes = 0, tensor_count = 0;
    if (!h3_cond_io_dump(out, te_dir, tokenizer, prompt, NULL, ids, tokens,
                         &text, NULL, 0, NULL, 0,
                         "valid_token_range[0,tokens)", sha, &bytes,
                         &tensor_count, error, sizeof(error))) {
        fprintf(stderr, "cond_synth: dump failed: %s\n", error);
        return 1;
    }
    printf("cond_synth: wrote %s (%zu bytes, %zu tensors, payload sha256 %s)\n",
           out, bytes, tensor_count, sha);
    printf("cond_synth: tokens %zu width %u values splitmix64-seed %llu "
           "amp %.4f (synthetic conditioning, not a TE result)\n",
           tokens, SYNTH_WIDTH, (unsigned long long)seed, amplitude);
    free(values);
    free(tags);
    free(ids);
    return 0;
}
