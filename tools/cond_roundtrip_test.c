/* R17 unit test: H3C1 .cond round trip, tamper rejection, fail-closed
 * identity checks. CPU only; links h3_cond_io.o directly. */
#include "h3_cond_io.h"
#include "h3.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); \
    fails++; } else printf("ok: %s\n", msg); } while (0)

static h3_text_embedding make_text(void) {
    h3_text_embedding t = {0};
    t.tokens = 5;
    t.width = 8;
    t.values = calloc(t.tokens * t.width, 2);
    t.tags = calloc(t.tokens, 1);
    for (size_t i = 0; i < t.tokens * t.width; i++)
        ((uint16_t *)t.values)[i] = (uint16_t)(0x3f80u ^ (uint16_t)i);
    for (size_t i = 0; i < t.tokens; i++) t.tags[i] = (uint8_t)i;
    return t;
}

int main(void) {
    static char err[1024];
    char sha[65];
    size_t bytes = 0, n = 0;
    const char *te_dir = getenv("H3_TEST_TE_DIR"); /* optional real dir */
    const char *tok = getenv("H3_TEST_TOKENIZER");
    if (!te_dir || !tok) { printf("SKIP: set H3_TEST_TE_DIR + H3_TEST_TOKENIZER\n"); return 2; }
    const uint32_t ids[5] = {101, 202, 303, 404, 505};
    h3_text_embedding text = make_text();

    /* 1. dump */
    char path[] = "/tmp/h3_r17_ut.cond";
    CHECK(h3_cond_io_dump(path, te_dir, tok, "测试 a horse", "ugly", ids, 5,
                          &text, NULL, 0, NULL, 0, "valid_token_range[0,tokens)",
                          sha, &bytes, &n, err, sizeof(err)), "dump writes file");
    printf("   tensors=%zu payload=%zu sha=%s\n", n, bytes, sha);

    /* 2. clean load, trust mode */
    h3_cond_io_result r = {0};
    CHECK(h3_cond_io_load(path, NULL, NULL, "测试 a horse", &r, err, sizeof(err)),
          "load trusts file without local TE");
    printf("   err: [%s]\n", err);
    CHECK(r.text.tokens == 5 && r.text.width == 8, "dims replay");
    CHECK(r.text.values && memcmp(r.text.values, text.values, 5 * 8 * 2) == 0,
          "bf16 payload bit-exact");
    CHECK(r.text.tags && memcmp(r.text.tags, text.tags, 5) == 0, "tags exact");
    CHECK(r.token_id_count == 5, "token ids replay");
    free(r.text.values); free(r.text.tags);

    /* 3. verified load against same local TE */
    memset(&r, 0, sizeof(r));
    CHECK(h3_cond_io_load(path, te_dir, tok, "测试 a horse", &r, err, sizeof(err)),
          "load verifies against same TE identity");
    printf("   note: %s\n", r.identity_note);
    free(r.text.values); free(r.text.tags);

    /* 4. prompt mismatch refused */
    memset(&r, 0, sizeof(r));
    CHECK(!h3_cond_io_load(path, NULL, NULL, "different prompt", &r, err,
                           sizeof(err)), "wrong prompt refused");
    printf("   err: %s\n", err);

    /* 5. payload tamper refused (SHA trailer).  Locate a byte inside the
     * payload blob: table ends 33+payload_bytes before EOF. */
    {
        char bad[] = "/tmp/h3_r17_ut_bad.cond";
        FILE *f = fopen(path, "rb"); fseek(f, 0, SEEK_END);
        long sz = ftell(f); fclose(f);
        f = fopen(path, "rb"); unsigned char *b = malloc((size_t)sz);
        fread(b, 1, (size_t)sz, f); fclose(f);
        size_t payload_bytes = 5 * 8 * 2 + 5 + 5 * 4; /* values+tags+ids */
        size_t payload_start = (size_t)sz - 33 - payload_bytes;
        b[payload_start + 3] ^= 0x01; /* flip one bf16 byte */
        f = fopen(bad, "wb"); fwrite(b, 1, (size_t)sz, f); fclose(f);
        memset(&r, 0, sizeof(r));
        int ok = h3_cond_io_load(bad, NULL, NULL, "测试 a horse", &r, err,
                                 sizeof(err));
        CHECK(!ok && strstr(err, "SHA256 mismatch") != NULL,
              "payload tamper refused with SHA256 error");
        printf("   err: %s\n", err);
        free(r.text.values); free(r.text.tags);
        free(b);
    }

    /* 6. wrong local tokenizer refused (fail closed) */
    {
        FILE *f = fopen("/tmp/h3_r17_ut_tok.json", "wb");
        fputs("{\"vocab\":[\"x\"]}", f); fclose(f);
        memset(&r, 0, sizeof(r));
        CHECK(!h3_cond_io_load(path, te_dir, "/tmp/h3_r17_ut_tok.json",
                               "测试 a horse", &r, err, sizeof(err)),
               "tokenizer SHA mismatch refused");
        printf("   err: %s\n", err);
    }

    /* 7. version-1 file refused (old magic/version fail closed) */
    {
        FILE *f = fopen("/tmp/h3_r17_ut_v1.cond", "wb");
        unsigned char v1[16] = {'H','3','C','1',1,0,0,0,1,0,0,0,0,0,0,0};
        fwrite(v1, 1, 16, f); fclose(f);
        memset(&r, 0, sizeof(r));
        CHECK(!h3_cond_io_load("/tmp/h3_r17_ut_v1.cond", NULL, NULL, "p", &r,
                               err, sizeof(err)), "v1 container refused");
    }

    free(text.values); free(text.tags);
    printf(fails ? "\n%d FAILURES\n" : "\nALL PASS\n", fails);
    return fails ? 1 : 0;
}
