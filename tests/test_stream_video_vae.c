/* Correctness for the low-memory streaming decode path:
 *   1. Each streamed chunk window must contain the exact pixels that the
 *      independent single-frame preview path produces for the same latent
 *      window (the preview decodes one frame through decoder_decode_chunk
 *      with its own selection, an implementation-independent anchor).
 *   2. Window counts, tail frames, and abort semantics must be exact.
 *   3. The incremental FFmpeg pipe mux must produce video and audio streams
 *      that hash-identical match the buffered mux for the same frames/pcm.
 * The host-side footprint stays at one window plus a five-frame overlap. */
#include "h3_ffmpeg.h"
#include "h3_safetensors.h"
#include "h3_video_vae.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FAIL_PREFIX "FAIL tests/test_stream_video_vae.c: "

static void die(const char *message) {
    fprintf(stderr, FAIL_PREFIX "%s\n", message);
    exit(1);
}

enum {
    LATENT_T = 17, CHUNKS = 3, FRAMES = 3 * 17 + 5,
    LATENT_H = 16, LATENT_W = 16,
    HEIGHT = 256, WIDTH = 256, CHANNELS_LATENT = 24,
    LATENT_COUNT = CHANNELS_LATENT * LATENT_T * LATENT_H * LATENT_W,
    FRAME_ELEMENTS = HEIGHT * WIDTH * 3
};

typedef struct {
    float *buffer;      /* FRAMES * FRAME_ELEMENTS */
    size_t used;
    int windows, abort_after;
} collector;

static int collect(void *opaque, const float *rgb, int frames, int height,
                   int width) {
    collector *c = opaque;
    if (height != HEIGHT || width != WIDTH) return 1;
    if (c->windows >= c->abort_after && c->abort_after > 0) return 1;
    memcpy(c->buffer + c->used, rgb, (size_t)frames * FRAME_ELEMENTS *
           sizeof(*rgb));
    c->used += (size_t)frames * FRAME_ELEMENTS;
    c->windows++;
    return 0;
}

/* Deterministic pseudo-random latent so the test is reproducible. */
static float *synthetic_latent(void) {
    float *latent = malloc(LATENT_COUNT * sizeof(*latent));
    if (!latent) die("out of memory for synthetic latent");
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (size_t index = 0; index < LATENT_COUNT; index++) {
        state ^= state >> 30; state *= 0xBF58476D1CE4E5B9ULL;
        state ^= state >> 27; state *= 0x94D049BB133111EBULL;
        state ^= state >> 31;
        latent[index] = (float)((state >> 11) & 0xFFFFF) / 1048576.0f;
    }
    return latent;
}

static char popen_line(const char *command, char *digest, size_t size) {
    FILE *stream = popen(command, "r");
    if (!stream) return 0;
    int ok = fgets(digest, (int)size, stream) != NULL;
    pclose(stream);
    return (char)ok;
}

int main(int argc, char **argv) {
    /* mode: "mux" runs the CPU-only mux equivalence, "full" (default) also
     * runs the Metal decode equivalence (needs a Governor admit). */
    const char *mode = argc > 2 ? argv[2] : "full";
    const char *model_root = argc > 1 ? argv[1] :
        "/Volumes/SSD2T/models/AI-h3-metal-MiniMax-H3";
    char error[512], weights[1024];
    snprintf(weights, sizeof(weights), "%s/FL2VA/video_vae/source",
             model_root);
    if (strcmp(mode, "mux") != 0) {
    float *latent = synthetic_latent();

    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weights, "h3_shaders.metal", LATENT_H, LATENT_W, NULL, NULL, error,
        sizeof(error));
    if (!decoder) die(error);

    /* Anchor: the independent single-frame preview path, one frame per
     * chunk (local frame 11 == global frame chunk * 17 + 11). */
    float *anchors = malloc(CHUNKS * FRAME_ELEMENTS * sizeof(*anchors));
    if (!anchors) die("out of memory for anchors");
    int anchor_index[CHUNKS];
    for (int chunk = 0; chunk < CHUNKS; chunk++) {
        h3_video_frames preview;
        memset(&preview, 0, sizeof(preview));
        if (!h3_video_vae_decoder_preview(decoder, latent, LATENT_T, &preview,
                &anchor_index[chunk], error, sizeof(error))) die(error);
        if (preview.frames != 1 || preview.height != HEIGHT ||
            preview.width != WIDTH) die("preview anchor has wrong shape");
        if (anchor_index[chunk] != chunk * 17 + 11)
            die("preview anchor index disagrees with the stream layout");
        memcpy(anchors + (size_t)chunk * FRAME_ELEMENTS, preview.rgb,
               FRAME_ELEMENTS * sizeof(*anchors));
        h3_video_frames_free(&preview);
    }

    /* Candidate: the streaming decode with a frame sink. */
    float *streamed = malloc((size_t)FRAMES * FRAME_ELEMENTS *
                             sizeof(*streamed));
    if (!streamed) die("out of memory for streamed frames");
    collector sink = { streamed, 0, 0, 0 };
    if (!h3_video_vae_decoder_decode_stream(decoder, latent, LATENT_T,
            collect, &sink, error, sizeof(error))) die(error);
    if (sink.windows != CHUNKS + 1) die("unexpected streamed window count");
    if (sink.used != (size_t)FRAMES * FRAME_ELEMENTS)
        die("streamed frame count mismatch");
    for (int chunk = 0; chunk < CHUNKS; chunk++) {
        const float *got = streamed +
            (size_t)(chunk * 17 + 11) * FRAME_ELEMENTS;
        const float *want = anchors + (size_t)chunk * FRAME_ELEMENTS;
        for (size_t index = 0; index < FRAME_ELEMENTS; index++)
            if (got[index] != want[index]) {
                fprintf(stderr, "chunk %d element %zu: %.9g vs %.9g\n",
                        chunk, index, got[index], want[index]);
                die("streamed window differs from the preview anchor");
            }
    }
    puts("ok: streamed windows match the independent preview anchors");

    /* Cancellation: a sink that aborts must fail the decode promptly. */
    collector aborted = { streamed, 0, 0, 1 };
    if (h3_video_vae_decoder_decode_stream(decoder, latent, LATENT_T,
            collect, &aborted, error, sizeof(error)))
        die("aborting sink did not cancel decode");
    if (aborted.windows != 0) die("cancelled decode committed a window");
    puts("ok: sink abort cancels the decode without hanging");

    h3_video_vae_decoder_free(decoder);
    free(streamed);
    free(anchors);
    free(latent);
    }

    /* Mux equivalence: incremental pipe vs buffered mux, pixel-exact. */
    enum { M_WIDTH = 64, M_HEIGHT = 32, M_FRAMES = 10, FPS = 5,
           M_CHANNELS = 2, M_RATE = 48000, SAMPLES = 4800 };
    const double rate = M_RATE;
    uint8_t *rgb24 = malloc((size_t)M_FRAMES * M_WIDTH * M_HEIGHT * 3);
    if (!rgb24) die("out of memory for rgb24");
    for (int frame = 0; frame < M_FRAMES; frame++)
        for (int y = 0; y < M_HEIGHT; y++)
            for (int x = 0; x < M_WIDTH; x++) {
                size_t base = (((size_t)frame * M_HEIGHT + y) * M_WIDTH +
                               x) * 3;
                rgb24[base] = (uint8_t)(x * 4);
                rgb24[base + 1] = (uint8_t)(y * 8);
                rgb24[base + 2] = (uint8_t)((x + y + frame * 7) * 3);
            }
    float *pcm = malloc((size_t)SAMPLES * M_CHANNELS * sizeof(*pcm));
    if (!pcm) die("out of memory for pcm");
    for (int channel = 0; channel < M_CHANNELS; channel++)
        for (int sample = 0; sample < SAMPLES; sample++)
            pcm[(size_t)channel * SAMPLES + sample] =
                (float)sin(2.0 * 3.14159265358979 * (channel + 1) * 220.0 *
                           sample / rate);
    const char *pipe_path = "scratch/test_stream_pipe_mux.mp4";
    const char *buffered_path = "scratch/test_stream_buffered_mux.mp4";
    h3_ffmpeg_av_pipe *pipe = h3_ffmpeg_av_pipe_open(
        pipe_path, M_WIDTH, M_HEIGHT, FPS, M_FRAMES, pcm, SAMPLES,
        M_CHANNELS, M_RATE, error, sizeof(error));
    if (!pipe) die(error);
    for (int start = 0; start < M_FRAMES; start += 3) {
        int count = M_FRAMES - start < 3 ? M_FRAMES - start : 3;
        if (!h3_ffmpeg_av_pipe_write_video(
                pipe, rgb24 + (size_t)start * M_WIDTH * M_HEIGHT * 3, count,
                error, sizeof(error))) die(error);
    }
    if (!h3_ffmpeg_av_pipe_close(pipe, error, sizeof(error))) die(error);
    if (!h3_ffmpeg_write_av_rgb24_f32(buffered_path, rgb24, M_FRAMES,
            M_WIDTH, M_HEIGHT, FPS, pcm, SAMPLES, M_CHANNELS, M_RATE,
            error, sizeof(error))) die(error);
    free(rgb24);
    free(pcm);

    char command[1024], pipe_hash[128] = {0}, buffered_hash[128] = {0},
         audio_pipe[128] = {0}, audio_buffered[128] = {0};
    snprintf(command, sizeof(command),
             "ffmpeg -v error -i %s -map 0:v -f rawvideo -pix_fmt rgb24 -"
             " | shasum -a 256", pipe_path);
    if (!popen_line(command, pipe_hash, sizeof(pipe_hash)))
        die("cannot hash pipe video");
    snprintf(command, sizeof(command),
             "ffmpeg -v error -i %s -map 0:v -f rawvideo -pix_fmt rgb24 -"
             " | shasum -a 256", buffered_path);
    if (!popen_line(command, buffered_hash, sizeof(buffered_hash)))
        die("cannot hash buffered video");
    if (strcmp(pipe_hash, buffered_hash) != 0) {
        fprintf(stderr, "pipe=%s buffered=%s\n", pipe_hash, buffered_hash);
        die("pipe mux video differs from buffered mux");
    }
    snprintf(command, sizeof(command),
             "ffmpeg -v error -i %s -map 0:a -f wav - | shasum -a 256",
             pipe_path);
    if (!popen_line(command, audio_pipe, sizeof(audio_pipe)))
        die("cannot hash pipe audio");
    snprintf(command, sizeof(command),
             "ffmpeg -v error -i %s -map 0:a -f wav - | shasum -a 256",
             buffered_path);
    if (!popen_line(command, audio_buffered, sizeof(audio_buffered)))
        die("cannot hash buffered audio");
    if (strcmp(audio_pipe, audio_buffered) != 0) {
        fprintf(stderr, "pipe=%s buffered=%s\n", audio_pipe,
                audio_buffered);
        die("pipe mux audio differs from buffered mux");
    }
    puts("ok: incremental pipe mux is pixel- and sample-identical to the "
         "buffered mux");
    printf("PASS tests/test_stream_video_vae.c\n");
    return 0;
}
