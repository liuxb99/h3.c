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

/* ---- R23 sol_vae low-memory band-streaming tile tests (CPU only, public
 * engine API; run via mode "tiles", no weights needed). Equivalence is
 * bitwise against the retained h3_vae_stitch_tiles reference. */
static h3_vae_tile_axis *tiles_axis_build(int extent, int tile_pixels) {
    h3_vae_tile_axis *axis = calloc(1, sizeof(*axis));
    char error[256];
    if (!h3_vae_tile_axis_build(extent, tile_pixels, axis, error,
                                sizeof(error))) abort();
    for (int index = 1; index < axis->count; index++) {
        int gap = axis->starts[index] - axis->starts[index - 1];
        if (gap <= 0 || gap > axis->length) abort();
        if (axis->overlaps[index - 1] != axis->length - gap) abort();
    }
    if (axis->starts[axis->count - 1] + axis->length != extent) abort();
    return axis;
}

static float *tiles_synth(const h3_vae_tile_axis *y, const h3_vae_tile_axis *x,
                          int tile_y, int tile_x, int frames) {
    float *tile = malloc((size_t)frames * (size_t)y->length *
                         (size_t)x->length * 3 * sizeof(*tile));
    if (!tile) abort();
    for (int frame = 0; frame < frames; frame++)
        for (int row = 0; row < y->length; row++)
            for (int col = 0; col < x->length; col++)
                for (int channel = 0; channel < 3; channel++) {
                    size_t index = (((size_t)frame * (size_t)y->length +
                                     (size_t)row) * (size_t)x->length +
                                    (size_t)col) * 3 + (size_t)channel;
                    tile[index] = (float)(((int)((unsigned)(col * 2971215073u) ^
                        (unsigned)(tile_y * 73856093) ^
                        (unsigned)(tile_x * 19349663) ^ (row * 83492791) ^
                        (unsigned)(frame * 111111111u) ^
                        (channel * 7))) % 977u) - 488.0f;
                }
    return tile;
}

typedef struct {
    h3_vae_tile_axis *y, *x;
    int frames, next;
    float **all; /* retain-all provider storage */
    float *held[2]; /* streamed provider live tiles */
    size_t max_held_bytes;
} tiles_provider;

static int tiles_provide_streamed(void *opaque, int tile_y, int tile_x,
                                  const float **tile_out) {
    tiles_provider *state = opaque;
    free(state->held[0]);
    state->held[0] = state->held[1];
    if (tile_y < 0) { /* sentinel: release the last held tile */
        state->held[1] = NULL;
        return 0;
    }
    (void)tile_y; (void)tile_x;
    state->held[1] = tiles_synth(state->y, state->x, tile_y, tile_x,
                                 state->frames);
    size_t tile_bytes = (size_t)state->frames * (size_t)state->y->length *
        (size_t)state->x->length * 3 * sizeof(float);
    size_t held = (state->held[0] ? tile_bytes : 0) + tile_bytes;
    if (held > state->max_held_bytes) state->max_held_bytes = held;
    if (tile_out) *tile_out = state->held[1];
    return 0;
}

static void h3_vae_test_tile(int extent_h, int extent_w, int tile_pixels,
                             int frames, const char *label) {
    h3_vae_tile_axis *y = tiles_axis_build(extent_h, tile_pixels);
    h3_vae_tile_axis *x = tiles_axis_build(extent_w, tile_pixels);
    int tiles = y->count * x->count;
    tiles_provider state;
    memset(&state, 0, sizeof(state));
    state.y = y; state.x = x; state.frames = frames;
    state.all = malloc((size_t)tiles * sizeof(*state.all));
    if (!state.all) abort();
    for (int tile_y = 0; tile_y < y->count; tile_y++)
        for (int tile_x = 0; tile_x < x->count; tile_x++)
            state.all[tile_y * x->count + tile_x] =
                tiles_synth(y, x, tile_y, tile_x, frames);
    h3_video_frames retained, streamed;
    memset(&retained, 0, sizeof(retained));
    memset(&streamed, 0, sizeof(streamed));
    char error[256];
    state.next = 0;
    if (!h3_vae_stitch_tiles(state.all, y, x, frames, &retained, error,
                             sizeof(error))) abort();
    if (!h3_vae_stitch_tiles_streamed(y, x, frames, tiles_provide_streamed,
                                      &state, &streamed, error,
                                      sizeof(error))) {
        fprintf(stderr, "streamed stitch failed: %s\n", error);
        abort();
    }
    if (retained.frames != frames || streamed.frames != frames ||
        retained.height != streamed.height ||
        retained.width != streamed.width) abort();
    size_t elements = (size_t)frames * (size_t)retained.height *
                      (size_t)retained.width * 3;
    if (memcmp(retained.rgb, streamed.rgb, elements * sizeof(float)) != 0) {
        fprintf(stderr, "%s: streamed stitch differs at %dx%d tiles %dpx\n",
                label, extent_h, extent_w, tile_pixels);
        exit(1);
    }
    size_t tile_bytes = (size_t)frames * (size_t)y->length *
        (size_t)x->length * 3 * sizeof(float);
    printf("tiles %dx%d extent %dx%d frames %d: %dx%d tiles, "
           "retained %zu B live tiles, streamed peak %zu B live tiles\n",
           extent_h, extent_w, extent_h, extent_w, frames, y->count,
           x->count, (size_t)tiles * tile_bytes, state.max_held_bytes);
    for (int index = 0; index < tiles; index++) free(state.all[index]);
    free(state.all);
    free(state.held[0]);
    free(state.held[1]);
    free(retained.rgb);
    free(streamed.rgb);
    h3_vae_tile_axis_free(y);
    h3_vae_tile_axis_free(x);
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
    if (strcmp(mode, "tiles") == 0) { /* R23 CPU band-stream equivalence */
        h3_vae_test_tile(128, 192, 128, 3, "tiles A");  /* 2x2 uniform */
        h3_vae_test_tile(96, 96, 128, 2, "tiles B");    /* 1x1 whole frame */
        h3_vae_test_tile(48, 176, 128, 1, "tiles C");   /* 1x2 uneven overlap */
        h3_vae_test_tile(768, 1344, 256, 1, "tiles D"); /* production grid, 1f */
        h3_vae_lowmem_peak_info peak;
        if (!h3_vae_lowmem_peak(48, 84, 36, &peak)) die("peak formula failed");
        printf("peak 1344x768x124: tiles %dx%d @%dpx, resident %zu B, "
               "gpu act %zu B, window %zu B, temporal %zu B, strips %zu B, "
               "live tiles %zu B, latent %zu B, total %zu B (%.2f GiB)\n",
               peak.tile_count_y, peak.tile_count_x, peak.tile_pixels,
               peak.resident_weights_bytes, peak.gpu_activations_bytes,
               peak.host_window_bytes, peak.host_temporal_bytes,
               peak.host_strips_bytes, peak.host_live_tiles_bytes,
               peak.host_latent_bytes, peak.total_bytes,
               (double)peak.total_bytes / 1073741824.0);
        /* resident float32 weight set, engine-computed (pins the model) */
        if (peak.resident_weights_bytes != 3027805208ull) die("peak weights");
        if (peak.window_frames != 22) die("peak window");
        if (peak.total_bytes > peak.resident_weights_bytes +
                peak.gpu_activations_bytes + peak.host_window_bytes +
                peak.host_temporal_bytes + peak.host_strips_bytes +
                peak.host_live_tiles_bytes +            peak.host_latent_bytes) die("peak sum");
        /* geometry invariant: rebuilt public axes must agree with the model */
        h3_vae_tile_axis *gy = tiles_axis_build(768, peak.tile_pixels);
        h3_vae_tile_axis *gx = tiles_axis_build(1344, peak.tile_pixels);
        if (gy->count != peak.tile_count_y ||
            gx->count != peak.tile_count_x) die("peak tiling geometry");
        h3_vae_tile_axis_free(gy);
        h3_vae_tile_axis_free(gx);
        if (peak.total_bytes > 25ull * 1024ull * 1024ull * 1024ull)
            die("peak exceeds 25 GiB tier");
        if (peak.window_frames != 22) die("peak window");
        printf("h3_vae_test_tile: PASS (bitwise equal stitch; 25 GiB tier "
               "satisfied)\n");
        return 0;
    }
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
