/* Video VAE decode API (MiniMax H3 first chunk). */
#ifndef H3_VIDEO_VAE_H
#define H3_VIDEO_VAE_H
#include <stddef.h>
#include <stdint.h>
#include "h3_gpu.h"
typedef struct {
  int frames; int height; int width;
  float *rgb; /* frames * height * width * 3 */
  h3_gpu_stats gpu_stats;
} h3_video_frames;
typedef int (*h3_video_frame_sink)(void *opaque, const float *rgb, int frames,
                                   int height, int width);
typedef void (*h3_video_vae_progress)(int completed_blocks, int total_blocks,
                                      void *opaque);
void h3_video_frames_free(h3_video_frames *frames);
int h3_video_vae_decode(const char *weight_directory,
                        const char *shader_source_path,
                        const float *normalized_latent, int latent_time,
                        int latent_height, int latent_width,
                        h3_video_vae_progress progress, void *progress_opaque,
                        h3_video_frames *output, char *error,
                        size_t error_size);
/* Opaque video VAE decoder with all weights resident, so latent windows can
 * be decoded without reloading the ~9 GiB weight set per call. The decode
 * path uses 256-pixel overlapping tiles in space. */
typedef struct h3_video_vae_decoder h3_video_vae_decoder;
h3_video_vae_decoder *h3_video_vae_decoder_load(
    const char *weight_directory, const char *shader_source_path,
    int latent_height, int latent_width, h3_video_vae_progress progress,
    void *progress_opaque, char *error, size_t error_size);
int h3_video_vae_decoder_preview(h3_video_vae_decoder *decoder,
    const float *normalized_latent, int latent_time,
    h3_video_frames *output, int *output_frame_index,
    char *error, size_t error_size);
int h3_video_vae_decoder_decode(h3_video_vae_decoder *decoder,
    const float *normalized_latent, int latent_time,
    h3_video_frames *output, char *error, size_t error_size);
/* Streams one temporal window per callback: the consumer may release the
 * window before the next call, so host-side video RAM stays at one window
 * plus a five-frame overlap instead of the full clip. latent_time must
 * satisfy (latent_time - 2) % 5 == 0. Returns non-zero on success. */
int h3_video_vae_decoder_decode_stream(h3_video_vae_decoder *decoder,
    const float *normalized_latent, int latent_time,
    h3_video_frame_sink sink, void *sink_opaque, char *error,
    size_t error_size);
void h3_video_vae_decoder_free(h3_video_vae_decoder *decoder);

/* R23 sol_vae low-memory decode (docs/research/h3_r23_solvae_lowmem_20261205.md).
 * With H3_VAE_LOW_MEM=1, h3_video_vae_decoder_decode_stream composes each
 * window band by band: tiles decode left-to-right, and only the previous
 * tile plus the previous band's overlap rows stay alive, so the host cache
 * for a window is one composed window plus strips instead of one composed
 * window plus the full per-tile buffer array. Output is bit-identical to
 * the retained-tile path. The tile-axis and stitch primitives are exposed
 * so pure-CPU unit tests can prove the cache arithmetic bit-exactly. */
typedef struct {
    int count;
    int length;
    int *starts;    /* count entries: top-left pixel of each tile */
    int *overlaps;  /* count-1 entries: overlap with the following tile */
} h3_vae_tile_axis;

int h3_vae_lowmem_enabled(void);
int h3_vae_tile_axis_build(int extent, int tile_pixels,
                           h3_vae_tile_axis *axis, char *error,
                           size_t error_size);
void h3_vae_tile_axis_free(h3_vae_tile_axis *axis);
/* Retained-tile full stitch (reference for the streamed variant). */
int h3_vae_stitch_tiles(float **tiles, const h3_vae_tile_axis *y_axis,
                        const h3_vae_tile_axis *x_axis, int frame_count,
                        h3_video_frames *output, char *error,
                        size_t error_size);
/* Band-streaming stitch. provide() must deliver tiles in band order
 * (tile-major top-to-bottom, left-to-right); the tile handed out by the
 * previous call must stay alive until the next call (left operand), every
 * earlier tile may already be freed; the final provide(opaque, -1, -1,
 * NULL) releases any remaining tile. Bit-identical to h3_vae_stitch_tiles
 * for the same tile stream. */
typedef int (*h3_vae_tile_provider)(void *opaque, int tile_y, int tile_x,
                                    const float **tile_out);
int h3_vae_stitch_tiles_streamed(const h3_vae_tile_axis *y_axis,
                                 const h3_vae_tile_axis *x_axis,
                                 int frame_count, h3_vae_tile_provider provide,
                                 void *opaque, h3_video_frames *output,
                                 char *error, size_t error_size);
/* Peak-memory arithmetic for the low-memory tier at a latent shape. */
typedef struct {
    int tile_count_x;
    int tile_count_y;
    int tile_pixels;
    int window_frames;
    size_t resident_weights_bytes;
    size_t gpu_activations_bytes;
    size_t host_window_bytes;     /* decoded 22-frame window (streamed out) */
    size_t host_temporal_bytes;   /* five-frame temporal overlap cache */
    size_t host_strips_bytes;     /* previous-band overlap-row cache */
    size_t host_live_tiles_bytes; /* at most two tiles alive at once */
    size_t host_latent_bytes;     /* full normalized latent clip (host) */
    size_t total_bytes;
} h3_vae_lowmem_peak_info;
int h3_vae_lowmem_peak(int latent_height, int latent_width, int latent_time,
                       h3_vae_lowmem_peak_info *peak);
#endif
