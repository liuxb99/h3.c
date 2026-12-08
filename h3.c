#include "h3_internal.h"
#include "h3_audio_vae.h"
#include "h3_host.h"
#include "h3_dit.h"
#include "h3_dit_gguf.h"
#include "h3_ffmpeg.h"
#include "h3_metal.h"
#include "h3_multimodal.h"
#include "h3_safetensors.h"
#include "h3_text_encoder.h"
#include "h3_tokenizer.h"
#include "h3_video_encoder.h"
#include "h3_cond_io.h"
#include "h3_te_gguf.h"
#include "h3_video_vae.h"
#include "h3_weights.h"
#include "h3_vision_encoder.h"

#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static char h3_global_error[512];

/* Diagnostic compatibility only: the H3C1 payload does not carry its
 * reference geometry. Permit one known source image canvas to be pinned
 * independently of the requested render size; proof of identity belongs
 * to the archived reference and prompt, not merely the row count. */
static int h3_ref_replay_canvas(const char *s, int *w, int *h) {
    char *x = NULL, *end = NULL;
    if (!s || *s < '0' || *s > '9') return 0;
    const long a = strtol(s, &x, 10);
    if (*x != 'x' || x[1] < '0' || x[1] > '9') return 0;
    const long b = strtol(x + 1, &end, 10);
    if (*end || a < 32 || a > 2048 || b < 32 || b > 2048 ||
        a % 32 || b % 32) return 0;
    *w = (int)a;
    *h = (int)b;
    return 1;
}

typedef struct {
    char *text;
    size_t length;
    size_t capacity;
} h3_key;

static void h3_conditioning_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    free(ctx->conditioning_key);
    free(ctx->conditioning_values);
    free(ctx->conditioning_tags);
    free(ctx->conditioning_video_rows);
    free(ctx->conditioning_audio_rows);
    free(ctx->conditioning_references);
    ctx->conditioning_key = NULL;
    ctx->conditioning_values = NULL;
    ctx->conditioning_tags = NULL;
    ctx->conditioning_video_rows = NULL;
    ctx->conditioning_audio_rows = NULL;
    ctx->conditioning_references = NULL;
    ctx->conditioning_tokens = 0;
    ctx->conditioning_width = 0;
    ctx->conditioning_video_elements = 0;
    ctx->conditioning_audio_elements = 0;
    ctx->conditioning_reference_count = 0;
    ctx->conditioning_present = 0;
}

void h3_cache_clear(h3_ctx *ctx) {
    if (!ctx) return;
    h3_conditioning_cache_clear(ctx);
    h3_dit_free(ctx->dit);
    ctx->dit = NULL;
    free(ctx->dit_key);
    ctx->dit_key = NULL;
    h3_video_vae_decoder_free(ctx->video_decoder);
    ctx->video_decoder = NULL;
    free(ctx->video_decoder_key);
    ctx->video_decoder_key = NULL;
}

void h3_cache_set_enabled(h3_ctx *ctx, int enabled) {
    if (!ctx) return;
    if (!enabled) h3_cache_clear(ctx);
    ctx->cache_enabled = enabled != 0;
}

void h3_cache_get_info(const h3_ctx *ctx, h3_cache_info *info) {
    if (!info) return;
    memset(info, 0, sizeof(*info));
    if (!ctx) return;
    if (ctx->conditioning_key) {
        info->embedding_entries = 1;
        info->embedding_bytes =
            ctx->conditioning_tokens * ctx->conditioning_width *
                sizeof(*ctx->conditioning_values) +
            ctx->conditioning_tokens * sizeof(*ctx->conditioning_tags) +
            ctx->conditioning_video_elements *
                sizeof(*ctx->conditioning_video_rows) +
            ctx->conditioning_audio_elements *
                sizeof(*ctx->conditioning_audio_rows);
    }
    info->prepared_dit = ctx->dit != NULL;
    info->video_decoder = ctx->video_decoder != NULL;
}

static int h3_key_append(h3_key *key, const char *format, ...) {
    va_list arguments;
    va_start(arguments, format);
    va_list copy;
    va_copy(copy, arguments);
    int needed = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (needed < 0) {
        va_end(arguments);
        return 0;
    }
    size_t wanted = key->length + (size_t)needed + 1;
    if (wanted > key->capacity) {
        size_t capacity = key->capacity ? key->capacity : 256;
        while (capacity < wanted) {
            if (capacity > SIZE_MAX / 2) {
                va_end(arguments);
                return 0;
            }
            capacity *= 2;
        }
        char *grown = realloc(key->text, capacity);
        if (!grown) {
            va_end(arguments);
            return 0;
        }
        key->text = grown;
        key->capacity = capacity;
    }
    vsnprintf(key->text + key->length, key->capacity - key->length,
              format, arguments);
    va_end(arguments);
    key->length += (size_t)needed;
    return 1;
}

static int h3_key_file(h3_key *key, const char *role, const char *path) {
    if (!path) return h3_key_append(key, "|%s=none", role);
    struct stat status;
    if (stat(path, &status) != 0)
        return h3_key_append(key, "|%s=%zu:%s:missing", role,
                             strlen(path), path);
    return h3_key_append(key, "|%s=%zu:%s:%lld:%lld:%ld", role, strlen(path),
                         path, (long long)status.st_size,
                         (long long)status.st_mtimespec.tv_sec,
                         status.st_mtimespec.tv_nsec);
}

static int h3_sample_keyframe_posterior(int ref2va) {
    const char *mode = getenv("H3_FL2VA_SAMPLE_KEYFRAME");
    return !ref2va && mode && strcmp(mode, "1") == 0;
}

static int h3_center_crop_keyframe(int ref2va) {
    const char *mode=getenv("H3_FL2VA_CENTER_CROP");
    return !ref2va && mode && !strcmp(mode,"1");
}

static int h3_neutral_vision_probe(int ref2va) {
    const char *env=getenv("H3_FL2VA_NEUTRAL_VISION_DIAG");
    return !ref2va && env && !strcmp(env, "1");
}

static char *h3_conditioning_key(const char *prompt, const h3_params *params,
                                 int render_width, int render_height,
                                 int ref2va) {
    h3_key key = {0};
    if (!h3_key_append(&key, "mode=%d|prompt=%zu:%s", ref2va,
                       strlen(prompt), prompt)) goto failed;
    if (!ref2va && !params->first_frame && !params->last_frame) return key.text;
    if (!h3_key_append(&key, "|render=%dx%d|frames=%d|image-size=%d",
                       render_width, render_height, params->frames,
                       params->reference_image_size) ||
        !h3_key_file(&key, "first", params->first_frame) ||
        !h3_key_file(&key, "last", params->last_frame)) goto failed;
    if (h3_sample_keyframe_posterior(ref2va) &&
        !h3_key_append(&key, "|native-keyframe-posterior-seed42-f16-v1")) goto failed;
    if (h3_center_crop_keyframe(ref2va) &&
        !h3_key_append(&key,"|fl2va-center-crop-source-first-v1")) goto failed;
    if (h3_neutral_vision_probe(ref2va) &&
        !h3_key_append(&key,"|fl2va-zero-tower-output-diagnostic-v1")) goto failed;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!h3_key_append(&key, "|ref=%d:%d", reference->kind,
                           reference->include_embedded_audio) ||
            !h3_key_file(&key, "media", reference->path) ||
            !h3_key_file(&key, "audio", reference->audio_path)) goto failed;
    }
    return key.text;
failed:
    free(key.text);
    return NULL;
}

static char *h3_prepared_key(const char *conditioning,
                             const h3_params *params,
                             int render_width, int render_height) {
    h3_key key = {0};
    if (!h3_key_append(
            &key,
            "%s|shape=%dx%dx%d|steps=%d|layers=%d|reuse-core=%d|reduce=%d"
            "|row-fc2=%d|reference-rope=%d|ssd-streaming=%d"
            "|slow=%d%d%d%d%d%d%d%d%d%d",
            conditioning, render_width, render_height, params->frames,
            params->steps, params->dit_layers, params->core_reuse,
            params->token_reduction, params->use_int8_row_fc2,
            params->use_reference_rope,
            params->ssd_streaming,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer)) {
        free(key.text);
        return NULL;
    }
    return key.text;
}

static int h3_text_embedding_copy(h3_text_embedding *destination,
                                  const h3_text_embedding *source) {
    memset(destination, 0, sizeof(*destination));
    if (!source || !source->tokens || !source->width || !source->values ||
        source->tokens > SIZE_MAX / source->width) return 0;
    size_t elements = source->tokens * source->width;
    if (elements > SIZE_MAX / sizeof(*destination->values)) return 0;
    destination->values = malloc(elements * sizeof(*destination->values));
    if (source->tags)
        destination->tags = malloc(source->tokens * sizeof(*destination->tags));
    if (!destination->values || (source->tags && !destination->tags)) {
        h3_text_embedding_free(destination);
        return 0;
    }
    memcpy(destination->values, source->values,
           elements * sizeof(*destination->values));
    if (source->tags)
        memcpy(destination->tags, source->tags,
               source->tokens * sizeof(*destination->tags));
    destination->tokens = source->tokens;
    destination->width = source->width;
    destination->gpu_stats = source->gpu_stats;
    return 1;
}

static int h3_conditioning_cache_store(
        h3_ctx *ctx, const char *key, const h3_text_embedding *text,
        const float *video, size_t video_elements,
        const float *audio, size_t audio_elements,
        const h3_layout_ref *references, size_t reference_count,
        int conditioned) {
    h3_text_embedding copy;
    if (!h3_text_embedding_copy(&copy, text)) return 0;
    float *video_copy = NULL;
    float *audio_copy = NULL;
    h3_layout_ref *reference_copy = NULL;
    char *key_copy = strdup(key);
    if (video_elements) {
        video_copy = malloc(video_elements * sizeof(*video_copy));
        if (video_copy) memcpy(video_copy, video,
                               video_elements * sizeof(*video_copy));
    }
    if (audio_elements) {
        audio_copy = malloc(audio_elements * sizeof(*audio_copy));
        if (audio_copy) memcpy(audio_copy, audio,
                               audio_elements * sizeof(*audio_copy));
    }
    if (reference_count) {
        reference_copy = malloc(reference_count * sizeof(*reference_copy));
        if (reference_copy) memcpy(reference_copy, references,
                                   reference_count * sizeof(*reference_copy));
    }
    if (!key_copy || (video_elements && !video_copy) ||
        (audio_elements && !audio_copy) ||
        (reference_count && !reference_copy)) {
        free(key_copy); free(video_copy); free(audio_copy); free(reference_copy);
        h3_text_embedding_free(&copy);
        return 0;
    }
    h3_conditioning_cache_clear(ctx);
    ctx->conditioning_key = key_copy;
    ctx->conditioning_tokens = copy.tokens;
    ctx->conditioning_width = copy.width;
    ctx->conditioning_values = copy.values;
    ctx->conditioning_tags = copy.tags;
    ctx->conditioning_video_rows = video_copy;
    ctx->conditioning_video_elements = video_elements;
    ctx->conditioning_audio_rows = audio_copy;
    ctx->conditioning_audio_elements = audio_elements;
    ctx->conditioning_references = reference_copy;
    ctx->conditioning_reference_count = reference_count;
    ctx->conditioning_present = conditioned;
    return 1;
}

static int h3_conditioning_cache_load(
        const h3_ctx *ctx, h3_text_embedding *text,
        float **video, size_t *video_elements,
        float **audio, size_t *audio_elements,
        h3_layout_ref **references, size_t *reference_count,
        int *conditioned) {
    h3_text_embedding source = {
        ctx->conditioning_tokens, ctx->conditioning_width,
        ctx->conditioning_values, {0}, ctx->conditioning_tags};
    if (!h3_text_embedding_copy(text, &source)) return 0;
    *video = NULL;
    *audio = NULL;
    *references = NULL;
    *video_elements = ctx->conditioning_video_elements;
    *audio_elements = ctx->conditioning_audio_elements;
    *reference_count = ctx->conditioning_reference_count;
    *conditioned = ctx->conditioning_present;
    if (*video_elements) {
        *video = malloc(*video_elements * sizeof(**video));
        if (*video) memcpy(*video, ctx->conditioning_video_rows,
                           *video_elements * sizeof(**video));
    }
    if (*audio_elements) {
        *audio = malloc(*audio_elements * sizeof(**audio));
        if (*audio) memcpy(*audio, ctx->conditioning_audio_rows,
                           *audio_elements * sizeof(**audio));
    }
    if (*reference_count) {
        *references = malloc(*reference_count * sizeof(**references));
        if (*references) memcpy(*references, ctx->conditioning_references,
                                *reference_count * sizeof(**references));
    }
    if ((*video_elements && !*video) || (*audio_elements && !*audio) ||
        (*reference_count && !*references)) {
        h3_text_embedding_free(text);
        free(*video); free(*audio); free(*references);
        *video = NULL; *audio = NULL; *references = NULL;
        return 0;
    }
    return 1;
}

/* Pika FL2VA prompt-dtype conditioning happens after VAE normalization,
 * before F32 augmentation. Operate on the per-request copy, not its cache.
 * The later shared DiT BF16 input cast does not move this boundary earlier. */
static void h3_round_keyframe_bf16(float *values, size_t count) {
    double delta_sq = 0.0;
    size_t changed = 0;
    for (size_t i = 0; i < count; i++) {
        uint32_t bits;
        const float value = values[i];
        memcpy(&bits, &value, sizeof(bits));
        if ((bits & UINT32_C(0x7f800000)) == UINT32_C(0x7f800000)) continue;
        bits += UINT32_C(0x7fff) + ((bits >> 16) & UINT32_C(1));
        bits &= UINT32_C(0xffff0000);
        memcpy(values+i, &bits, sizeof(bits));
        const double d = (double)values[i] - value;
        changed += d != 0.0;
        delta_sq += d*d;
    }
    if (count)
        fprintf(stderr, "[h3-keyframe-bf16] elements=%zu changed=%zu "
                "pre_augment_rms=%.8g\n", count, changed, sqrt(delta_sq/count));
}

static int h3_pika_rng_order(int ref2va) {
    const char *renoise = getenv("H3_PIKA_RENOISE");
    const char *ordered = getenv("H3_PIKA_FL2VA_RNG_ORDER");
    return !ref2va && renoise && !strcmp(renoise, "1") &&
           ordered && !strcmp(ordered, "1");
}

static void h3_augment_span_rng(float *values, size_t count, h3_rng *rng) {
    for (size_t index = 0; index < count; index++)
        values[index] = 0.999f * values[index] +
                        0.001f * h3_rng_normal(rng);
}

static void h3_augment_span(float *values, size_t count, uint64_t seed) {
    h3_rng rng;
    h3_rng_seed(&rng, seed);
    h3_augment_span_rng(values, count, &rng);
}

static int h3_augment_conditions(const h3_params *params, int ref2va,
                                 int render_width, int render_height,
                                 const h3_layout_ref *references,
                                 float *video, size_t video_elements,
                                 float *audio, size_t audio_elements) {
    size_t video_offset = 0;
    size_t audio_offset = 0;
    if (!ref2va) {
        int latent_w, latent_h;
        h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
        size_t span = (size_t)h3_video_encoder_latent_t(1) *
                      (size_t)latent_h * (size_t)latent_w / 4 * 96;
        size_t count = (size_t)(params->first_frame != NULL) +
                       (size_t)(params->last_frame != NULL);
        if (count && (span > SIZE_MAX / count || span * count != video_elements))
            return 0;
        const char *bf16 = getenv("H3_FL2VA_BF16_CONDITION");
        const int ordered = h3_pika_rng_order(ref2va);
        h3_rng aug_rng;
        if (ordered) h3_rng_seed(&aug_rng, params->seed + UINT64_C(7919));
        for (size_t index = 0; index < count; index++) {
            if (bf16 && strcmp(bf16, "1") == 0)
                h3_round_keyframe_bf16(video + video_offset, span);
            if (ordered)
                h3_augment_span_rng(video + video_offset, span, &aug_rng);
            else h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        return video_offset == video_elements && audio_elements == 0;
    }
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_layout_ref *reference = &references[index];
        if (reference->kind != H3_LAYOUT_REF_AUDIO) {
            size_t span = (size_t)reference->latent_t *
                (size_t)reference->latent_h * (size_t)reference->latent_w /
                4 * 96;
            if (span > video_elements - video_offset) return 0;
            h3_augment_span(video + video_offset, span, params->seed);
            video_offset += span;
        }
        if (reference->audio_t) {
            size_t span = (size_t)reference->audio_t * 2 * 32;
            if (span > audio_elements - audio_offset) return 0;
            h3_augment_span(audio + audio_offset, span, params->seed + 1);
            audio_offset += span;
        }
    }
    return video_offset == video_elements && audio_offset == audio_elements;
}

void h3_set_error(h3_ctx *ctx, const char *format, ...) {
    char *destination = ctx ? ctx->error : h3_global_error;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(destination, 512, format, arguments);
    va_end(arguments);
}

static int h3_is_file(const char *path) {
    struct stat status;
    return stat(path, &status) == 0 && S_ISREG(status.st_mode);
}

static char *h3_path(const char *root, const char *relative) {
    size_t size = strlen(root) + strlen(relative) + 2;
    char *result = malloc(size);
    if (result) snprintf(result, size, "%s/%s", root, relative);
    return result;
}

static int h3_require_file(h3_ctx *ctx, const char *relative) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving model path");
        return 0;
    }
    int exists = h3_is_file(path);
    if (!exists) h3_set_error(ctx, "missing required model file: %s", path);
    free(path);
    return exists;
}

static int h3_inventory(h3_ctx *ctx, const char *relative,
                        h3_component_info *info) {
    char *path = h3_path(ctx->model_dir, relative);
    if (!path) {
        h3_set_error(ctx, "out of memory resolving component path");
        return 0;
    }
    char detail[384];
    int ok = h3_st_inventory_dir(path, info, detail, sizeof(detail));
    if (!ok) h3_set_error(ctx, "%s", detail);
    free(path);
    return ok;
}

/* Two checkpoint layouts are supported:
   (a) the original Hugging Face split layout under FL2VA/ and Ref2VA/, and
   (b) the Comfy-Org single-file layout, where the model directory root holds
       quantized checkpoint files named minimax_h3_*convrot*.safetensors and
       *_nvfp4*.safetensors.  Auxiliary components (tokenizer, VAEs) live in
       the FL2VA/ subtree in either layout. */
static int h3_detect_single_file_layout(
        const char *model_dir, char *dit_name, size_t dit_capacity,
        int *has_te, int *ok_out, char *error, size_t error_size) {
    DIR *dir = opendir(model_dir);
    *has_te = 0;
    dit_name[0] = '\0';
    if (!dir) {
        *ok_out = 1;
        return -1;
    }
    int has_dit = 0;
    struct dirent *entry;
    while ((entry = readdir(dir))) {
        size_t name_length = strlen(entry->d_name);
        /* ".safetensors" is 12 characters; the old -13 offset compared one
           extra leading character and therefore never matched anything,
           silently pinning every directory to layout_mode 0. */
        if (name_length < 13 ||
            strcmp(entry->d_name + name_length - 12, ".safetensors"))
            continue;
        if (strstr(entry->d_name, "int8_convrot") ||
            strstr(entry->d_name, "convrot")) {
            snprintf(dit_name, dit_capacity, "%s", entry->d_name);
            has_dit = 1;
        } else if (strstr(entry->d_name, "nvfp4")) {
            *has_te = 1;
        }
    }
    closedir(dir);
    if (!has_dit) {
        *ok_out = 1;
        return 0;
    }
    if (!*has_te) {
        *ok_out = 0;
        snprintf(error, error_size,
                 "single-file layout detected (%s) but no nvfp4 text-encoder "
                 "file is present", dit_name);
        return 1;
    }
    *ok_out = 1;
    return 1;
}

h3_ctx *h3_load_dir(const char *model_dir) {
    h3_global_error[0] = '\0';
    if (!model_dir || !*model_dir) {
        h3_set_error(NULL, "model directory is required");
        return NULL;
    }
    h3_ctx *ctx = calloc(1, sizeof(*ctx));
    if (!ctx) {
        h3_set_error(NULL, "out of memory creating H3 context");
        return NULL;
    }
    ctx->model_dir = strdup(model_dir);
    if (!ctx->model_dir) {
        h3_set_error(NULL, "out of memory copying model path");
        free(ctx);
        return NULL;
    }
    char dit_file[256];
    int has_te = 0, layout_ok = 0, layout_mode;
    ctx->dit_weights_relative = "FL2VA/transformer";
    layout_mode = h3_detect_single_file_layout(
        ctx->model_dir, dit_file, sizeof(dit_file), &has_te,
        &layout_ok, ctx->error, sizeof(ctx->error));
    if (!layout_ok) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    if (layout_mode == 1) {
        ctx->single_file_layout = 1;
        ctx->dit_weights_relative = ".";
        char aux[256];
        int aux_ok = snprintf(aux, sizeof(aux),
                              "%s/FL2VA/tokenizer/tokenizer.json",
                              ctx->model_dir) < (int)sizeof(aux) &&
                   h3_is_file(aux);
        if (!aux_ok) {
            h3_set_error(ctx,
                         "single-file layout requires FL2VA/tokenizer/"
                         "tokenizer.json (auxiliary components)");
            snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
            h3_free(ctx);
            return NULL;
        }
        /* The quantized files cover transformer and text encoder.  The
           auxiliary pack still supplies the BF16 original text encoder
           under the exact names the consumer resolves by. */
        if (!h3_inventory(ctx, ".", &ctx->model.fl2va_transformer) ||
            !h3_inventory(ctx, "FL2VA/text_encoder",
                          &ctx->model.text_encoder)) {
            snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
            h3_free(ctx);
            return NULL;
        }
        /* A single-file convrot checkpoint whose name carries "ref2va" is the
           Ref2VA trunk; ordered-reference requests resolve their weights
           through dit_weights_relative (".") exactly like the split layout. */
        if (strstr(dit_file, "ref2va"))
            ctx->model.ref2va_transformer = ctx->model.fl2va_transformer;
    } else {
        if (!h3_require_file(ctx, "FL2VA/transformer/config.json") ||
            !h3_require_file(ctx, "FL2VA/tokenizer/tokenizer.json") ||
            !h3_inventory(ctx, "FL2VA/text_encoder", &ctx->model.text_encoder) ||
            !h3_inventory(ctx, "FL2VA/transformer", &ctx->model.fl2va_transformer)) {
            snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
            h3_free(ctx);
            return NULL;
        }
    }
    fprintf(stderr, "\n[h3-layout mode=%d te_files=%zu te_bytes=%llu "
                    "dit_files=%zu]\n",
            layout_mode, ctx->model.text_encoder.files,
            (unsigned long long)ctx->model.text_encoder.bytes,
            ctx->model.fl2va_transformer.files);
    if (!h3_inventory(ctx, "FL2VA/video_vae/source", &ctx->model.video_vae) ||
        !h3_inventory(ctx, "FL2VA/audio_vae", &ctx->model.audio_vae)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    /* Ref2VA is selected only by ordered-reference requests. Keep prompt-only
     * FL2VA usable while that optional 62 GiB checkpoint is not installed. */
    char *ref_index = h3_path(
        ctx->model_dir, "Ref2VA/transformer/model.safetensors.index.json");
    if (!ref_index) {
        h3_set_error(ctx, "out of memory resolving optional Ref2VA path");
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    int has_ref2va = h3_is_file(ref_index);
    free(ref_index);
    if (has_ref2va && !h3_inventory(
            ctx, "Ref2VA/transformer", &ctx->model.ref2va_transformer)) {
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    char metal_error[256];
    if (!h3_metal_probe(&ctx->device, metal_error, sizeof(metal_error))) {
        h3_set_error(ctx, "%s", metal_error);
        snprintf(h3_global_error, sizeof(h3_global_error), "%s", ctx->error);
        h3_free(ctx);
        return NULL;
    }
    return ctx;
}

void h3_free(h3_ctx *ctx) {
    if (!ctx) return;
    h3_cache_clear(ctx);
    free(ctx->model_dir);
    free(ctx);
}

const char *h3_last_error(const h3_ctx *ctx) {
    return ctx ? ctx->error : h3_global_error;
}

const h3_device_info *h3_device(const h3_ctx *ctx) {
    return ctx ? &ctx->device : NULL;
}

const h3_model_info *h3_model(const h3_ctx *ctx) {
    return ctx ? &ctx->model : NULL;
}

static int h3_valid_params(h3_ctx *ctx, const h3_params *params) {
    if (!params) {
        h3_set_error(ctx, "generation parameters are required");
        return 0;
    }
    if (params->width < 32 || params->height < 32 ||
        params->width % H3_CANVAS_MULTIPLE ||
        params->height % H3_CANVAS_MULTIPLE) {
        h3_set_error(ctx, "width and height must be multiples of 32 and at least 32");
        return 0;
    }
    if ((int64_t)params->width * params->height > H3_MAX_PIXELS) {
        h3_set_error(ctx, "canvas exceeds the released 768*1344 pixel limit");
        return 0;
    }
    if ((params->render_width == 0) != (params->render_height == 0)) {
        h3_set_error(ctx, "render width and height must be set together");
        return 0;
    }
    if (params->render_width) {
        if (params->render_width < 32 || params->render_height < 32 ||
            params->render_width % H3_CANVAS_MULTIPLE ||
            params->render_height % H3_CANVAS_MULTIPLE ||
            params->render_width > params->width ||
            params->render_height > params->height ||
            (int64_t)params->render_width * params->height !=
                (int64_t)params->render_height * params->width) {
            h3_set_error(ctx,
                "internal render canvas must be same-aspect multiples of 32 "
                "no larger than the output canvas");
            return 0;
        }
    }
    if (params->frames < 5 || h3_align_frame_count(params->frames) > 362) {
        h3_set_error(ctx, "frames must align within the released 5..362 range");
        return 0;
    }
    if (params->steps < 2 || params->steps > H3_MAX_STEPS) {
        h3_set_error(ctx, "denoising steps must be in [2, 1000]");
        return 0;
    }
    if (params->denoise_reuse < 1 || params->denoise_reuse > 3) {
        h3_set_error(ctx, "denoise reuse must be in [1, 3]");
        return 0;
    }
    if (params->dit_layers < H3_MIN_DIT_LAYERS ||
        params->dit_layers > H3_DEFAULT_DIT_LAYERS) {
        h3_set_error(ctx, "DiT layers must be in [35, 50]");
        return 0;
    }
    if (params->core_reuse < 1 || params->core_reuse > 6) {
        h3_set_error(ctx, "core reuse must be in [1, 6]");
        return 0;
    }
    if (params->token_reduction != 0 && params->token_reduction != 1) {
        h3_set_error(ctx, "token reduction must be zero or one");
        return 0;
    }
    if (params->dump_cond_only && (!params->dump_cond_path ||
                                   !*params->dump_cond_path ||
                                   params->cond_file_path)) {
        h3_set_error(ctx, "conditioning-only export takes one non-empty dump path");
        return 0;
    }
    if (params->use_int8_row_fc2 != 0 &&
        params->use_int8_row_fc2 != 1) {
        h3_set_error(ctx, "int8 row FC2 must be zero or one");
        return 0;
    }
    if (params->use_reference_rope != 0 &&
        params->use_reference_rope != 1) {
        h3_set_error(ctx, "reference RoPE must be zero or one");
        return 0;
    }
    if (params->ssd_streaming != 0 && params->ssd_streaming != 1) {
        h3_set_error(ctx, "SSD streaming must be zero or one");
        return 0;
    }
    if (params->ssd_streaming && params->use_int8_row_fc2) {
        h3_set_error(ctx, "SSD streaming uses original BF16 weights and cannot "
                         "be combined with int8 row FC2");
        return 0;
    }
    if (params->use_int8_row_fc2 && params->use_slower_bf16_mlp) {
        h3_set_error(ctx, "int8 row FC2 cannot be combined with the BF16 MLP");
        return 0;
    }
    if (params->use_int8_row_fc2 && !h3_device(ctx)->metal4) {
        h3_set_error(ctx, "int8 row FC2 requires an M5-class Metal 4 GPU");
        return 0;
    }
    if (params->preview_denoise != 0 && params->preview_denoise != 1) {
        h3_set_error(ctx, "denoising preview must be zero or one");
        return 0;
    }
    if (params->preview_denoise && !params->on_frame) {
        h3_set_error(ctx, "denoising preview requires a frame callback");
        return 0;
    }
    if (params->core_reuse > 1 && params->denoise_reuse > 1) {
        h3_set_error(ctx, "core reuse and denoiser reuse cannot be combined");
        return 0;
    }
    if (params->reference_count && !params->references) {
        h3_set_error(ctx, "reference_count is nonzero but references is NULL");
        return 0;
    }
    if (params->reference_count > 12) {
        h3_set_error(ctx, "Ref2VA supports at most 12 references");
        return 0;
    }
    if (params->reference_image_size != H3_REFERENCE_IMAGE_MATCH &&
        params->reference_image_size != H3_REFERENCE_IMAGE_MAX) {
        h3_set_error(ctx, "unknown reference image sizing policy");
        return 0;
    }
    if (params->reference_count && (params->first_frame || params->last_frame)) {
        h3_set_error(ctx, "full references cannot be combined with frame anchors");
        return 0;
    }
    size_t images = 0, videos = 0, audio_inputs = 0, visual = 0;
    for (size_t index = 0; index < params->reference_count; index++) {
        const h3_reference *reference = &params->references[index];
        if (!reference->path || !*reference->path) {
            h3_set_error(ctx, "reference %zu has no input path", index + 1);
            return 0;
        }
        switch (reference->kind) {
        case H3_REFERENCE_IMAGE:
            images++; visual++;
            break;
        case H3_REFERENCE_VIDEO:
            videos++; visual++;
            if (reference->include_embedded_audio) audio_inputs++;
            break;
        case H3_REFERENCE_AUDIO:
            audio_inputs++;
            break;
        case H3_REFERENCE_VIDEO_AUDIO:
            videos++; visual++; audio_inputs++;
            if (!reference->audio_path || !*reference->audio_path) {
                h3_set_error(ctx,
                    "video+audio reference %zu has no soundtrack path",
                    index + 1);
                return 0;
            }
            break;
        default:
            h3_set_error(ctx, "reference %zu has an unknown type", index + 1);
            return 0;
        }
    }
    if (images > 9 || videos > 3 || audio_inputs > 3) {
        h3_set_error(ctx,
            "Ref2VA limits are 9 images, 3 videos, and 3 audio inputs");
        return 0;
    }
    if (params->reference_count && !visual) {
        h3_set_error(ctx, "reference audio requires an image or video reference");
        return 0;
    }
    return 1;
}

typedef struct {
    h3_ctx *ctx;
    const h3_params *params;
    int cancelled;
} h3_generation_progress;

static void h3_progress_emit(h3_generation_progress *state, const char *phase,
                             int completed, int total) {
    if (!state || state->cancelled || !state->params->on_progress) return;
    if (state->params->on_progress(phase, completed, total,
                                   state->params->callback_opaque)) {
        state->cancelled = 1;
        h3_set_error(state->ctx, "generation cancelled during %s", phase);
    }
}

/* R10-iter: env-guarded (H3_MEM_LOG=1) stage-boundary resident-footprint
 * probe.  host_resident_mib() measures the process's wired+dirty resident
 * bytes from the Mach host port — same accounting the memory governor
 * watches — and includes Metal-backed wired pages, which getrusage RSS
 * alone misses on Apple Silicon unified memory. */
static h3_dit_gguf *g_h3_te_gguf_binding;

static void h3_memlog(const char *stage) {
    if (!getenv("H3_MEM_LOG")) return;
    fprintf(stderr, "h3: memlog: %-24s resident %llu MiB\n", stage,
            (unsigned long long)h3_cond_io_resident_mib());
    fflush(stderr);
}

static void h3_text_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "text encoder", completed, total);
}

static void h3_dit_progress_bridge(const char *phase, int completed, int total,
                                   void *opaque) {
    h3_progress_emit(opaque, phase, completed, total);
}

static void h3_vae_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "video VAE load", completed, total);
}

static void h3_preview_vae_progress_bridge(int completed, int total,
                                           void *opaque) {
    h3_progress_emit(opaque, "preview VAE load", completed, total);
}

static void h3_audio_vae_progress_bridge(int completed, int total,
                                         void *opaque) {
    h3_progress_emit(opaque, "audio VAE", completed, total);
}

static void h3_audio_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "audio VAE encoder", completed, total);
}

static void h3_video_encoder_progress_bridge(int completed, int total,
                                             void *opaque) {
    h3_progress_emit(opaque, "video VAE encoder", completed, total);
}

static h3_video_vae_decoder *h3_acquire_video_decoder(
        h3_ctx *ctx, const char *key, const char *weight_directory,
        int latent_height, int latent_width, h3_video_vae_progress progress,
        void *progress_opaque, int *cached, char *error, size_t error_size) {
    *cached = 0;
    if (ctx->cache_enabled && ctx->video_decoder &&
        ctx->video_decoder_key && !strcmp(ctx->video_decoder_key, key)) {
        *cached = 1;
        fprintf(stderr, "h3: video VAE cache hit\n");
        return ctx->video_decoder;
    }
    if (ctx->cache_enabled) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    h3_video_vae_decoder *decoder = h3_video_vae_decoder_load(
        weight_directory, "h3_shaders.metal", latent_height, latent_width,
        progress, progress_opaque, error, error_size);
    if (!decoder || !ctx->cache_enabled) return decoder;
    char *key_copy = strdup(key);
    if (!key_copy) {
        fprintf(stderr, "h3: warning: could not retain video VAE cache key\n");
        return decoder;
    }
    ctx->video_decoder = decoder;
    ctx->video_decoder_key = key_copy;
    *cached = 1;
    fprintf(stderr, "h3: video VAE cache miss; decoder retained\n");
    return decoder;
}

static void h3_vision_progress_bridge(int completed, int total, void *opaque) {
    h3_progress_emit(opaque, "Qwen vision", completed, total);
}

static void h3_rgb_f32_to_u8_into(const float *rgb, size_t count,
                                  uint8_t *out) {
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        out[index] = (uint8_t)lrintf(scaled);
    }
}

/* Low-memory streaming mux sink: each decoded frame window is quantized and
 * pushed straight into the running FFmpeg child, so neither the whole-clip
 * F32 RGB nor the whole-clip RGB24 buffer is ever resident. Enabled per call
 * with H3_STREAM_RGB=1 when an output path exists and no
 * per-frame callback needs the full clip. */
struct h3_av_sink {
    h3_ffmpeg_av_pipe *pipe;
    h3_generation_progress *progress;
    uint8_t *window;
    size_t window_capacity;
    int scale, out_w, out_h, source_w, source_h;
    int frames_done, frames_total;
    int error;
    char detail[256];
};

static int h3_av_sink_call(void *opaque, const float *rgb, int frames,
                           int height, int width) {
    struct h3_av_sink *sink = opaque;
    if (sink->error) return 1;
    if (height != sink->source_h || width != sink->source_w) {
        snprintf(sink->detail, sizeof(sink->detail),
                 "unexpected frame window %dx%d", width, height);
        sink->error = EINVAL;
        return 1;
    }
    size_t window_bytes = (size_t)frames * (size_t)height * (size_t)width * 3;
    if (sink->window_capacity < window_bytes) {
        uint8_t *grown = realloc(sink->window, window_bytes);
        if (!grown) {
            sink->error = ENOMEM;
            snprintf(sink->detail, sizeof(sink->detail),
                     "out of memory for streamed RGB window");
            return 1;
        }
        sink->window = grown;
        sink->window_capacity = window_bytes;
    }
    h3_rgb_f32_to_u8_into(rgb, window_bytes, sink->window);
    const uint8_t *pixels = sink->window;
    uint8_t *resized = NULL;
    if (sink->scale) {
        if (!h3_resize_rgb24_high_quality(sink->window, frames, width, height,
                                          sink->out_w, sink->out_h,
                                          &resized)) {
            snprintf(sink->detail, sizeof(sink->detail),
                     "cannot resize streamed RGB window");
            sink->error = EINVAL;
            return 1;
        }
        pixels = resized;
    }
    char pipe_error[256];
    int ok = h3_ffmpeg_av_pipe_write_video(sink->pipe, pixels, frames,
                                           pipe_error, sizeof(pipe_error));
    free(resized);
    if (!ok) {
        sink->error = EIO;
        snprintf(sink->detail, sizeof(sink->detail), "%s", pipe_error);
        return 1;
    }
    sink->frames_done += frames;
    if (sink->progress)
        h3_progress_emit(sink->progress, "FFmpeg", sink->frames_done,
                         sink->frames_total);
    return sink->progress && sink->progress->cancelled ? 1 : 0;
}

static uint8_t *h3_rgb_f32_to_u8(const float *rgb, size_t count) {
    uint8_t *output = malloc(count);
    if (!output) return NULL;
    for (size_t index = 0; index < count; index++) {
        float scaled = rgb[index] * 255.0f;
        if (scaled < 0.0f) scaled = 0.0f;
        if (scaled > 255.0f) scaled = 255.0f;
        output[index] = (uint8_t)lrintf(scaled);
    }
    return output;
}

typedef struct {
    h3_generation_progress *progress;
    h3_video_vae_decoder *decoder;
    int latent_t;
    int latent_h;
    int latent_w;
    int output_frames;
    int output_width;
    int output_height;
    int failed;
} h3_live_preview;

static int h3_deliver_denoise_preview(int completed_steps, int total_steps,
                                      const float *video_latent,
                                      size_t video_elements, void *opaque) {
    h3_live_preview *preview = opaque;
    if (!preview || !preview->progress || !preview->decoder || !video_latent) {
        if (preview && preview->progress)
            h3_set_error(preview->progress->ctx,
                         "invalid denoising preview latent");
        if (preview) preview->failed = 1;
        return 1;
    }
    size_t expected = (size_t)24 * (size_t)preview->latent_t *
                      (size_t)preview->latent_h * (size_t)preview->latent_w;
    if (video_elements != expected) {
        h3_set_error(preview->progress->ctx,
                     "invalid denoising preview latent size");
        preview->failed = 1;
        return 1;
    }
    char detail[512];
    h3_video_frames decoded;
    memset(&decoded, 0, sizeof(decoded));
    int frame_index = 0;
    if (!h3_video_vae_decoder_preview(
            preview->decoder, video_latent, preview->latent_t,
            &decoded, &frame_index, detail, sizeof(detail))) {
        h3_set_error(preview->progress->ctx,
                     "cannot decode denoising preview: %s", detail);
        preview->failed = 1;
        return 1;
    }
    size_t count = (size_t)decoded.width * (size_t)decoded.height * 3;
    uint8_t *rgb = h3_rgb_f32_to_u8(decoded.rgb, count);
    h3_video_frames_free(&decoded);
    if (!rgb) {
        h3_set_error(preview->progress->ctx,
                     "out of memory converting denoising preview");
        preview->failed = 1;
        return 1;
    }
    int source_width = preview->latent_w * H3_VAE_SPATIAL_RATIO;
    int source_height = preview->latent_h * H3_VAE_SPATIAL_RATIO;
    if (source_width != preview->output_width ||
        source_height != preview->output_height) {
        uint8_t *resized = NULL;
        if (!h3_resize_rgb24_high_quality(
                rgb, 1, source_width, source_height,
                preview->output_width, preview->output_height, &resized)) {
            free(rgb);
            h3_set_error(preview->progress->ctx,
                         "cannot resize denoising preview");
            preview->failed = 1;
            return 1;
        }
        free(rgb);
        rgb = resized;
    }
    h3_frame frame = {
        preview->output_width, preview->output_height,
        preview->output_width * 3, rgb, frame_index,
        preview->output_frames, completed_steps - 1, total_steps
    };
    int cancelled = preview->progress->params->on_frame(
        &frame, preview->progress->params->callback_opaque);
    free(rgb);
    if (cancelled) {
        h3_set_error(preview->progress->ctx,
                     "generation cancelled during denoising preview %d",
                     completed_steps);
        preview->failed = 1;
        return 1;
    }
    return 0;
}

/* Qwen consumes reference video as time-major two-frame blocks, while the
 * visual VAE and media boundary retain channel-major [3,T,H,W]. */
static float *h3_extract_vision_pair(const float *pixels, int frames,
                                     int height, int width,
                                     int first, int second) {
    if (!pixels || frames < 1 || height < 1 || width < 1 || first < 0 ||
        second < 0 || first >= frames || second >= frames) return NULL;
    size_t area = (size_t)height * (size_t)width;
    if (area > SIZE_MAX / 6 || 6 * area > SIZE_MAX / sizeof(float)) return NULL;
    float *pair = malloc(6 * area * sizeof(*pair));
    if (!pair) return NULL;
    const int times[2] = {first, second};
    for (int time = 0; time < 2; time++)
        for (int channel = 0; channel < 3; channel++) {
            size_t source = ((size_t)channel * (size_t)frames +
                             (size_t)times[time]) * area;
            size_t destination = ((size_t)time * 3 +
                                  (size_t)channel) * area;
            memcpy(pair + destination, pixels + source,
                   area * sizeof(*pair));
        }
    return pair;
}

h3_result *h3_generate(h3_ctx *ctx, const char *prompt,
                       const h3_params *params) {
    if (!ctx) return NULL;
    ctx->error[0] = '\0';
    if (!prompt || !*prompt) {
        h3_set_error(ctx, "prompt must not be empty");
        return NULL;
    }
    if (!h3_valid_params(ctx, params)) return NULL;
    int render_width = params->render_width ? params->render_width :
                                               params->width;
    int render_height = params->render_height ? params->render_height :
                                                 params->height;
    if (h3_align_frame_count(params->frames) < 22) {
        h3_set_error(ctx,
            "generation requires at least one trained 22-frame decoder chunk");
        return NULL;
    }
    int ref2va = params->reference_count != 0;
    int replay_pin_w = 0, replay_pin_h = 0;
    const char *pin = getenv("H3_REF_REPLAY_CANVAS");
    if (pin && *pin &&
        (!params->cond_file_path || params->reference_count != 1 ||
         params->references[0].kind != H3_REFERENCE_IMAGE ||
         !h3_ref_replay_canvas(pin, &replay_pin_w, &replay_pin_h))) {
        h3_set_error(ctx, "H3_REF_REPLAY_CANVAS requires one replayed image and a 32-aligned WxH (32..2048)");
        return NULL;
    }
    if (ref2va && !ctx->model.ref2va_transformer.files) {
        h3_set_error(ctx, "ordered references require the Ref2VA checkpoint");
        return NULL;
    }
    h3_generation_progress progress = {ctx, params, 0};
    h3_temporal_shape temporal = h3_temporal(params->frames);
    int latent_w, latent_h;
    h3_latent_canvas(render_width, render_height, &latent_w, &latent_h);
    h3_tokenizer *tokenizer = NULL;
    uint32_t *ids = NULL;
    size_t token_count = 0;
    h3_cond_io_result cond_io = {0};
    int cond_io_active = 0;
    size_t visual_capacity = ref2va ? params->reference_count :
        (size_t)(params->first_frame != NULL) +
        (size_t)(params->last_frame != NULL);
    size_t visual_count = 0;
    float **condition_pixels = NULL;
    int *condition_widths = NULL;
    int *condition_heights = NULL;
    int *condition_frames = NULL;
    size_t *visual_reference_indices = NULL;
    size_t *reference_visual_indices = NULL;
    h3_vision_output *vision_outputs = NULL;
    size_t vision_output_count = 0;
    h3_reference_presentation *presentations = NULL;
    double **presentation_timestamps = NULL;
    h3_layout_ref *layout_references = NULL;
    int keyframes[2] = {0, 0};
    size_t keyframe_count = 0;
    float *condition_video_rows = NULL;
    size_t condition_video_elements = 0;
    float *condition_audio_rows = NULL;
    size_t condition_audio_elements = 0;
    h3_text_embedding text;
    memset(&text, 0, sizeof(text));
    h3_layout layout;
    memset(&layout, 0, sizeof(layout));
    h3_dit *dit = NULL;
    h3_video_vae_decoder *preview_decoder = NULL;
    h3_live_preview live_preview;
    memset(&live_preview, 0, sizeof(live_preview));
    float *video = NULL, *audio = NULL;
    h3_video_frames frames;
    memset(&frames, 0, sizeof(frames));
    struct h3_av_sink av_sink;
    memset(&av_sink, 0, sizeof(av_sink));
    h3_audio_waveform waveform;
    memset(&waveform, 0, sizeof(waveform));
    uint8_t *rgb8 = NULL;
    h3_result *result = NULL;
    char *conditioning_key = NULL;
    char *prepared_key = NULL;
    char *decoder_key = NULL;
    int conditioning_hit = 0;
    int conditioned = 0;
    int dit_is_cached = 0;
    int decoder_is_cached = 0;
    /* Single-file layout: the quantized checkpoint at the model-dir root is
       the trunk; tokenizer/TE/VAEs stay in the FL2VA auxiliary pack. */
    int ref_aux = ref2va && !ctx->single_file_layout;
    char *tokenizer_path = h3_path(ctx->model_dir, ref_aux ?
        "Ref2VA/tokenizer/tokenizer.json" : "FL2VA/tokenizer/tokenizer.json");
    char *text_path = h3_path(ctx->model_dir, ref_aux ?
        "Ref2VA/text_encoder" : "FL2VA/text_encoder");
    char *vision_path = NULL;
    char *dit_path = h3_path(ctx->model_dir, ref_aux ?
        "Ref2VA/transformer" : ctx->dit_weights_relative);
    char *vae_path = h3_path(ctx->model_dir, ref_aux ?
        "Ref2VA/video_vae/source" : "FL2VA/video_vae/source");
    char *audio_vae_path = h3_path(ctx->model_dir, ref_aux ?
        "Ref2VA/audio_vae" : "FL2VA/audio_vae");
    if (!tokenizer_path || !text_path || !dit_path || !vae_path ||
        !audio_vae_path) {
        h3_set_error(ctx, "out of memory resolving generation model paths");
        goto cleanup;
    }

    /* R10-iter audit hook: H3_TE_GGUF_DIR = path to a text-encoder
       GGUF (llama-style tensor names, e.g. the TE farm ladder).  The
       containing directory opens as an empty safetensors store (the
       GGUF-backed-dir path already supported for the transformer) and
       the TE alias fallback in h3_weights.c answers every weight
       request from the GGUF.  Geometry that does not match the engine
       TE constants fails closed at the shape check — no silent
       reinterpretation. */
    {
        const char *te_gguf_path = getenv("H3_TE_GGUF_DIR");
        if (te_gguf_path && te_gguf_path[0]) {
            char terr[256];
            g_h3_te_gguf_binding =
                h3_dit_gguf_scan_te(te_gguf_path, terr, sizeof terr);
            if (!g_h3_te_gguf_binding) {
                h3_set_error(ctx, "H3_TE_GGUF_DIR scan failed: %s", terr);
                goto cleanup;
            }
            char *dir = strdup(te_gguf_path);
            char *slash = dir ? strrchr(dir, '/') : NULL;
            if (!dir || !slash) {
                free(dir);
                h3_set_error(ctx,
                    "H3_TE_GGUF_DIR must be an absolute path to a .gguf file");
                goto cleanup;
            }
            *slash = '\0';
            /* The TE Q4 GGUF has language weights only. Read only the
               native vision tensors for the media frontend; the language
               encoder continues to use the separate chunked GGUF store. */
            vision_path = text_path;
            text_path = dir;
            h3_weights_set_te_gguf_fallback(g_h3_te_gguf_binding);
            fprintf(stderr,
                "[h3] TE GGUF adapter armed: %s (%zu tensors); text_encoder dir -> %s\n",
                te_gguf_path, h3_dit_gguf_entry_count(g_h3_te_gguf_binding), dir);

            /* R06-loader (2026-12-06): hand weight answering to the
               chunked mmap loader when it accepts the file — bf16
               answers, 16k-element chunks, hardware-__fp16-exact; the
               scan adapter above stays armed as the fallback answer. */
            {
                char cerr[256];
                if (h3_te_gguf_attach_path(te_gguf_path, cerr, sizeof cerr))
                    fprintf(stderr,
                        "[h3] TE GGUF chunked loader attached: %zu weights, "
                        "%d TE layers, 16k-element chunks (mmap, MADV_RANDOM)\n",
                        h3_te_gguf_entry_count(h3_te_gguf_current()),
                        h3_te_gguf_layer_count(h3_te_gguf_current()));
                else
                    fprintf(stderr, "[h3] TE GGUF chunked loader declined "
                            "(%s); scan adapter answers instead\n", cerr);
            }
        }
    }
    conditioning_key = h3_conditioning_key(
        prompt, params, render_width, render_height, ref2va);
    if (!conditioning_key) {
        h3_set_error(ctx, "out of memory constructing conditioning cache key");
        goto cleanup;
    }
    prepared_key = h3_prepared_key(
        conditioning_key, params, render_width, render_height);
    if (!prepared_key) {
        h3_set_error(ctx, "out of memory constructing prepared-model cache key");
        goto cleanup;
    }
    h3_key decoder_cache_key = {0};
    if (!h3_key_append(&decoder_cache_key, "%s|%dx%d", vae_path,
                       latent_h, latent_w)) {
        h3_set_error(ctx, "out of memory constructing decoder cache key");
        goto cleanup;
    }
    decoder_key = decoder_cache_key.text;
    if (ctx->cache_enabled && ctx->video_decoder &&
        (!ctx->video_decoder_key || strcmp(ctx->video_decoder_key, decoder_key))) {
        h3_video_vae_decoder_free(ctx->video_decoder);
        ctx->video_decoder = NULL;
        free(ctx->video_decoder_key);
        ctx->video_decoder_key = NULL;
    }
    if (ctx->cache_enabled && ctx->dit &&
        (!ctx->dit_key || strcmp(ctx->dit_key, prepared_key))) {
        h3_dit_free(ctx->dit);
        ctx->dit = NULL;
        free(ctx->dit_key);
        ctx->dit_key = NULL;
    }
    conditioning_hit = ctx->cache_enabled && ctx->conditioning_key &&
        !strcmp(ctx->conditioning_key, conditioning_key);
    char detail[512];
    if (conditioning_hit) {
        size_t cached_reference_count = 0;
        if (!h3_conditioning_cache_load(
                ctx, &text, &condition_video_rows, &condition_video_elements,
                &condition_audio_rows, &condition_audio_elements,
                &layout_references, &cached_reference_count, &conditioned) ||
            cached_reference_count != (ref2va ? params->reference_count : 0)) {
            h3_set_error(ctx, "cannot restore cached conditioning");
            goto cleanup;
        }
        if (!ref2va) {
            if (params->first_frame) keyframes[keyframe_count++] = 0;
            if (params->last_frame)
                keyframes[keyframe_count++] = temporal.frame_count - 1;
        }
        fprintf(stderr, "h3: conditioning cache hit\n");
    } else {
    /* R52: typed Ref2VA conditioning replay.  The H3C1 file already carries
       the exact text embedding plus the patchified reference rows, so a
       ref2va run can skip the 62 GiB Qwen3-VL load, the vision pass and the
       reference VAE encode entirely.  Reference *layout* is rebuilt from the
       reference files' geometry (cheap ffprobe + canvas math), which is the
       only thing the file does not store. */
    int replayed_conditions = 0;
    h3_cond_io_result replay;
    memset(&replay, 0, sizeof replay);
    if (params->cond_file_path && ref2va) {
        char replay_error[1024];
        if (!h3_cond_io_load(params->cond_file_path, text_path, tokenizer_path,
                             prompt, &replay, replay_error,
                             sizeof replay_error)) {
            h3_set_error(ctx, "cond-file: %s", replay_error);
            goto cleanup;
        }
        text = replay.text;
        condition_video_rows = replay.video_rows;
        condition_video_elements = replay.video_elements;
        condition_audio_rows = replay.audio_rows;
        condition_audio_elements = replay.audio_elements;
        if (!replay.conditioned || !replay.video_rows ||
            replay.video_elements == 0) {
            h3_set_error(ctx,
                "cond-file: file carries no reference conditioning rows");
            goto cleanup;
        }
        layout_references = calloc(params->reference_count,
                                   sizeof(*layout_references));
        if (!layout_references) {
            h3_set_error(ctx, "out of memory rebuilding reference layout");
            goto cleanup;
        }
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width = 0, source_height = 0;
            int media_width = 0, media_height = 0;
            if (!h3_ffprobe_visual_size(reference->path, &source_width,
                                        &source_height, detail, sizeof detail)) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (replay_pin_w) {
                    media_width = replay_pin_w;
                    media_height = replay_pin_h;
                } else if (!h3_reference_image_canvas(
                        source_width, source_height, render_width,
                        render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx, "cannot resolve replayed reference canvas");
                    goto cleanup;
                }
            } else if (!h3_reference_video_canvas(source_width, source_height,
                                                  &media_width, &media_height)) {
                h3_set_error(ctx, "cannot resolve replayed reference video canvas");
                goto cleanup;
            }
            int ref_latent_w = 0, ref_latent_h = 0;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            int ref_latent_t = reference->kind == H3_REFERENCE_IMAGE ?
                1 : h3_video_encoder_latent_t(temporal.frame_count);
            if (replay_pin_w) {
                size_t need = (size_t)ref_latent_t * ref_latent_h *
                              ref_latent_w / 4 * 96;
                if (need != condition_video_elements) {
                    h3_set_error(ctx,
                        "reference replay canvas %dx%d needs %zu video elements, file has %zu",
                        media_width, media_height, need, condition_video_elements);
                    goto cleanup;
                }
                fprintf(stderr,
                        "h3: reference replay source canvas %dx%d; %zu elements checked for %dx%d render\n",
                        media_width, media_height, need, render_width, render_height);
            }
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                ref_latent_t, ref_latent_h, ref_latent_w, 0};
        }
        conditioned = 1;
        replayed_conditions = 1;
        fprintf(stderr,
                "h3: cond replay: text %zu tokens, %zu reference rows "
                "restored from %s (text encoder never loaded)\n",
                text.tokens, condition_video_elements, params->cond_file_path);
    }
    if (!replayed_conditions) {
    if (visual_capacity) {
        condition_pixels = calloc(visual_capacity, sizeof(*condition_pixels));
        condition_widths = calloc(visual_capacity, sizeof(*condition_widths));
        condition_heights = calloc(visual_capacity, sizeof(*condition_heights));
        condition_frames = calloc(visual_capacity, sizeof(*condition_frames));
        visual_reference_indices = calloc(
            visual_capacity, sizeof(*visual_reference_indices));
        reference_visual_indices = malloc(
            params->reference_count * sizeof(*reference_visual_indices));
        if (reference_visual_indices)
            for (size_t index = 0; index < params->reference_count; index++)
                reference_visual_indices[index] = SIZE_MAX;
        if (ref2va) {
            layout_references = calloc(visual_capacity,
                                       sizeof(*layout_references));
            presentations = calloc(params->reference_count,
                                   sizeof(*presentations));
            presentation_timestamps = calloc(
                params->reference_count, sizeof(*presentation_timestamps));
        }
        if (!condition_pixels || !condition_widths || !condition_heights ||
            !condition_frames || !visual_reference_indices ||
            !reference_visual_indices ||
            (ref2va && (!layout_references || !presentations ||
                        !presentation_timestamps))) {
            h3_set_error(ctx, "out of memory preparing visual references");
            goto cleanup;
        }
    }
    h3_progress_emit(&progress, "tokenizer", 0, 1);
    tokenizer = h3_tokenizer_load(tokenizer_path, detail, sizeof(detail));
    if (!tokenizer) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_progress_emit(&progress, "tokenizer", 1, 1);
    if (progress.cancelled) goto cleanup;
    if (ref2va) {
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            if (reference->kind == H3_REFERENCE_AUDIO) {
                presentations[index].kind = H3_PRESENTATION_AUDIO;
                layout_references[index] = (h3_layout_ref){
                    H3_LAYOUT_REF_AUDIO, 0, 0, 0, 0};
                continue;
            }
            int source_width, source_height, media_width, media_height;
            if (!h3_ffprobe_visual_size(reference->path,
                                        &source_width, &source_height,
                                        detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (reference->kind == H3_REFERENCE_IMAGE) {
                if (!h3_reference_image_canvas(
                        source_width, source_height,
                        render_width, render_height,
                        params->reference_image_size == H3_REFERENCE_IMAGE_MAX ?
                        2048 : 0, &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference image %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_image_f32(
                        reference->path, media_width, media_height,
                        H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                condition_frames[visual_count] = 1;
                presentations[index].kind = H3_PRESENTATION_IMAGE;
                presentations[index].vision_count = 1;
                vision_output_count++;
            } else {
                if (!h3_reference_video_canvas(
                        source_width, source_height,
                        &media_width, &media_height)) {
                    h3_set_error(ctx,
                        "cannot resolve reference video %zu canvas", index + 1);
                    goto cleanup;
                }
                if (!h3_ffmpeg_read_video_f32(
                        reference->path, media_width, media_height,
                        temporal.frame_count, &condition_pixels[visual_count],
                        &condition_frames[visual_count],
                        detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                size_t samples = ((size_t)condition_frames[visual_count] + 11) / 12;
                size_t blocks = (samples + 1) / 2;
                if (vision_output_count > SIZE_MAX - blocks) {
                    h3_set_error(ctx, "reference video vision count overflows");
                    goto cleanup;
                }
                presentation_timestamps[index] = malloc(
                    blocks * sizeof(*presentation_timestamps[index]));
                if (!presentation_timestamps[index]) {
                    h3_set_error(ctx,
                        "out of memory allocating reference video timestamps");
                    goto cleanup;
                }
                for (size_t block = 0; block < blocks; block++) {
                    size_t first = 2 * block;
                    size_t second = first + 1 < samples ? first + 1 : first;
                    presentation_timestamps[index][block] =
                        ((double)first + (double)second) / 4.0;
                }
                presentations[index].kind = H3_PRESENTATION_VIDEO;
                presentations[index].vision_count = blocks;
                presentations[index].timestamps = presentation_timestamps[index];
                vision_output_count += blocks;
            }
            condition_widths[visual_count] = media_width;
            condition_heights[visual_count] = media_height;
            visual_reference_indices[visual_count] = index;
            reference_visual_indices[index] = visual_count;
            int ref_latent_w, ref_latent_h;
            h3_latent_canvas(media_width, media_height,
                             &ref_latent_w, &ref_latent_h);
            layout_references[index] = (h3_layout_ref){
                reference->kind == H3_REFERENCE_IMAGE ?
                    H3_LAYOUT_REF_IMAGE : H3_LAYOUT_REF_VIDEO,
                h3_video_encoder_latent_t(condition_frames[visual_count]),
                ref_latent_h, ref_latent_w, 0};
            visual_count++;
        }

        size_t total_audio_samples = 0;
        for (size_t index = 0; index < params->reference_count; index++) {
            const h3_reference *reference = &params->references[index];
            const char *audio_path = NULL;
            int truncate = 0;
            int max_samples = 32000 * 15;
            if (reference->kind == H3_REFERENCE_AUDIO) {
                audio_path = reference->path;
            } else if (reference->kind == H3_REFERENCE_VIDEO_AUDIO) {
                audio_path = reference->audio_path;
                truncate = 1;
            } else if (reference->kind == H3_REFERENCE_VIDEO &&
                       reference->include_embedded_audio) {
                audio_path = reference->path;
                truncate = 1;
            }
            if (!audio_path) continue;
            if (truncate) {
                size_t visual = reference_visual_indices[index];
                if (visual == SIZE_MAX) {
                    h3_set_error(ctx,
                        "video soundtrack %zu has no decoded video", index + 1);
                    goto cleanup;
                }
                max_samples = (int)llround(
                    (double)condition_frames[visual] * 32000.0 / H3_FPS);
                if (max_samples < 64000) {
                    h3_set_error(ctx,
                        "video soundtrack %zu requires at least 2 seconds; "
                        "request at least 56 output frames", index + 1);
                    goto cleanup;
                }
            }
            float *pcm = NULL;
            int samples = 0;
            if (!h3_ffmpeg_read_audio_f32(
                    audio_path, max_samples, truncate, &pcm, &samples,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if ((size_t)samples > (size_t)32000 * 15 - total_audio_samples) {
                free(pcm);
                h3_set_error(ctx,
                    "ordered reference audio exceeds 15 seconds in total");
                goto cleanup;
            }
            h3_audio_latent latent;
            memset(&latent, 0, sizeof(latent));
            if (!h3_audio_vae_encode(
                    audio_vae_path, "h3_shaders.metal", pcm, samples,
                    h3_audio_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail))) {
                free(pcm);
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            free(pcm);
            if (latent.channels != 32 || latent.stereo != 2 ||
                latent.length < 1 ||
                (size_t)latent.length > SIZE_MAX / 2 / 32) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "reference audio encoder produced invalid geometry");
                goto cleanup;
            }
            size_t elements = (size_t)latent.length * 2 * 32;
            if (condition_audio_elements > SIZE_MAX - elements ||
                condition_audio_elements + elements >
                    SIZE_MAX / sizeof(*condition_audio_rows)) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx, "reference audio row count overflows");
                goto cleanup;
            }
            float *grown = realloc(
                condition_audio_rows,
                (condition_audio_elements + elements) * sizeof(*grown));
            if (!grown) {
                h3_audio_latent_free(&latent);
                h3_set_error(ctx,
                    "out of memory packing reference audio conditions");
                goto cleanup;
            }
            condition_audio_rows = grown;
            float *rows = condition_audio_rows + condition_audio_elements;
            for (int stereo = 0; stereo < 2; stereo++)
                for (int time = 0; time < latent.length; time++)
                    for (int channel = 0; channel < 32; channel++) {
                        size_t source = ((size_t)channel * 2 +
                                         (size_t)stereo) * latent.length +
                                        (size_t)time;
                        size_t destination = ((size_t)stereo * latent.length +
                                              (size_t)time) * 32 +
                                             (size_t)channel;
                        rows[destination] = latent.values[source];
                    }
            condition_audio_elements += elements;
            total_audio_samples += (size_t)samples;
            layout_references[index].audio_t = latent.length;
            presentations[index].has_audio = 1;
            h3_audio_latent_free(&latent);
            if (progress.cancelled) goto cleanup;
        }
    } else {
        if (params->first_frame) {
            keyframes[keyframe_count++] = 0;
            if (!h3_ffmpeg_read_image_f32(
                    params->first_frame, render_width, render_height,
                    h3_center_crop_keyframe(ref2va) ?
                        H3_IMAGE_FIT_CENTER_CROP_FIRST : H3_IMAGE_FIT_STRETCH, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        if (params->last_frame) {
            keyframes[keyframe_count++] = temporal.frame_count - 1;
            if (!h3_ffmpeg_read_image_f32(
                    params->last_frame, render_width, render_height,
                    h3_center_crop_keyframe(ref2va) ?
                        H3_IMAGE_FIT_CENTER_CROP_FIRST : H3_IMAGE_FIT_COVER, &condition_pixels[visual_count],
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            condition_widths[visual_count] = render_width;
            condition_heights[visual_count] = render_height;
            condition_frames[visual_count] = 1;
            visual_count++;
        }
        vision_output_count = visual_count;
    }
    if (vision_output_count) {
        vision_outputs = calloc(vision_output_count, sizeof(*vision_outputs));
        if (!vision_outputs) {
            h3_set_error(ctx, "out of memory allocating Qwen vision outputs");
            goto cleanup;
        }
    }

    if (visual_count) {
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t rows = (size_t)image_latent_t *
                          (size_t)image_latent_h * (size_t)image_latent_w / 4;
            if (rows > SIZE_MAX / 96 ||
                condition_video_elements > SIZE_MAX - rows * 96) {
                h3_set_error(ctx, "condition row count overflows");
                goto cleanup;
            }
            condition_video_elements += rows * 96;
        }
        if (condition_video_elements > SIZE_MAX /
                                       sizeof(*condition_video_rows)) {
            h3_set_error(ctx, "condition storage size overflows");
            goto cleanup;
        }
        condition_video_rows = malloc(condition_video_elements *
                                      sizeof(*condition_video_rows));
        if (!condition_video_rows) {
            h3_set_error(ctx, "out of memory allocating visual condition rows");
            goto cleanup;
        }
        size_t condition_offset = 0;
        for (size_t image = 0; image < visual_count; image++) {
            int image_latent_w, image_latent_h;
            h3_latent_canvas(condition_widths[image], condition_heights[image],
                             &image_latent_w, &image_latent_h);
            int image_latent_t = h3_video_encoder_latent_t(
                condition_frames[image]);
            size_t row_elements = (size_t)image_latent_t *
                                  (size_t)image_latent_h *
                                  (size_t)image_latent_w / 4 * 96;
            h3_video_latent latent;
            memset(&latent, 0, sizeof(latent));
            int encoded = h3_sample_keyframe_posterior(ref2va) ?
                h3_video_vae_encode_keyframe_sample(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_heights[image], condition_widths[image], 42,
                    h3_video_encoder_progress_bridge, &progress, &latent,
                    detail, sizeof(detail)) :
                h3_video_vae_encode(
                    vae_path, "h3_shaders.metal", condition_pixels[image],
                    condition_frames[image], condition_heights[image],
                    condition_widths[image],
                    h3_video_encoder_progress_bridge, &progress,
                    &latent, detail, sizeof(detail));
            if (!encoded) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            if (latent.time != image_latent_t ||
                latent.height != image_latent_h ||
                latent.width != image_latent_w) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx,
                    "visual condition VAE produced unexpected latent geometry");
                goto cleanup;
            }
            float *rows = condition_video_rows + condition_offset;
            if (!h3_dit_patchify_video(
                    latent.values, 24, image_latent_t,
                    image_latent_h, image_latent_w,
                    rows, row_elements)) {
                h3_video_latent_free(&latent);
                h3_set_error(ctx, "cannot patchify visual condition latent");
                goto cleanup;
            }
            h3_video_latent_free(&latent);
            condition_offset += row_elements;
            if (progress.cancelled) goto cleanup;
        }
        if (condition_offset != condition_video_elements) {
            h3_set_error(ctx, "visual condition packing size mismatch");
            goto cleanup;
        }
        size_t vision_cursor = 0;
        for (size_t image = 0; image < visual_count; image++) {
            size_t reference_index = visual_reference_indices[image];
            if (!ref2va ||
                params->references[reference_index].kind == H3_REFERENCE_IMAGE) {
                if (!h3_vision_encode_bf16(
                        vision_path ? vision_path : text_path,
                        "h3_shaders.metal", condition_pixels[image],
                        1, condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail))) {
                    h3_set_error(ctx, "%s", detail);
                    goto cleanup;
                }
                if (h3_neutral_vision_probe(ref2va)) {
                    h3_vision_output *v = &vision_outputs[vision_cursor];
                    size_t bytes = v->tokens * H3_VISION_OUTPUT_WIDTH *
                                   sizeof(*v->merged);
                    memset(v->merged, 0, bytes);
                    for (unsigned j=0; j<H3_VISION_DEEPSTACKS; j++)
                        memset(v->deepstack[j], 0, bytes);
                    fprintf(stderr, "[h3-vision-diag] neutralized tower features for %zu rows; token positions and VAE anchor retained\n",
                            v->tokens);
                }
                if (ref2va)
                    presentations[reference_index].vision =
                        &vision_outputs[vision_cursor];
                vision_cursor++;
            } else {
                size_t blocks = presentations[reference_index].vision_count;
                presentations[reference_index].vision =
                    &vision_outputs[vision_cursor];
                size_t samples = ((size_t)condition_frames[image] + 11) / 12;
                for (size_t block = 0; block < blocks; block++) {
                    size_t first_sample = 2 * block;
                    size_t second_sample = first_sample + 1 < samples ?
                                           first_sample + 1 : first_sample;
                    int first = (int)(first_sample * 12);
                    int second = (int)(second_sample * 12);
                    float *pair = h3_extract_vision_pair(
                        condition_pixels[image], condition_frames[image],
                        condition_heights[image], condition_widths[image],
                        first, second);
                    if (!pair) {
                        h3_set_error(ctx,
                            "out of memory extracting Qwen video pair");
                        goto cleanup;
                    }
                    int ok = h3_vision_encode_bf16(
                        vision_path ? vision_path : text_path,
                        "h3_shaders.metal", pair, 2,
                        condition_heights[image], condition_widths[image],
                        h3_vision_progress_bridge, &progress,
                        &vision_outputs[vision_cursor], detail, sizeof(detail));
                    free(pair);
                    if (!ok) {
                        h3_set_error(ctx, "%s", detail);
                        goto cleanup;
                    }
                    vision_cursor++;
                    if (progress.cancelled) goto cleanup;
                }
            }
            free(condition_pixels[image]);
            condition_pixels[image] = NULL;
            if (progress.cancelled) goto cleanup;
        }
        if (vision_cursor != vision_output_count) {
            h3_set_error(ctx, "Qwen reference vision count mismatch");
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        int text_ok = ref2va ? h3_multimodal_encode_ref2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                presentations, params->reference_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail)) :
            h3_multimodal_encode_fl2va_bf16(
                tokenizer, text_path, "h3_shaders.metal", prompt,
                vision_outputs, visual_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail));
        if (!text_ok) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        for (size_t image = 0; image < vision_output_count; image++)
            h3_vision_output_free(&vision_outputs[image]);
    } else if (params->cond_file_path) {
        /* R17: replay external conditioning — the text encoder is never
         * opened on this path. */
        char cond_error[1024];
        if (!h3_cond_io_load(params->cond_file_path, text_path,
                             tokenizer_path, prompt, &cond_io, cond_error,
                             sizeof(cond_error))) {
            h3_set_error(ctx, "cond-file: %s", cond_error);
            goto cleanup;
        }
        cond_io_active = 1;
        text = cond_io.text;
        ids = NULL;
        token_count = text.tokens;
        fprintf(stderr, "h3: cond-file: text conditioning replayed from %s "
                        "(%zu tokens, width %zu); %s\n",
                params->cond_file_path, text.tokens, text.width,
                cond_io.identity_note);
        /* R10-iter: main.c allows explicit --frames/--seconds with
         * --cond-file because stored text conditioning is frame-count
         * independent.  Files that actually carry frame/audio conditioning
         * rows are gated here, once the file contents are known. */
        if (cond_io.conditioned && params->frames_explicit) {
            h3_set_error(ctx, "cond-file: this file carries frame/audio "
                              "conditioning rows; replaying them with an "
                              "explicit --frames/--seconds count is not "
                              "supported yet");
            goto cleanup;
        }
        h3_memlog("after cond-file load");
    } else {
        if (!h3_tokenizer_encode(tokenizer, prompt, 1, &ids, &token_count,
                                 detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        h3_progress_emit(&progress, "text encoder", 0, 50);
        if (!h3_text_encode_bf16(
                text_path, "h3_shaders.metal", ids, token_count,
                h3_text_progress_bridge, &progress, &text,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    /* A/B diagnostic: keep the live local TE, prompt layout and anchors,
       but lock the already-observed pre-refiner BF16 values for both arms. */
    const char *pika_text_fixture = getenv("H3_PIKA_TEXT_FIXTURE_BF16");
    if (pika_text_fixture && *pika_text_fixture) {
        const char *sampler_taps = getenv("H3_DUMP_SAMPLER_ONLY");
        if (ref2va || visual_count != 2 || !sampler_taps ||
            strcmp(sampler_taps, "1") || params->cond_file_path ||
            !text.values || !text.tags || !text.tokens || text.tokens > 512 ||
            text.width != H3_TEXT_HIDDEN_SIZE) {
            h3_set_error(ctx, "locked text fixture requires diagnostic dual-anchor FL2VA");
            goto cleanup;
        }
        const size_t count = text.tokens * text.width;
        FILE *source = fopen(pika_text_fixture, "rb");
        const int ok = source &&
            fread(text.values, sizeof(*text.values), count, source) == count &&
            fgetc(source) == EOF && !ferror(source);
        if (source) fclose(source);
        if (!ok) {
            h3_set_error(ctx, "locked BF16 text fixture has wrong size or cannot be read");
            goto cleanup;
        }
        for (size_t i = 0; i < count; i++) {
            if ((text.values[i] & 0x7f80u) == 0x7f80u) {
                h3_set_error(ctx, "locked BF16 text fixture is nonfinite");
                goto cleanup;
            }
        }
        fprintf(stderr, "[h3-pika-locked-text] tokens=%zu width=%zu bytes=%zu\n",
                text.tokens, text.width, count * sizeof(*text.values));
    }
    conditioned = visual_count != 0 || condition_audio_elements != 0 ||
                  replayed_conditions;
    if (params->unload_te_after_encode) {
        /* The text encoder's weights, Metal slots and tokenizer-side
         * scratch are released inside h3_text_encode_* /
         * h3_multimodal_encode_* before this point; log the measured
         * footprint so denoise/decode run with proof TE is gone. */
        uint64_t te_resident = h3_cond_io_resident_mib();
        if (cond_io_active)
            fprintf(stderr, "h3: TE lifecycle: text encoder never loaded "
                            "(--cond-file); resident now %llu MiB\n",
                    (unsigned long long)te_resident);
        else
            fprintf(stderr, "h3: TE lifecycle: text encoder weights "
                            "released with the encode call "
                            "(h3_text_encoder.c:812-816 cleanup); resident "
                            "now %llu MiB\n",
                    (unsigned long long)te_resident);
    }
    if (params->dump_cond_path) {
        char cond_error[1024];
        char cond_sha[65];
        size_t cond_bytes = 0, cond_tensors = 0;
        if (!h3_cond_io_dump(params->dump_cond_path, text_path,
                             tokenizer_path, prompt, NULL, ids,
                             ids ? token_count : 0, &text,
                             conditioned ? condition_video_rows : NULL,
                             conditioned ? condition_video_elements : 0,
                             conditioned ? condition_audio_rows : NULL,
                             conditioned ? condition_audio_elements : 0,
                             (visual_count != 0 || params->reference_count != 0)
                                 ? "span_marks(cond_text_tags)"
                                 : "valid_token_range[0,tokens)",
                             cond_sha, &cond_bytes, &cond_tensors,
                             cond_error, sizeof(cond_error))) {
            h3_set_error(ctx, "cond-dump: %s", cond_error);
            goto cleanup;
        }
        fprintf(stderr, "h3: cond-dump: %s: %zu tensors, %llu payload "
                        "bytes, SHA256 %s\n", params->dump_cond_path,
                cond_tensors, (unsigned long long)cond_bytes, cond_sha);
        if (params->dump_cond_only) {
            /* The dump is complete; do not load DiT or VAE merely to report
             * success. The common cleanup releases the mapped Q4 encoder. */
            result = calloc(1, sizeof(*result));
            if (!result)
                h3_set_error(ctx, "out of memory creating conditioning result");
            else
                result->seed = params->seed;
            goto cleanup;
        }
    }
    if (ctx->cache_enabled) {
        if (!h3_conditioning_cache_store(
                ctx, conditioning_key, &text,
                condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                layout_references, ref2va ? params->reference_count : 0,
                conditioned))
            fprintf(stderr, "h3: warning: could not retain conditioning cache\n");
        else
            fprintf(stderr, "h3: conditioning cache miss; stored exact BF16\n");
    }
    }
    }
    /* The text tensors and optional packed copies are owned by the
       conditioning result.  Neither the diffusion transformer nor the
       decoder needs either TE GGUF mapping.  In the explicit low-memory
       path, drop both readers before allocating the DiT. */
    if (params->unload_te_after_encode && g_h3_te_gguf_binding) {
        const uint64_t before = h3_cond_io_resident_mib();
        h3_weights_set_te_gguf_fallback(NULL);
        h3_te_gguf_detach();
        h3_dit_gguf_free(g_h3_te_gguf_binding);
        g_h3_te_gguf_binding = NULL;
        fprintf(stderr, "h3: TE Q4 mappings dropped before DiT; resident "
                        "%llu -> %llu MiB\n",
                (unsigned long long)before,
                (unsigned long long)h3_cond_io_resident_mib());
    }
    if (conditioned && !h3_augment_conditions(
            params, ref2va, render_width, render_height, layout_references,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements)) {
        h3_set_error(ctx, "cannot apply seeded condition augmentation");
        goto cleanup;
    }
    if (progress.cancelled) goto cleanup;

    h3_layout_spec spec = {(int)text.tokens, temporal.video_t, latent_h,
                           latent_w, temporal.audio_t, temporal.frame_count,
                           keyframes, keyframe_count,
                           layout_references,
                           ref2va ? params->reference_count : 0};
    if (!h3_layout_build(&spec, &layout, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_sigma_schedule sigmas;
    if (!h3_serving_schedule_build(params->steps, &sigmas)) {
        h3_set_error(ctx, "cannot construct the requested sigma schedule");
        goto cleanup;
    }
    /* MI-02 audit: print the exact sigma table the sampler will consume so
     * recipes (knots/shift/CSV overrides) can be verified against a run log. */
    fprintf(stderr, "h3: sigma schedule steps=%d video_shift=%.1f audio_shift=%.1f csv=%s\n",
            sigmas.steps, (double)H3_VIDEO_SIGMA_SHIFT, (double)H3_AUDIO_SIGMA_SHIFT,
            (getenv("H3_SIGMA_VIDEO_CSV") && *getenv("H3_SIGMA_VIDEO_CSV")) ? "on" : "off");
    for (int sigma_row = 0; sigma_row <= sigmas.steps; sigma_row++)
        fprintf(stderr, "h3:   sigma[%d] video=%.9g audio=%.9g\n",
                sigma_row, sigmas.video[sigma_row], sigmas.audio[sigma_row]);
    float spatial_rope_scale = !params->use_reference_rope &&
        render_width == 256 && render_height == 256 ? 0.5f : 1.0f;
    if (ctx->cache_enabled && ctx->dit && ctx->dit_key &&
        !strcmp(ctx->dit_key, prepared_key)) {
        dit = ctx->dit;
        dit_is_cached = 1;
        if (!h3_dit_reset_run(
                dit, condition_video_rows, condition_video_elements,
                condition_audio_rows, condition_audio_elements,
                detail, sizeof(detail))) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        fprintf(stderr, "h3: prepared DiT cache hit\n");
    } else if (conditioned) {
        dit = h3_dit_load_conditioned(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            condition_video_rows, condition_video_elements,
            condition_audio_rows, condition_audio_elements,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    } else {
        dit = h3_dit_load_t2va(
            dit_path, "h3_shaders.metal", &text, &layout, &sigmas,
            (unsigned)params->dit_layers, (unsigned)params->core_reuse,
            params->token_reduction,
            params->ssd_streaming,
            spatial_rope_scale,
            params->use_slower_bf16_mlp,
            params->use_slower_bf16_qkv,
            params->use_slower_bf16_attention_output,
            params->use_slower_row_major_attention_output,
            params->use_slower_unfused_int8_inputs,
            params->use_slower_unfused_qkv_rope,
            params->use_slower_scalar_qkv_rms,
            params->use_slower_uncached_int8_scales,
            params->use_slower_dynamic_fc1_k,
            params->use_slower_grouped_quantizer,
            params->use_int8_row_fc2,
            h3_dit_progress_bridge, &progress, detail, sizeof(detail));
    }
    if (!dit) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_memlog("after DiT load");
    if (ctx->cache_enabled && !dit_is_cached) {
        char *key_copy = strdup(prepared_key);
        if (!key_copy) {
            fprintf(stderr, "h3: warning: could not retain prepared DiT key\n");
        } else {
            ctx->dit = dit;
            ctx->dit_key = key_copy;
            dit_is_cached = 1;
            fprintf(stderr, "h3: prepared DiT cache miss; model retained\n");
        }
    }
    h3_text_embedding_free(&text);
    free(condition_video_rows);
    condition_video_rows = NULL;
    free(condition_audio_rows);
    condition_audio_rows = NULL;
    if (progress.cancelled) goto cleanup;
    if (params->preview_denoise) {
        h3_progress_emit(&progress, "preview VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_preview_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "preview VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        live_preview.progress = &progress;
        live_preview.decoder = preview_decoder;
        live_preview.latent_t = temporal.video_t;
        live_preview.latent_h = latent_h;
        live_preview.latent_w = latent_w;
        live_preview.output_frames = temporal.frame_count;
        live_preview.output_width = params->width;
        live_preview.output_height = params->height;
        if (progress.cancelled) goto cleanup;
    }
    size_t video_count = h3_dit_video_elements(dit);
    size_t audio_count = h3_dit_audio_elements(dit);
    video = malloc(video_count * sizeof(*video));
    audio = malloc(audio_count * sizeof(*audio));
    if (!video || !audio) {
        h3_set_error(ctx, "out of memory allocating joint H3 noise");
        goto cleanup;
    }
    /* The released server initializes each modality from a separate generator
     * carrying the same requested seed. */
    h3_rng video_rng, audio_rng, pika_rng;
    h3_rng_seed(&video_rng, params->seed);
    h3_rng_seed(&audio_rng, params->seed);
    const int pika_ordered = h3_pika_rng_order(ref2va);
    if (pika_ordered) h3_rng_seed(&pika_rng, params->seed + UINT64_C(1));
    /* R02 input-alignment hooks (env-guarded, default off):
     * H3_INIT_VIDEO_BIN = raw f32 [C*T*H*W] replacing video noise init;
     * H3_ZERO_AUDIO = audio latent starts zero (match sd-cli silent run). */
    const char *init_video_bin = getenv("H3_INIT_VIDEO_BIN");
    if (init_video_bin && *init_video_bin) {
        FILE *init_file = fopen(init_video_bin, "rb");
        if (!init_file ||
            fread(video, sizeof(*video), video_count, init_file) != video_count) {
            if (init_file) fclose(init_file);
            h3_set_error(ctx, "cannot load H3_INIT_VIDEO_BIN %s "
                              "(want %zu f32 elements)", init_video_bin,
                              video_count);
            goto cleanup;
        }
        fclose(init_file);
    } else {
        h3_rng_fill_normal(&video_rng, video, video_count);
    }
    const char *init_audio_bin = getenv("H3_PIKA_TEACHER_AUDIO_F32");
    if (init_audio_bin && *init_audio_bin) {
        const char *teacher = getenv("H3_PIKA_TEACHER_LAST_STEP");
        if (!teacher || strcmp(teacher, "1") || ref2va || !pika_ordered) {
            h3_set_error(ctx, "teacher audio requires FL2VA diagnostic mode");
            goto cleanup;
        }
        FILE *file = fopen(init_audio_bin, "rb");
        int ok = file && fread(audio, sizeof(*audio), audio_count, file) == audio_count
                      && fgetc(file) == EOF && !ferror(file);
        if (file) fclose(file);
        if (!ok) {h3_set_error(ctx, "teacher audio buffer size mismatch"); goto cleanup;}
        for (size_t j = 0; j < audio_count; j++)
            if (!isfinite(audio[j])) {h3_set_error(ctx, "teacher audio is nonfinite"); goto cleanup;}
    } else if (getenv("H3_ZERO_AUDIO") && *getenv("H3_ZERO_AUDIO"))
        memset(audio, 0, audio_count * sizeof(*audio));
    else
        h3_rng_fill_normal(pika_ordered ? &video_rng : &audio_rng,
                           audio, audio_count);
    if (pika_ordered) {
        /* Native RNG streams are not Torch bit-compatible. Compare the live
           prefixes against the old (same stream reset per modality) property. */
        size_t n = video_count < audio_count ? video_count : audio_count;
        if (n > 8192) n = 8192;
        size_t equal = 0;
        double vv = 0, aa = 0, va = 0;
        for (size_t i = 0; i < n; i++) {
            const double v = video[i], a = audio[i];
            equal += v == a; vv += v*v; aa += a*a; va += v*a;
        }
        fprintf(stderr, "[h3-pika-rng-order] joint_seed=%llu renoise_seed=%llu "
                "augmentation_seed=%llu init_overlap=%zu/%zu cosine=%.8g\n",
                (unsigned long long)params->seed,
                (unsigned long long)(params->seed + UINT64_C(1)),
                (unsigned long long)(params->seed + UINT64_C(7919)),
                equal, n, vv > 0.0 && aa > 0.0 ? va/sqrt(vv*aa) : 0.0);
    }
    h3_memlog("denoise begin");
    const char *pika_renoise = getenv("H3_PIKA_RENOISE");
    const int renoise = pika_renoise && !strcmp(pika_renoise, "1");
    if (!h3_dit_denoise_flow_preview(
            dit, video, audio, params->denoise_reuse,
            h3_dit_progress_bridge, &progress,
            preview_decoder ? h3_deliver_denoise_preview : NULL,
            preview_decoder ? &live_preview : NULL,
            renoise ? (pika_ordered ? &pika_rng : &video_rng) : NULL,
            renoise ? (pika_ordered ? &pika_rng : &audio_rng) : NULL,
            detail, sizeof(detail))) {
        if (!live_preview.failed) h3_set_error(ctx, "%s", detail);
        if (dit_is_cached) {
            ctx->dit = NULL;
            free(ctx->dit_key);
            ctx->dit_key = NULL;
            dit_is_cached = 0;
        }
        goto cleanup;
    }
    h3_memlog("after denoise");
    if (!dit_is_cached) h3_dit_free(dit);
    dit = NULL;
    if (progress.cancelled) goto cleanup;
    h3_memlog("free DiT after denoise");
    h3_progress_emit(&progress, "audio VAE", 0, 7);
    if (!h3_audio_vae_decode(audio_vae_path, "h3_shaders.metal", audio,
                             temporal.audio_t, h3_audio_vae_progress_bridge,
                             &progress, &waveform, detail, sizeof(detail))) {
        h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    free(audio);
    audio = NULL;
    h3_memlog("after audio VAE decode");
    if (progress.cancelled) goto cleanup;
    const char *stream_rgb = getenv("H3_STREAM_RGB");
    int want_stream_rgb = stream_rgb && !strcmp(stream_rgb, "1") &&
                          params->output_path && *params->output_path &&
                          !params->on_frame;
    /* Standalone CLI does not enable the resident cache. Load the decoder
     * here, not before denoise, to keep it out of the packed DiT peak. */
    if (!preview_decoder && (ctx->cache_enabled || want_stream_rgb)) {
        h3_progress_emit(&progress, "video VAE load", 0, 36);
        preview_decoder = h3_acquire_video_decoder(
            ctx, decoder_key, vae_path, latent_h, latent_w,
            h3_vae_progress_bridge, &progress,
            &decoder_is_cached, detail, sizeof(detail));
        if (preview_decoder && ctx->video_decoder == preview_decoder)
            h3_progress_emit(&progress, "video VAE load", 36, 36);
        if (!preview_decoder) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
    }
    int output_width = 0, output_height = 0;
    int streamed = 0;
    if (want_stream_rgb) {
        av_sink.source_w = latent_w * H3_VAE_SPATIAL_RATIO;
        av_sink.source_h = latent_h * H3_VAE_SPATIAL_RATIO;
        av_sink.scale = av_sink.source_w != params->width ||
                        av_sink.source_h != params->height;
        av_sink.out_w = av_sink.scale ? params->width : av_sink.source_w;
        av_sink.out_h = av_sink.scale ? params->height : av_sink.source_h;
        av_sink.frames_total = ((temporal.video_t - 2) / 5) * 17 + 5;
        av_sink.progress = &progress;
        av_sink.pipe = h3_ffmpeg_av_pipe_open(
            params->output_path, av_sink.out_w, av_sink.out_h, H3_FPS,
            (unsigned long long)av_sink.frames_total, waveform.pcm,
            waveform.samples, waveform.channels, waveform.sample_rate,
            detail, sizeof(detail));
        if (!av_sink.pipe) {
            h3_set_error(ctx, "%s", detail);
            goto cleanup;
        }
        streamed = 1;
        fprintf(stderr, "h3: streaming RGB directly to MP4 (%d frames)\n",
                av_sink.frames_total);
    }
    h3_memlog("video VAE begin");
    int video_ok = streamed ?
        h3_video_vae_decoder_decode_stream(
            preview_decoder, video, temporal.video_t, h3_av_sink_call,
            &av_sink, detail, sizeof(detail)) :
        preview_decoder ?
        h3_video_vae_decoder_decode(
            preview_decoder, video, temporal.video_t, &frames,
            detail, sizeof(detail)) :
        h3_video_vae_decode(
            vae_path, "h3_shaders.metal", video,
            temporal.video_t, latent_h, latent_w,
            h3_vae_progress_bridge, &progress, &frames,
            detail, sizeof(detail));
    if (!video_ok) {
        if (streamed && av_sink.detail[0])
            h3_set_error(ctx, "%s: %s", detail, av_sink.detail);
        else if (streamed && av_sink.error)
            h3_set_error(ctx, "%s (errno %d)", detail, av_sink.error);
        else
            h3_set_error(ctx, "%s", detail);
        goto cleanup;
    }
    h3_memlog("after video decode");
    free(video);
    video = NULL;
    if (progress.cancelled) goto cleanup;
    if (streamed) {
        h3_progress_emit(&progress, "FFmpeg", av_sink.frames_done,
                         av_sink.frames_total);
        int close_ok = h3_ffmpeg_av_pipe_close(av_sink.pipe, detail,
                                               sizeof(detail));
        av_sink.pipe = NULL;
        if (av_sink.error || !close_ok) {
            h3_set_error(ctx, "%s",
                         av_sink.detail[0] ? av_sink.detail :
                         (detail[0] ? detail :
                          "cannot finalize streamed video"));
            goto cleanup;
        }
        if (av_sink.frames_done != av_sink.frames_total) {
            h3_set_error(ctx, "streamed %d of %d expected video frames",
                         av_sink.frames_done, av_sink.frames_total);
            goto cleanup;
        }
        fprintf(stderr, "h3: streamed RGB24 window peak %zu bytes\n",
                av_sink.window_capacity);
        frames.frames = av_sink.frames_done;
        output_width = av_sink.out_w;
        output_height = av_sink.out_h;
    } else {
        size_t rgb_count = (size_t)frames.frames * (size_t)frames.height *
                           (size_t)frames.width * 3;
        rgb8 = h3_rgb_f32_to_u8(frames.rgb, rgb_count);
        if (!rgb8) {
            h3_set_error(ctx, "out of memory converting generated RGB frames");
            goto cleanup;
        }
        output_width = frames.width;
        output_height = frames.height;
        if (output_width != params->width || output_height != params->height) {
            uint8_t *resized = NULL;
            if (!h3_resize_rgb24_high_quality(
                    rgb8, frames.frames, output_width, output_height,
                    params->width, params->height, &resized)) {
                h3_set_error(ctx, "cannot resize generated RGB frames");
                goto cleanup;
            }
            free(rgb8);
            rgb8 = resized;
            output_width = params->width;
            output_height = params->height;
        }
        if (params->on_frame) {
            size_t frame_bytes =
                (size_t)output_width * (size_t)output_height * 3;
            for (int index = 0; index < frames.frames; index++) {
                h3_frame frame = {output_width, output_height,
                                  output_width * 3,
                                  rgb8 + (size_t)index * frame_bytes,
                                  index, frames.frames, -1, 0};
                if (params->on_frame(&frame, params->callback_opaque)) {
                    h3_set_error(ctx,
                                 "generation cancelled while delivering frame %d",
                                 index);
                    goto cleanup;
                }
            }
        }
        if (params->output_path && *params->output_path) {
            h3_progress_emit(&progress, "FFmpeg", 0, frames.frames);
            if (!h3_ffmpeg_write_av_rgb24_f32(
                    params->output_path, rgb8, frames.frames, output_width,
                    output_height, H3_FPS, waveform.pcm, waveform.samples,
                    waveform.channels, waveform.sample_rate,
                    detail, sizeof(detail))) {
                h3_set_error(ctx, "%s", detail);
                goto cleanup;
            }
            h3_progress_emit(&progress, "FFmpeg", frames.frames,
                             frames.frames);
        }
    }
    result = calloc(1, sizeof(*result));
    if (!result) {
        h3_set_error(ctx, "out of memory creating generation result");
        goto cleanup;
    }
    result->width = output_width;
    result->height = output_height;
    result->frames = frames.frames;
    result->fps = H3_FPS;
    result->sample_rate = waveform.sample_rate;
    result->seed = params->seed;

cleanup:
    if (av_sink.pipe) {
        h3_ffmpeg_av_pipe_abort(av_sink.pipe);
        av_sink.pipe = NULL;
    }
    free(av_sink.window);
    free(conditioning_key);
    free(prepared_key);
    free(decoder_key);
    h3_te_gguf_detach();   /* R06-loader: close the mmap TE binding */
    h3_weights_set_te_gguf_fallback(NULL);
    if (g_h3_te_gguf_binding) {
        h3_dit_gguf_free(g_h3_te_gguf_binding);
        g_h3_te_gguf_binding = NULL;
    }
    free(tokenizer_path); free(text_path); free(vision_path);
    free(dit_path); free(vae_path);
    free(audio_vae_path);
    h3_tokenizer_free(tokenizer);
    h3_tokenizer_ids_free(ids);
    for (size_t image = 0; image < visual_capacity; image++) {
        if (condition_pixels) free(condition_pixels[image]);
    }
    for (size_t image = 0; image < vision_output_count; image++)
        if (vision_outputs) h3_vision_output_free(&vision_outputs[image]);
    for (size_t index = 0; index < params->reference_count; index++)
        if (presentation_timestamps) free(presentation_timestamps[index]);
    free(condition_pixels);
    free(condition_widths);
    free(condition_heights);
    free(condition_frames);
    free(visual_reference_indices);
    free(reference_visual_indices);
    free(vision_outputs);
    free(presentations);
    free(presentation_timestamps);
    free(layout_references);
    free(condition_video_rows);
    free(condition_audio_rows);
    h3_text_embedding_free(&text);
    h3_layout_free(&layout);
    if (!dit_is_cached) h3_dit_free(dit);
    if (!decoder_is_cached) h3_video_vae_decoder_free(preview_decoder);
    free(video); free(audio); free(rgb8);
    h3_video_frames_free(&frames);
    h3_audio_waveform_free(&waveform);
    return result;
}

void h3_result_free(h3_result *result) {
    free(result);
}
