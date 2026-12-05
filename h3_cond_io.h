#ifndef H3_COND_IO_H
#define H3_COND_IO_H

#include "h3_text_encoder.h"

#include <stddef.h>
#include <stdint.h>

/* h3.c R17: self-describing external conditioning file ("H3C1" format).

   The file is the wire format for running the DiT/VAE side of the engine
   without ever loading the 62 GB Qwen3-VL text encoder: --dump-cond exports
   the exact BF16 conditioning a reference run computed, --cond-file replays
   it.  The header carries enough model identity (TE weight manifest SHA256,
   tokenizer SHA256, prompt text, tokenizer id) that a remote TE service can
   prove which model+prompt produced the tensors, and the consumer refuses
   (fails closed) on any integrity or identity mismatch.

   Little-endian layout.  All integers little-endian.  Every string field's
   u32 length INCLUDES its terminating NUL, stored on disk (shared
   distributed-TE convention: string fields are NUL-terminated in place).

     magic "H3C1" | u32 version(=2) | u32 n_meta_kv
     n_meta_kv * { u32 key_len, key utf8, u32 val_len, val utf8 }
       required keys: engine, format_note, prompt, negative_prompt,
         tokenizer_id, tokenizer_sha256, tokenizer_sha256_source,
         te_model_sha256, te_manifest, mask, conditioned
     u32 n_tensors
     n_tensors * { u32 name_len, name, u32 dtype_tag, u32 n_dims,
                   u64 dims[n_dims], u32 tap_len, tap utf8, u64 nbytes }
       dtype_tag: 1=bf16(u16 raw) 2=f32 3=u8 4=u32
       tensor names: cond_text_values bf16 [width tokens]  (tap:
         te.final_language_hidden), cond_text_tags u8 [tokens]
         (tap: tokenizer.span_marks), cond_video_rows f32 [elements]
         (tap: video_vae.encoder.patchify96), cond_audio_rows f32
         [elements] (tap: audio_vae.encoder.latents), cond_token_ids u32
         [count] (tap: tokenizer.encode; audit copy, not consumed by DiT)
     payload (tensor bytes in table order, rows-major, no padding)
     u8 integrity_flag(=0x01) | 32-byte SHA256 over the payload only

   te_manifest is "name\tsize_bytes\tsha256hex\n" lines (sorted, every
   regular file in the TE directory except h3_shaders.metal);
   te_model_sha256 is SHA256 of that manifest text. */

typedef struct {
    /* Moved into the caller's generation path: values/tags are malloc'd
     * and released with h3_text_embedding_free(); the row buffers with
     * free() exactly like the engine's own condition rows. */
    h3_text_embedding text;
    float *video_rows;
    size_t video_elements;
    float *audio_rows;
    size_t audio_elements;
    int conditioned;              /* rows present in the file */
    size_t token_id_count;        /* audit copy; not materialized */
    char identity_note[192];      /* verified / trust-mode wording */
} h3_cond_io_result;

/* Export the finished conditioning.  te_dir is the text-encoder directory
 * (used to compute the weight-manifest identity); tokenizer_json the
 * tokenizer.json path (vocab/merges identity).  token_ids may be NULL.
 * Reports the payload SHA256 (65-char hex), total file bytes and tensor
 * count.  Writes atomically (tmp file + rename). */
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
                    char *error, size_t error_size);

/* Read + verify one H3C1 file.  Fails closed on: bad magic/version, missing
 * required meta key, unknown/duplicate tensor name, size inconsistency,
 * payload SHA256 mismatch, integrity flag off, prompt mismatch against
 * expected_prompt, or tokenizer/TE-manifest identity mismatch whenever the
 * local te_dir/tokenizer files exist to recompute them (H3_R17_IDENTITY=off
 * skips only the 62 GB TE re-hash, logging a trust-mode note). */
int h3_cond_io_load(const char *path, const char *te_dir,
                    const char *tokenizer_json,
                    const char *expected_prompt,
                    h3_cond_io_result *out,
                    char *error, size_t error_size);

/* Current process resident footprint (mach phys_footprint) in MiB. */
size_t h3_cond_io_resident_mib(void);

#endif
