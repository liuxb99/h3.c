# R101 — Standalone CLI reaches the existing bounded RGB mux

Before this patch `H3_STREAM_RGB` was effectively unavailable to a normal
one-shot CLI request: the only way to acquire a VAE decoder in this path was
to retain it in the cache or request live previews. Now `H3_STREAM_RGB=1`
opens a noncached decoder after the DiT release and audio decode, only when
there is a file output and no per-frame callback. Unset and `0` preserve the
buffered CLI path; live previews/callbacks retain their existing delivery
path. FFmpeg receives up to 17 quantized frames per write, with a final
5-frame tail; the output result checks the expected frame count.

No change to the checkpoint, Pika recipe, denoiser, or Strata 8080. Both
runs use the prior IQ1_S FL2VA + TE Q4 recipe in the guarded script (seed
20261207, one existing first frame, 256×256, 22 frames, six steps). This
test does not repeat the separately authorized R100 Q4_K case.

```sh
bash docs/evidence/dot_r101/replay.sh "$PWD/.local-r101-replay"
python3 docs/evidence/dot_r101/compare.py .local-r101-replay
make -j2 h3_stream_video_vae_test
t="$PWD/h3_stream_video_vae_test"
mkdir -p .local-r101-replay/mux/scratch
(cd .local-r101-replay/mux && "$t" unused mux)
```

The pair shows frames 0, 5, 11, 16, 21; streaming above buffered.
Both contain chromatic mosaic noise, not the requested pilot, and do
not show testable scene continuity (**visual FAIL**). This is a delivery
buffer fix, not a synthesis-quality improvement. See `results.json`
for the actual MP4/decoded stream hashes, timing, RSS and health; see
`mux.txt` for byte-for-byte synthetic inputs at the mux boundary.
The stream logged a 3,342,336-byte RGB24 window instead of the
4,325,376-byte complete RGB24 clip and does not allocate the separate
17,301,504-byte full FP32 result. The decoder still needs its FP32
window and overlap, and the matched smoke does not establish reduced
whole-process peak memory or passing 1344×768×124 operation.

Exact same CLI build and inputs; 89.05 s streamed, 89.18 s buffered.
Peak RSS 28.12 GB versus 28.07 GB. Process footprint 10.70 GB versus
8.70 GB in these two runs; no overall memory or speed improvement is
established. The world-state swap counter increased 8 MiB on the
streamed run and was unchanged on the buffered run; the Strata health
response was byte-identical in both. The output clips are not
bit-identical (RGB MAE 2.51/255; PCM hashes also differ). They were
independently synthesized, and their final pre-decode latents already
differ in the sampled audit. The synthetic-input mux test is pixel- and
sample-exact; the real CLI trial proves file generation with both
streams but does not assert a bit-exact full decoder A/B.
