# R111: separate native packed GPU execution from host overhead

The h3 Metal profile did not include the separate synchronous IQ1_S
GGUF queue. With H3_PACKED_STAGE_TIMING=1, each actual block-0 projection
tile measures host drain, packing, native matmul wall, command setup,
queue/wait wall, MTLCommandBuffer device timestamps, and postprocessing.
When a device timestamp is absent it is explicitly invalid rather than
represented as a measured zero. Native dispatch and numerical operations
are unchanged. Ordinary runs do not emit these samples.

    bash docs/evidence/dot_r111/replay.sh 192
    bash docs/evidence/dot_r111/replay.sh 384
    bash docs/evidence/dot_r111/replay.sh dual480
    python3 docs/evidence/dot_r111/summarize.py .local-r111-block-{192,384} .local-r111-smoke-dual480

Both target diagnostics actually execute real block 0 with all
39,781 rows (1344x768, 124 frames; single-anchor layout only) and then
intentionally stop before block 1. 192 vs 384 rows changes packed
projection and FFN tiles, not the 192-row exact attention tile. This
is one observed run per arm, not an independent performance benchmark.
The independent processes are not intended to be bit-identical.

| Actual block 0 | 192 rows | 384 rows |
|---|---:|---:|
| Packed dispatches | 832 | 416 |
| Region wall | 15.755 s | 15.623 s |
| Packed matmul wall | 10.354 s | 10.202 s |
| Of that, device time | 9.999 s | 10.010 s |
| Host input packing | 0.328 s | 0.343 s |
| Postprocessing including adapter | 3.638 s | 3.703 s |
| DiT peak measured | 5.703 GiB | 5.719 GiB |

Counts and row coverage are checked per projection by the summarizer.
The change cuts dispatch count by half but scarcely improves wall time:
approximately 10 seconds of the real block on the GPU are spent in
packed matrix products, not command creation or host-side conversion.
Do not promote a 384-row configuration as a speed fix. The next specific
comparison is the existing packed IQ1_S GGML Metal matmul path measuring
the same weights and activations, rather than another LoRA caching tweak.

The separate visual smoke run uses the documented 480×480 square bucket,
both endpoints (same unchanged input still), 22 frames (short temporal
diagnostic), six actual native steps and the original 192-row route.
Logged 2,612 rows: 1,575 video, 74 audio, 513 text and 450 anchor.
The true H.264/AAC MP4 decodes 22 frames at 24 fps. Opened actual frames
0/5/11/16/21: chromatic fragments persist through the clip, with no
recognizable pilot or coherent movement. **Visual FAIL** even with
the tested square bucket and both endpoints. Not extrapolated to the
124-frame goal. Guarded resource records and media SHA below. The
read-only Strata health response and swap were unchanged in all three
runs. Existing IQ1_S/Q4 TE, no Q4_K DiT use.
