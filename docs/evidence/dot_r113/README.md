# R113: wire the packed alternative into actual FL2VA generation

Build a separate binary from the exact same native CLI/object list,
with an opt-in GGML Metal projection path using the already-present
pinned static libraries. The default h3 binary has no new link dependency
or runtime behavior. Even the experimental binary needs H3_GGUF_GGML_MM=1.
Only IQ1_S products of 32–512 tokens can enter this lane. Smaller tails
still use the existing packed IQ1_S kernel, not expanded base weights.

Four transient per-context LRU slots retain packed tensors and a bounded
F32 activation/result graph each. A shorter last tile is zero-padded
within the existing capacity and only its active results returned.
No model weights are changed. The native conditioner, exact tiled
attention, LoRA, both residual paths, sampler and VAE still run as usual.
The new route precedes the native adapter arithmetic and emits the F32
base product through the existing scratch interface.

    bash docs/evidence/dot_r113/build.sh
    bash docs/evidence/dot_r113/replay.sh block
    bash docs/evidence/dot_r113/replay.sh smoke
    bash docs/evidence/dot_r113/replay.sh ab

The actual 39,781-row single-endpoint target first-block (1344×768,
124 frames, not an entire step) took 7.045 s vs 15.755 s on R111's
192-row legacy route, about 2.24× for this profiled region. Whole
probe 23.69 s, 23,680,958,464 B RSS, 9,078,760,352 B footprint.
880 packed calls used the alternative; 12 graph allocations/misses,
including pre-block refiner. Separate device timestamps are not
available through this wrapper; don't infer device time from the
new graph wall. Independent R111/R113 runs are not bit-exact or a
formal repeated performance benchmark.

On exactly shared live F32 inputs, separately rerouted first 192-token
tiles across all four block-0 projections checked 11,698,176 values.
Relative L2 was 0.01338%, 0.01458%, 0.01813%, 0.01777%; maximum absolute
errors 0.00795, 0.02295, 0.00944, 0.46985 respectively. The diagnostic
replays the old packed kernel, restores the candidate output, and excludes
these extra calls from the uninstrumented runtime claim. It checks only
four first tiles, not all residuals or whole-trajectory parity.

The actual 256×256×22 dual-endpoint FL2VA H.264/AAC MP4 completed
six native denoising steps (6,008 alternative projections) in 54.59 s
(end-to-end; 42.953 s DiT). The prior same-size R109 dual endpoint was
105.45 s, a one-run comparison. Peak process RSS 30,063,034,368 B and
footprint 10,708,900,040 B; not a global memory reduction. The MP4 SHA is
7637ac1a8a185ee83d1b4434b0b72cd38c170cddce48804d4e871bfb933bc5b1.
Frames 0/5/11/16/21 are all chromatic noise without the pilot or coherent
motion. **Visual FAIL.** Do not enable by default or claim a 124-frame
video. Strata 8080 health and swap unchanged across all three runs. No
Q4_K comparison, no weight download, no dense base resident.
