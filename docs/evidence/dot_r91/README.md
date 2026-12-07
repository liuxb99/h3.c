# R91 — FL2VA reference geometry: crop before resize

[Diffusers' original Pika integration documentation](https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/pika_h3_flex.md)
specifies cropping a keyframe at source resolution to the generation
aspect ratio before resizing. In the existing Mac C path, the initial
frame was unconditionally stretched to the target rectangle (last-frame
cover also scaled before cropping). With the actual 896×1152 portrait
source and a square pilot, this changes geometry before the VAE.

Opt-in H3_FL2VA_CENTER_CROP=1 computes a source-space centered crop with
tie-to-even integer rounding, applies exact RGB crop and then native
Lanczos FFmpeg resize. The conditioning cache receives a distinct key.
No model, adapter, seed, schedule, Ref2VA behavior or default conversion is
changed. This aligns the geometric policy; the filter is not declared
bit-identical to the complete upstream image pipeline.

    bash docs/evidence/dot_r91/replay.sh
    bash docs/evidence/dot_r89/collect.sh .local-r91-pika-center-crop
    clang -std=c11 -O2 -I. docs/evidence/dot_r91/crop_fixture.c h3_ffmpeg.o -lm -o .local-r91-pika-center-crop/crop-fixture
    .local-r91-pika-center-crop/crop-fixture .local-r91-pika-center-crop/crop-fixture.ppm

Fixtures test three exact crops including horizontal/vertical odd-offset
half-ties. The pilot also tests the real stage before model generation,
the existing independent CPU projection oracle, and actual MP4 output.

## Measured

Actual source crop 896×896 at (0,128); 324 channel values across three
independent fixtures agree with computed crop within 2.99e-8. Real
256²×22 H.264/AAC took 89.98 s; peak RSS 28.09 GB, physical footprint
8.65 GB; 2,304 live BF16 samples matched the independent compact CPU
oracle. Final reference cosine remains −0.0416 (spatially shifted
control −0.0489), no convincing aligned structure. This is a different
condition from the historical stretched reference, so changes in its
cosine are not a controlled quality metric. All five panels still show
color noise, **visual FAIL**. All local weights unchanged, and the
read-only Strata health and swap captures are byte-identical.
