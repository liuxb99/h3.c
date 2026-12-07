# R68: single-matrix BF16 adapter conversion A/B on Mac Studio

Status: rejected as default. A bounded 48 MiB per-call FP32 conversion of one
LoRA B matrix reduces repeated conversion within its token tiles but does not
show an end-to-end gain. No base weight is widened. The implementation is saved
as a patch for reproduction, not enabled or merged into the runtime.

Same original packed IQ1_S FL2VA, prompt, conditioning, Pika six-step adapter,
896x1152 source canvas, 448x256 x22 at 24 FPS; R64 baseline, R68 experimental.
All 1208 adapter calls used preconversion in R68 (zero in R64). Measured once
per configuration, under ordinary machine load:

| Variant | Wall sec | Adapter trace sec | Physical peak bytes | Max RSS bytes |
|---|---:|---:|---:|---:|
| R64 tile conversion | 401.73 | 106.09990 | 10617997432 | 24220991488 |
| R68 one B conversion | 424.13 | 101.42960 | 10382068192 | 24305106944 |

Both H264/AAC MP4 files SHA256
f702f26916e3bd8cd5767b1311703db148bcf3124ed407f74c765c25a4f37257.
Decoded video framemd5 matches across all 22 frames. Conditioning SHA256
f8c3d3b880cd6918e8a2440266db1e896e5d8d8f91247a517f49b01d6ff0f55b
and prompt SHA256
6c467385a06ca86051e1881b5e9de668fd6c413402a4a1ab0288d23ee41cd8cf
matched. Mac Strata health response was byte-identical before/after.
Viewed actual first, middle and last frames: colored noise with no coherent
recognizable subject, not a visual pass. No playback stability or production
resolution claimed. Reproduce from worktree root: apply the preserved patch with
git apply, then run replay.sh in an unused experiment directory; its original
input paths and existing-file guards are intentional.
