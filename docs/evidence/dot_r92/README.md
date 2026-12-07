# R92 — documented Pika 480×480 square spatial bucket

[Official Pika Flex documentation hosted by Hugging Face](https://huggingface.co/docs/diffusers/main/en/api/pipelines/pika_h3_flex#generation)
lists 480×480 as a native square generation bucket. Earlier 256×256
pilots were intentionally below it. This replay changes the spatial
size only to 480×480, keeps 1:1 aspect, the source-space input crop,
real same IQ1_S GGUF, Q4 text encoder, FL2VA LoRA, initial seed and
six-step scheduler. It retains 22 frames to limit resources; this is
not a claim of the official minimum temporal duration.

    bash docs/evidence/dot_r92/replay.sh
    bash docs/evidence/dot_r92/collect.sh

The existing sampler analyzer continues to inspect the aligned
first latent slice before VAE decoding. Guard policies are unchanged,
including blocking when the protected service is unready or another
renderer is present.

## Result

Complete native 480×480 H.264/AAC, 22 decodable 24 fps frames,
255.86 s, 28.54 GB RSS and 10.59 GB physical footprint. Independent
compact CPU oracle: all 2,304 final BF16 values exact, raw relative L2
≤1.11e-7. The 21,600-element reference and final aligned/shifted
x0 cosines (−0.141/−0.146) again show no clean anchor acquisition
before decoding. All five actual video panels (0/5/11/16/21) are mosaic
noise without the pilot or coherent movement. **Visual FAIL.** Spatial
bucket conformance alone is insufficient. No additional model used;
read-only Strata health and swap unchanged.
