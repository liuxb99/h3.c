# R116: documented square bucket and full duration in one native run

R111 tested 480² with 22 frames; R115 tested 124 frames below that
square bucket. This combines 480×480 and the full 124-frame temporal
extent with both endpoints and six real Pika steps, while remaining
below the requested 1344×768 canvas. It uses the exact same R114
experimental mapped IQ1_S binary, existing Q4 text encoder and media
encoders, same pilot reference at both endpoints, batch-one execution,
and 192-row bounded attention/FFN staging. No new weight or recipe.

    bash docs/evidence/dot_r114/build.sh
    bash docs/evidence/dot_r116/replay.sh
    python3 docs/evidence/dot_r116/verify_frames.py .local-r116-smoke-mapped480-124 "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"

Actual packed layout: 9,702 rows (8,325 video, 414 audio, 513 text,
450 image anchors). Row cap 10,500. Admission and ongoing guard
protect Strata by checking bytes of read-only 8080 health, free system
memory, and sampled own RSS, with a 780 s cap. The target is evaluated
on real decoded MP4 frames 0/31/62/93/123 and video presentation
timestamps, not inspection of scheduler progress.

## Observed result (2026-12-08)

Native output: H.264, 480×480, 124 decoded frames at consecutive 1/24-second PTS.
All six denoise steps executed. Actual wall 479.48 s; DiT denoise 440.050 s.
Maximum process RSS 30,802,427,904 bytes; peak process footprint 10,834,270,912 bytes.
Byte-for-byte read-only 8080 health and swap snapshot were unchanged. The
guard sampled 88% free at the end, with 30,080,464 KiB own RSS.

**Visual FAIL:** the five real decoded frames are dense multicolor noise, without
a discernible source subject or meaningful continuity. Both endpoints were the
same real reference, not an identity or motion benchmark. This rules out the
combination of short duration and sub-bucket dimensions as a sufficient
explanation for this failure. It does not isolate the signal-loss stage,
certify the target 1344×768 canvas, or justify another Q4_K DiT comparator.
See the retained five-frame strip and SHA256 manifest.
