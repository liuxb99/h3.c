# R120 — target-size native six-step admission and output

R116 tested 480×480×124; R107/R113 ran just the first real target-size
DiT block, and R102 generated target-size video from VAE-only latents.
None is an end-to-end 1344×768×124 synthesis. This run attempts the
exact requested geometry with both original pilot endpoints, the existing
IQ1_S GGUF and Q4 TE, the existing Pika adapter and six-step native
re-noising, mapped 192-row packed tiles and bounded RGB streaming.

```sh
bash docs/evidence/dot_r114/build.sh
bash docs/evidence/dot_r120/replay.sh
```

Run singly in the independent Mac worktree only. Admission requires the
known byte-identical read-only Strata health, ≥75% free system memory and
no live h3. Every two seconds require the same read-only health within
one second, ≥68% free system memory and sampled own RSS ≤30 GiB.
Abort only this job on the first failure; runtime cap 3120 seconds.
The 43,500 packed row limit is an admission bound, not an assumed
measurement. Do not mark success until actual output, timestamps,
five frame samples, memory, timing, SHA and visual continuity are
verified. No Q4_K DiT, model download or Strata service action.

## Observed result (2026-12-08)

Actual admitted sequence: 41,805 packed rows (37,296 video, 414 audio,
2,079 text, 2,016 visual anchors). All six evaluations finished.
The resulting H.264 + AAC MP4 decodes to exactly 1344×768, 124 video
frames, with 1/24 s consecutive timestamps. Runtime was 2,435.79 s
(40 min 35.79 s); DiT 2,282.822 s. OS-recorded max RSS was
31,743,066,112 B (29.56 GiB); peak physical footprint was
11,346,863,112 B (10.57 GiB). Minimum sampled system free memory
87%; peak sampled own RSS 30,999,056 KiB. Strata 8080's read-only
health and the swap capture stayed byte-identical. No 8080 action.

Opened actual frames 0/31/62/93/123. **Engineering size/timeline
PASS; visual FAIL.** The images contain dense chromatic noise with
no recognizable pilot, scene, or meaningful continuity. Full
spatial and temporal extent alone did not repair this IQ1_S fixture.
This is not a ready video pipeline. The review JPEG is a downsized
copy of decoded frames, not generated or enhanced. The native MP4
and original-resolution strip stay local; see their SHA256 manifest.

```sh
python3 docs/evidence/dot_r120/verify_frames.py .local-r120-smoke-target \
  "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"
```
