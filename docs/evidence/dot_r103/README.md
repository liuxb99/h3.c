# R103 — six-step native IQ1_S at the 124-frame temporal tier

R102 proved decode and mux, not synthesis. This matched native Metal
synthesis trial keeps the same on-disk IQ1_S FL2VA DiT, Q4 TE, Pika adapter,
first frame, prompt, fixed seed, 256px square crop, six sigma knots,
reference augmentation and streaming output as the R101 streaming arm.
Change nominal length 22→124 frames; this also changes sequential noise
shapes, audio rows and attention context. It is a duration sensitivity
comparison, not a per-token bit-exact A/B. The 256 canvas remains
below the intended spatial target.

Before DiT allocations, an opt-in `H3_DIT_MAX_PACKED_ROWS` strictly caps
the true packed sequence, without affecting existing configurations when
unset. The run admitted 2965 rows (2368 video, 414 audio, 119 text,
64 image condition) under 3100; the earlier 480²×22 run used 2154.
The long run retains the ≤192 row Metal FC1 staging tile, so that
specific FP32 base staging remains 22,020,096 bytes rather than
340,049,920 bytes for an untiled projection; attention/other buffers
are separate. We did not assume constant memory: even a hypothetical
single dense FP32 56-head score tensor is ~1.83 GiB here, versus
~0.97 GiB at 2154 rows. MPSGraph internals are not measured by this
arithmetic.

All inference is serialized: no extra models, no second Q4_K run,
no Strata service control. At admission require system free ≥70%;
during execution require ≥55%, sampled child RSS ≤30 GiB and an
exact read-only Strata health digest, at 2 s intervals with a 1000 s cap.
Fail if native window unexpectedly exceeds the separate row cap.
This does not estimate or authorize a 1344×768×124 DiT run.

```sh
bash docs/evidence/dot_r103/replay.sh "$PWD/.local-r103-repro"
python3 docs/evidence/dot_r103/verify.py .local-r103-repro .local-r101/rgb-1
H3_R103_ROW_LIMIT=2964 bash docs/evidence/dot_r103/replay.sh "$PWD/.local-r103-reject"
```

The final command is expected to fail closed before packed DiT loading
and not create any MP4. It still uses the otherwise legitimate TE/image
preprocessing path before the exact row count is known.

Actual 124 H.264 frames at 24 fps, with AAC; verified all six packed
DiT evaluations and monotonic timestamps. Wall 349.03 s vs 89.05 s
for R101 22f. Max RSS 28,460,515,328 B (26.51 GiB), footprint
10,640,839,896 B (9.91 GiB); min sampled system free 88%. Strata reply
was byte-identical throughout; global used swap decreased 16 MiB.
Streamed RGB24 staging stayed at 3,342,336 bytes. The 2964-row
negative test actually exited 1 before packed DiT loading, no MP4.

**Visual quality FAIL in both.** In the upper strip (124f, n=0,31,62,93,123)
and lower strip (22f, n=0,5,11,16,21), picked frames remain colored
mosaic noise with no recognizable helmet, scene or plausible motion.
Final aligned anchor cosine .0302 vs a spatially shifted .0385; the
22f matched solve had .0329 vs .0282. These are diagnostics, not
appearance metrics. Extending just the temporal tier at 256px did
not rescue content. This does not identify the cause or rule out
a trained spatial regime or different intermediate behavior.
