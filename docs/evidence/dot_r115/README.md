# R115: complete 124-frame two-endpoint temporal diagnostic

R114 demonstrated read-only mapped packed IQ1_S weights in a short
clip. Here the same experimental binary and 192-row tiling run the
full 124-frame duration, six real native denoising steps, both
endpoint conditions (same verified pilot still at each end), Q4 TE,
the existing Pika adapter, exact SDPA and native VAE streaming.

    bash docs/evidence/dot_r114/build.sh
    bash docs/evidence/dot_r115/replay.sh
    python3 docs/evidence/dot_r115/verify_frames.py .local-r115-smoke-mapped124 "$HOME/ComfyUI-Shared/input/ref_pilot_profile.png"

This is still **256×256**, below the target spatial resolution. The
separate R103 256²×124 capture used one anchor and a different
compute/memory path, so it is historical context and not an
apples-to-apples performance measurement. The effective native
shape here is 3,101 rows: 2,368 video, 414 audio, 191 text, 128
image rows. Admission caps the sequence at 3,400; process monitoring
keeps the protected Strata health response exact, sampled RSS
at most 30 GiB, free system memory at least 60%, and kills only
the test subprocess on violation.

Full execution 157.88 s, including 141.560 s DiT, six real evaluations,
19,208 alternate calls, 1,208 mapped slots and zero packed-weight
copy bytes. Peak process RSS 30,215,192,576 B (28.14 GiB), peak physical
footprint 10,729,724,200 B. Real output H.264/AAC, 124 decoded video
frames at 24 fps with every presented timestamp exactly 1/24 s apart.
Opened frames 0, 31, 62, 93 and 123: there is still chromatic noise
without the expected helmet or coherent scene, **visual FAIL**.
No full-spatial target claim, weight download, model change or Q4_K
trial. Exact read-only Strata health and system swap across the run.
