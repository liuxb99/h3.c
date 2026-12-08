# R114: mapped packed GGUF weights in the experimental GGML Metal path

Under H3_GGUF_GGML_MM=1, H3_GGUF_GGML_MAPPED=1 opts into borrowing
the existing page-backed, read-only IQ1_S buffer for the weight
tensor in each of the same four GGML graph slots. The activation
and result buffers are separately allocated. The backing mapping
stays owned by the native context until every graph/buffer is freed.
We check page alignment, span, 32-byte payload alignment, bounded
tensor length and successful GGML attachment. Mapped mode refuses
incompatible weights rather than silently uploading. Neither the
normal binary nor the default experimental path changes behavior.

    bash docs/evidence/dot_r114/build.sh
    bash docs/evidence/dot_r114/replay.sh ab
    bash docs/evidence/dot_r114/replay.sh smoke

The guarded actual 39,781-row target first block (1344×768×124 setup,
single endpoint; not one full denoising step) completes with 12
mapped slot allocations, 880 alternate calls, and **zero weight
copy bytes** through this lane. Rechecked four first live 192-row
tiles against the original packed kernel using the same F32 inputs:
11,698,176 values, relative L2 0.01338%, 0.01458%, 0.01813% and
0.01777% respectively. This does not establish bitwise equality
to the old kernel. Real first-block region 7.163 s including A/B
instrumentation; do not compare it directly to the uninstrumented
R113 target-block speed.

The complete 256×256×22 dual-endpoint FL2VA native H.264/AAC smoke
evaluates six steps in 52.10 s (40.778 s DiT), 1,208 mapped slots,
6,008 alternate calls and zero explicit packed-byte data uploads.
R113's single copied-path run took 54.59 s. Evidence is not enough
to establish a reliable 2.49 s gain. Process peak RSS 30,061,969,408 B
and footprint 10,706,393,216 B, effectively unchanged at whole-process
level. Five real frames 0/5/11/16/21: color noise, no stable subject or
motion, **visual FAIL**. No promotion or target-layout video claim.
Exact 8080 read-only health and swap bytes before/after both runs.
No Q4_K comparison or model download.
