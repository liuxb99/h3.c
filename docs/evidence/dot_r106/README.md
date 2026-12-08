# R106 — complete target-sized attention layer, synthetic BF16

Follow-up to R105 within the same native test session. One full
noncausal rectangular-tile layer processes **all 38,837 queries
against 38,837 K/V rows** with 56 heads and head dimension 128.
The production token count is representative, derived as
42×24×37 video + 1008 first-frame + 414 audio + 119 text, not an
actual full-model target render admission. No learned weights,
DiT, text encoder, block residuals or VAE are part of this test.

The actual Metal path is precisely the R104/R105 packed
attention helper, 192 query rows per tile, all K/V for every
tile. The optional test overwrites the full output with BF16
NaN before each `full` run. After both completed GPU calls,
all 278,383,616 output elements were finite, with 203 actual
MPSGraph attention dispatches per run. Independent stable FP64
softmax compares sampled first/middle/final rows and heads.
Max sampled absolute error was .001689; the deliberate omission
of the last key/value changes a checked result by up to .747682.
Thus neither a shortened prefix nor a clipped query tail
can masquerade as the complete case.

Cold 1.16165 s, one warm 1.09689 s. These bracket just the native
attention encode/submit/sync, not buffer initialization or model
latency. Entire test executable 3.72 s; peak RSS 2,257,469,440 B
(2.10 GiB), physical footprint 2,391,214,408 B (2.23 GiB). The
four explicitly resident BF16 tensors total 2,227,068,928 B.
This is one synthetic attention layer, not a whole DiT memory
or timing estimate. 8080 read-only health and system swap were
unchanged. No new MP4 in this component extension; the same
R105 session’s sequential real IQ1_S smoke uses the identical
attention code, with 22 frames and visual FAIL.

    bash docs/evidence/dot_r106/replay.sh "$PWD/.local-r106-repro"

The next hardware-admission question is a controlled packed **full
block**, including QKV/low-rank projections, liveness and FFN, not
repeating one-layer attention arithmetic. No production 1344×768×124
generation, visual improvement or speedup is claimed.
