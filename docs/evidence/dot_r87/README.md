# R87 — increase duration only, to 39 decoded frames

Keep R86's 448×256 resolution, current IQ1_S and Q4 TE models, the
existing Pika FL2VA adapter and six-step schedule, deterministic seed,
tile cap, and both scoped reuse options. Change only frame count from 22
to 39. The replay remains guarded for elapsed time, memory, Strata health,
and absence of another h3. This experiment is to measure a new temporal
resource point; it does not presume any visual gain from more frames.

    bash docs/evidence/dot_r87/replay.sh
    bash docs/evidence/dot_r87/collect.sh

The R83 shared replay still defaults to 22 frames; it now accepts the
one validated extension and extracts corresponding beginning/mid/end
panels. Outputs are new files and no checkpoint or prior media is replaced.

Native run decoded 39 H.264 frames at 24 fps and AAC; wall 209.77 s,
28.35 GB RSS, 10.65 GB physical footprint. 1,753 tokens (10 tiles) versus
1,137 (6) in R86; the same 4,128,768 B shared input and 22,020,096 B
bounded output remained at FC1. Eight tiles sampled per operator; all
2,304 final BF16 values match the independent CPU reference. Compared all
five checkpoint frames (0/9/19/28/38): bright chromatic patterns, no
recognizable person or scene, no plausible motion. Visual FAIL. This
is a temporal-resource checkpoint, not a production or quality PASS.
8080 read-only health and swap unchanged.
