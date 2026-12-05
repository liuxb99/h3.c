# h3_r40_iter — model-driven iteration master table (MI rounds, hub engine)

Method: real model run -> bottleneck located -> engine source fix ->
rebuild -> rerun -> verify numbers+memory -> commit+push. Reports/prototypes
are not round outputs. Governor-admitted runs only; Strata 8080 untouched.

| round | scope | run verdict | fix/build verdict | peak mem | commit |
|---|---|---|---|---|---|
| MI-01 | TE-GGUF load adapter + golden UT | run BLOCKED_RESOURCE (governor QUEUE, wired 47% > warn, swap 19 GB) | PASS — `make -j4 h3` clean, UT golden bit-exact (q4_k 5.24M elems + q6_k 1M prefix, 551 tensors, alias+geometry audit) | UT 200 MB transient | (this commit) |
| MI-02 R1 | engine drive: sigma-schedule audit + run leg attempt | run BLOCKED_RESOURCE (governor QUEUE x3 incl CPU-mode declare; swap-pred 19GB>warn, avail 12.5% — gate system-wide, R18 runner also QUEUE) | PASS — sigma-table print in h3.c (verified in binary), UT tools/ut_mi02_sigmas PASS 0 warnings (shift-12 grid + knots-CSV verbatim contract; recipe CSV pinned), make -j4 h3 clean | UT ~zero transient | (this commit) |
