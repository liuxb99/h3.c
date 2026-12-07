# h3_r40_iter — model-driven iteration master table (MI rounds, hub engine)

Method: real model run -> bottleneck located -> engine source fix ->
rebuild -> rerun -> verify numbers+memory -> commit+push. Reports/prototypes
are not round outputs. Governor-admitted runs only; Strata 8080 untouched.

| round | scope | run verdict | fix/build verdict | peak mem | commit |
|---|---|---|---|---|---|
| MI-01 | TE-GGUF load adapter + golden UT | run BLOCKED_RESOURCE (governor QUEUE, wired 47% > warn, swap 19 GB) | PASS — `make -j4 h3` clean, UT golden bit-exact (q4_k 5.24M elems + q6_k 1M prefix, 551 tensors, alias+geometry audit) | UT 200 MB transient | (this commit) |
| MI-02 R1 | engine drive: sigma-schedule audit + run leg attempt | run BLOCKED_RESOURCE (governor QUEUE x3 incl CPU-mode declare; swap-pred 19GB>warn, avail 12.5% — gate system-wide, R18 runner also QUEUE) | PASS — sigma-table print in h3.c (verified in binary), UT tools/ut_mi02_sigmas PASS 0 warnings (shift-12 grid + knots-CSV verbatim contract; recipe CSV pinned), make -j4 h3 clean | UT ~zero transient | (this commit) |

## h3c MI-02 R2 (2026-12-06 ~03:2x CST, run leg + CLI fix)
- Gate systemic QUEUE 02:20–03:2x for every declare 7/4…1/0 ("predicted swap
  19GB > warn 10GB"; stale-swap credit fails its free/avail clauses, free
  1.6GB avail 12.3%). Driver mi02_drive.sh left polling honestly at 10/6
  until 05:32 (catches any Strata-side opening; sequenced behind R18 runner).
- CPU-mode declare judged dishonest (IQ1_S forward stays Metal).
- Source leg: main.c gained `--gguf PATH` alias (setenv H3_GGUF_MODEL);
  rebuild clean, --help lists it, parse-accept rc=0. Run leg: BLOCKED_RESOURCE.

## h3c MI-02 R2 addendum (04:28 CST close-out)
- Gate oscillated QUEUE→DENY (04:14, pressure-proxy red: avail 7.9%, free
  0.15 GB, compressed 25%)→QUEUE (04:27). No ALLOW window all night across
  7/4, 10/6, 8/5, 1/0 and the runner's min-declare probe (all QUEUE/DENY,
  same swap-warn core). Zero engine runs fired; Strata 8080 zero-impact
  (models sha f38e9802779e stable every watch round).
- mi02_drive.sh keeps polling autonomously until 05:32 (sequenced behind the
  R18 runner, deadline 05:58); any opening auto-fires the instrumented
  6-step knots run → QA → LAST_GOOD_MP4. If neither catches an opening,
  next MI-02 round = first green 22f run + velocity recompute vs
  forward_dit_20261126 taps.
gate watch stopped per user rule #2 (Metal path queued 89/97, proven declaration-independent)
