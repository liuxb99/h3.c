# R135 — remove packed graph uploads of already-staged native activations

The explicit input-view opt-in keeps one page-aligned owned 64 MiB
pool per packed backend. Native BF16→F32 staging and GGML graph X
share that pool, so a synchronous projection whose caller already
filled it does not copy/upload the input. External caller arrays
still get one guarded copy. The active shape and shared pointer
are checked; tail lanes are zeroed explicitly. Metal's wrapper and
GGML view are released before freeing the backing host pages.
The paired control uses R134's identical output view with the input
view off, so only input staging changes. Kernel weights, arithmetic,
sampler and default settings are unchanged.

```sh
bash docs/evidence/dot_r135/build.sh
bash docs/evidence/dot_r135/replay.sh renoise
bash docs/evidence/dot_r135/replay.sh control
python3 docs/evidence/dot_r134/verify.py .local-r135-smoke-pages-renoise .local-r135-smoke-pages-control
```

The counters distinguish eliminated uploads and any remaining external
input copies. The bounded pool is not the amount of memory saved, and
the eliminated byte count is cumulative traffic, not peak memory.

```sh
python3 docs/evidence/dot_r135/verify.py .local-r135-smoke-pages-renoise .local-r135-smoke-pages-control
```

Actual 256×256×22 six-step H.264/AAC. All 27 real sampler taps,
decoded frame checksums and final MP4 bytes are identical for
both arms. Each arm already borrows R134 F32 results; added
input sharing eliminates 32,602,042,368 B across 6,008 borrows,
zero fallback input copies. Combined input/output internal
traffic removed: 94,183,677,952 B. Wall 55.02 vs 56.74 s;
DiT 43.855 vs 45.462 s. Actual RSS 30,182,522,880 vs
30,167,416,832 B; physical footprint 10,703,739,272 vs
10,705,213,640 B. This is one pair, not robust speed data nor
peak RSS savings. Real decoded frames are exactly the previously
reviewed noise, so visual FAIL remains. Read-only 8080 and swap
match. No model or production changes.
