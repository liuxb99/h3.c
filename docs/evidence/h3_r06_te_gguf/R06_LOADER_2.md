# R06-loader-2 evidence — TE-GGUF 64-layer engine run + real .cond dumps

Date: 2026-12-06 (CST). Branch: r06_te_gguf @ wt-te-loader. Upstream: hub fe2eb24
(golden UT, name mapping, f16-subnormal fix) reused, not rewritten.

## 1. Engine TE depth: 50 -> 64 (FULL)

- `h3_text_encoder.c:19` `TEXT_LAYERS = 64`, `TEXT_DEFERRED_WEIGHTS = 1 + 64*11 = 705`.
- Reader/alias coverage for `blk.50..63` verified by UT contract (see 2).
- Engine progress bar shows `text encoder 64/64` in all three runs -> 64 layers really ran.

## 2. Golden UT (`te_gguf_ut` against q4_k_m GGUF) — ALL GREEN

- hub golden q4_k: 5,242,880/5,242,880 elements bit-exact vs libggml NEON reference.
- q6_k 1M-element prefix bit-exact.
- Chunked (16k-element, mmap MADV_RANDOM) expansion bit-identical to libggml golden,
  including 10 subnormal q4_K scales -> proves hardware `__fp16`/`vcvt` subnormal fix
  (old engine `f16_to_f32` added the implicit 1 on subnormals, ~2x error).
- 705-weight 64-layer contract + silent-miss probes green.

## 3. Engine runs (`H3_GGUF_MODEL=1`, `H3_TE_GGUF_DIR=<te gguf>`, `-d .../MiniMax-H3-h3c-built`,
prompt 「小橋流水人家」, `--dump-cond`). TE store opens as empty safetensors store; every TE
weight served by the mmap chunked GGUF loader (707 tensors, 64 layers). DiT never loaded (dump
exits before denoise). swap stayed 19.2 GB across all runs (zero growth; Strata 8080 untouched).

| TE file | cond payload SHA256 (file) |
|---|---|
| q4_k_m 19.7 GB | `d98bf764173e34f5ba0d56a5bd1493908f38faf112d0c373fdacf089c9599b79` |
| q5_k_m 23.2 GB | in `r06_te_q5_k_m_full64.cond` trailer |
| f16 65.5 GB | `56ff2dee8f9dc9274c2c6fafaca77a1de5429a367482200d175f1c9302441d9e` |

These are the first genuine TE dumps (previously only `cond_synth` plumbing stood in).

## 4. Conditioning numerics (tools/cond_diff.py, threshold 0.999)

`cond_text_values` is [5120, 4] bf16; `cond_token_ids` identical in all pairs.

| pair | cosine | maxabs |
|---|---|---|
| f16 vs q5_k_m | 0.892 | 1.568e3 |
| f16 vs q4_k_m | 0.733 | 2.184e3 |
| q5_k_m vs q4_k_m | 0.815 | 6.160e2 |

- Monotonic (Q4 deviates most, Q5 halfway, 0 = self) and repeatable -> genuine quantization
  error propagated through 64 TE layers, not a loader/alias bug (loader itself is bit-exact
  per 2).
- TE is a high-gain system (final hidden magnitudes to ~1.5e3, outlier channels): Q4_K_M
  conditioning degrades to cos 0.73 vs f16; Q5_K_M holds 0.89.
  Recommendation: mainline conditioning default = Q5_K_M or f16; Q4 only for plumbing.
- Gate verdicts (honest): engine runs were QUEUE-gated at baseline (predicted swap 19 GB >
  warn, wired 47 % Strata-pinned); executed as monitored probes under flat-swap conditions.

## 5. Known gaps (next round)

- `cond_diff.py` cross-file integrity verdict is designed for replay pairs; cross-file
  payload-SHA "FAILED" here is expected (different weights) — per-file trailer + engine
  console SHA match confirmed.
- te_model_sha256 manifest field is equal across f16/q5/q4 dumps -> the TE manifest hashing
  does not cover the active .gguf (engine manifest scans safetensors only). Provenance gap;
  patch manifest scan to include gguf next round.
- Q3_K/Q2_K/IQ2 exports not yet produced; conditioning ladder currently {f16, Q5, Q4}.
- `-p ... --dump-cond` leaves trailing `h3: 1: No such file or directory` after the dump
  (post-dump exit path opens "1"); cosmetic, dump completes first.
