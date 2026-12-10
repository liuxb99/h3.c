# R03-C: block dequant and fused matmul for MXFP8 / INT8 / INT4 / GGUF

Owner: quant (member of `spark-mac-r03`)
Worktree: `mac-metal/wt/c`, branch `spark/r03/c`
Engine commit for every h3.c claim below: `8974cc055ea9c02fcd14cc27dfda3e1027c05153`
("Clarify SSD streaming memory and speed tradeoff", 2026-12-10)
Reference commit for GGUF layouts: llama.cpp `40bf3642bf08b0d5ce1fed293178cdd9bb65b0b3`

## Verdict

- **Done here (Android, portable C):** a shared block-dequant abstraction for
  MXFP8, INT8, INT4 and GGUF Q8_0/Q4_K/Q6_K, a fused matvec and N=4 matrix
  multiply that never materializes FP16 weights, an independent unit-test
  suite (4,710 checks, 0 failures, UBSan clean), measured throughput on this
  phone, and an H3-size memory model.
- **BLOCKED on Mac:** the Metal kernel is *designed* in this document, not
  implemented or compiled. No Mac compilation, no Metal execution, no Mac
  performance number is claimed. This session's SSH authentication to the Mac
  worker failed (see `R03_BRIEF.md`), so the work is handed to Mac
  Hermes / DirectWork.

---

## 1. Inventory: what quantization h3.c already has

All line numbers refer to commit `8974cc0` in this worktree.

### 1.1 Weight formats

| Format | Where in h3.c | Hardware |
| --- | --- | --- |
| BF16 weights/activations | Default path; checkpoint is BF16 (`README.md:142`). DiT dims `h3_dit.c:17-27`. | All supported Metal (M3/M5) |
| FP32 | Portable CPU + MPS fallback; safetensors loader accepts F16/BF16/F32 (`h3_safetensors.c:183-231`) | All |
| INT8 weights, per-output-channel fp32 scales | `h3_dit.c:692-712` (MLP FC1/FC2), `h3_dit.c:722-736` (QKV), `h3_dit.c:742-756` (attention out); quantized by `h3_gpu.m:2932-2939` | **M5 Metal 4 TensorOps only** |
| INT8 activations, dynamically quantized per row | `h3_dit.c:1901-1912` (QKV), `h3_dit.c:1936-1949` (attn out), `h3_dit.c:1985-1998` (MLP); quantizers `h3_shaders.metal:1320-1686` | **M5 Metal 4 TensorOps only** |
| INT8 row-scaled FC2 (`--use-int8-row-fc2`) | `main.c:36`, `h3_dit.c:1660`, README `README.md:196-201` | **M5 only**, opt-in |
| GGUF IQ1_S / F16 / BF16 / Q8_0 / ... | Not in this worktree; branch `origin/r06_te_gguf` @ `8f4fabad86150d0084eb5f455d45977bbaca3632`: `h3_gguf.c` traits table, `h3_dit_gguf.c`, `h3_gguf_metal.m` | Metal (Apple Silicon) |
| MXFP4, NVFP4 | Only tensor-type **descriptors** in the GGUF container's traits table (`h3_gguf.c` on `r06_te_gguf`: `{39,32,17,"mxfp4"}`, `{40,64,36,"nvfp4"}`); no kernel consumes them | None |
| MXFP8, INT4 | **Absent** from h3.c on every branch inspected | None |

### 1.2 The INT8 engine in detail

- Selection is gated on `h3_gpu_has_int8_mlp()` (`h3_dit.c:1633-1642`), which
  is exactly `gpu.tensorOpsEnabled` (`h3_gpu.m:543-547`). TensorOps is the
  Metal 4 path enabled on M5 GPUs; M3 and older Metal hardware fall back to
  the BF16 MPSGraph path (`README.md:557-574`, `README.md:800`).
- Weights are quantized **at load time** from BF16 to INT8 with one fp32
  scale per output channel (`h3_gpu_quantize_weight_int8`, `h3_gpu.m:2932-2939`
  calls the row quantizer). The BF16 weight is released afterwards unless an
  A/B diagnostic keeps it (`h3_dit.c:714-716`, `726-728`, `756-758`;
  `README.md:713-717`).
- Activation quantization is folded into the preceding gated-AdaLN kernel
  (`h3_shaders.metal:3404`, `h3_dit.c:1961-1966`, `2019-2030`).
- FC2 input uses one scale per 1,024 channels; there is an exact 128-thread
  grouped quantizer for ≤2,048 rows (`h3_shaders.metal:1593-1686`,
  `README.md:801-806`).
- INT8 matmul kernels: QKV `h3_shaders.metal:1688-2137`, FC1/SwiGLU
  `2139-2344`, linear/attention-out `2346-2595`, grouped FC2 `2597-2875`.
- Measured by the engine authors on M5 Max (`README.md:705-731`): BF16
  36.30 s → int8 MLP 25.80 s → +int8 QKV 19.32 s → +int8 attention-out
  19.18 s for a fixed 50-layer 512×512 render; peak tensor storage
  36.4 GiB → 25.9 GiB. **These are the engine's own M5 numbers, not mine.**

### 1.3 GGUF on the other branches

`r06_te_gguf` (tip `8f4faba`) adds a GGUF v1-v3 reader with a traits table for
the sd.cpp ggml fork (`h3_gguf.c:32-63`): f32, f16, q4_0, q4_1, q5_0, q5_1,
q8_0, q8_1, q2_k, q3_k, q4_k, q5_k, q6_k, q8_k, iq2_xxs, iq2_xs, iq3_xxs,
IQ1_S, iq4_nl, iq3_s, iq2_s, iq4_xs, i8/i16/i32/i64/f64, IQ1_M, bf16, tq1_0,
tq2_0, mxfp4, nvfp4. The executed DiT path is IQ1_S-primary with mixed-type
F16/BF16 dispatch (`c18f85d`), and `254690e` documents 208 IQ1_S packed
tensors (3.64 GiB) resident with the DiT running from GGUF Metal matmul and a
39% lower peak than the `expand_f32` era. The container understands many
types; the *kernels* are what matter, and on that branch they are IQ1_S plus
F16/BF16 uploads, not MXFP8/INT4/NVFP4.

**Conclusion for R03-C:** h3.c has a mature INT8 path (weights and dynamic
activations) that is M5-TensorOps-only, and GGUF IQ1_S support on a side
branch. There is no MXFP8, INT4 or NVFP4 compute path, and no path that
dequantizes blocks inside a kernel for arbitrary formats. That is the gap this
task fills, starting with the portable reference below.

---

## 2. Formats and the shared abstraction

### 2.1 Reference layouts

GGUF, from llama.cpp `ggml-common.h` @ `40bf364` (`QK_K = 256`, `QK8_0 = 32`):

| Type | Layout | Bytes/block | Bits/weight |
| --- | --- | --- | --- |
| Q8_0 | `half d; int8 qs[32]` | 34 | 8.5 |
| Q4_K | `half d, dmin; uint8 scales[12]; uint8 qs[128]` | 144 | 4.5 |
| Q6_K | `uint8 ql[128]; uint8 qh[64]; int8 scales[16]; half d` | 210 | 6.5625 |

Q4_K is `x = d*sc*q - dmin*m` with 6-bit packed scales/mins per 32-element
sub-block (`get_scale_min_k4`); Q6_K is `x = d*sc*(q-32)` with 16 signed
8-bit scales over 16-element groups. My dequantizers mirror llama.cpp's
`dequantize_row_q4_K` / `dequantize_row_q6_K` and are checked against
independent copies of those upstream loops in the test suite.

MXFP8 (OCP MX): blocks of **32 elements**, each block = one E8M0 scale byte
(`2^(e-127)`, 0xFF = NaN) followed by 32 E4M3 values (bias 7, finite range,
0x7F/0xFF = NaN). 33 bytes per 32 values = 8.25 bits/weight.

INT8 as used here matches h3.c's scheme: 32 int8 values per block and one
fp32 scale per output row (per-channel), so the block payload is 32 bytes.

INT4 as used here: 32 signed nibbles (low nibble first) + one fp16 scale per
block = 18 bytes (4.5 bits/weight).

### 2.2 The abstraction (`tools/spark_quant/sq_quant.h`)

```c
typedef struct {
    const char *name;
    uint32_t block_elems; /* 32 or 256 */
    uint32_t block_bytes;
    int needs_row_scale;  /* INT8 only */
} sq_format_info;

/* decode exactly one block into dst[block_elems] */
void sq_dequant_block(sq_format fmt, const uint8_t *src,
                      float row_scale, float *dst);

typedef struct {
    sq_format format;
    const uint8_t *data;      /* packed blocks, row-major  */
    const float *row_scales;  /* rows entries, INT8 only  */
    uint64_t rows, columns;   /* columns % block_elems == 0 */
} sq_matrix;
```

Invariants that make "no whole-model FP16 expansion" structural rather than a
promise:

1. The only dequant API that writes more than one block is
   `sq_dequant_row` (one row) and `sq_matvec_materialized` (A/B baseline,
   explicitly named).
2. `sq_matvec` keeps **one block** of floats on the stack
   (`SQ_MAX_BLOCK_ELEMS = 256` = 1 KiB) and consumes it immediately.
3. `sq_matmul` dequantizes a block once and feeds `n <= SQ_MATMUL_N`
   accumulators, amortizing dequant over output columns without any extra
   weight storage.

### 2.3 Fused matmul

`y[r] = Σ_k W[r,k]·x[k]`:

```
for r in rows:
    (p, s) = row_pointer(r)
    acc = 0
    for block in row:
        dequant_block(fmt, p, s, tmp)   # 32 or 256 floats, stack
        acc += dot(tmp, x + k)
        p += block_bytes
    y[r] = acc
```

`Y[r,j] = Σ_k W[r,k]·X[k,j]`, `j < 4`:

```
for r in rows:
    a0 = a1 = a2 = a3 = 0
    for block in row:
        dequant_block(fmt, p, s, tmp)   # once
        for i in block:
            w = tmp[i]; xk = X + (k+i)*ldx
            a0 += w*xk[0]; a1 += w*xk[1]; a2 += w*xk[2]; a3 += w*xk[3]
    Y[r,0..3] = a0..a3
```

A Metal port replaces the scalar dot with a `simdgroup` MMA fed from a
threadgroup tile, keeping the same contract: packed weights stay packed in
global memory, dequantization writes only a bounded threadgroup tile.

---

## 3. Portable implementation and tests

Files:

```
tools/spark_quant/sq_quant.h      abstraction + API
tools/spark_quant/sq_quant.c      block dequantizers and fused matvec/matmul
tools/spark_quant/sq_inventory.h  H3 weight inventory
tools/spark_quant/sq_inventory.c  H3 weight inventory and memory model
tools/spark_quant/bench_sq_quant.c benchmark
tools/spark_quant/Makefile        `make test`, `make bench`
tests/test_spark_quant.c         unit tests
```

Build/run (portable C11, no engine objects):

```sh
cd tools/spark_quant
make test    # 4710 checks, 0 failures
make bench   # throughput table + H3 memory report
```

What the tests cover:

- Exact decoder values: fp16 (`0x3C00 -> 1.0`, `0x7BFF -> 65504`, subnormal),
  E4M3 (`0x38 -> 1`, `0x7E -> 448`, `0x01 -> 2^-9`, `0x7F -> NaN`), E8M0.
- Block layouts: MXFP8 scale+payload, INT8 per-row scale, INT4 nibble order
  and sign extension, Q8_0.
- GGUF Q4_K/Q6_K/Q8_0 against upstream-derived oracles on random blocks with
  sane fp16 scales (8 rounds each).
- Matrix API validation (misaligned columns, missing row scales, byte count).
- Fused matvec against the oracle row-dot for all six formats; materialized
  baseline against fused; N=4 and N=3 matmul against independent matvecs.
- H3 inventory arithmetic and size ordering.

Verification actually run here:

```
$ make test
4710 checks, 0 failures

$ cc ... -fsanitize=undefined ... && ./out/test_ubsan
4710 checks, 0 failures

$ cc ... -Wall -Wextra -Werror ... && ./out/test_werror
4710 checks, 0 failures
```

AddressSanitizer cannot start in this proot environment (shadow-memory
reservation fails), so ASan is **NOT_TESTED**; UBSan is clean.

---

## 4. Android measurements

Environment: Ubuntu 24.04 proot on the Android phone, Qualcomm Oryon-class
ARMv8 CPU (implementer `0x51`, part `0x001`, 4 cores visible to the proot,
max 3.53 GHz), 11 GiB RAM, Adreno 830, no CUDA. Toolchain: `cc` (GCC,
`-O3 -std=c11`). **Single-threaded scalar C reference; no NEON intrinsics, no
MultiArray, no GPU.** These are Android CPU numbers and say nothing about Mac
Metal performance.

Shape: attention-output projection, 5,376 × 7,168 (0.039 G MAC per matvec,
73.5 MiB if expanded to FP16).

| Format | Packed MiB | Dequant GB/s | Matvec GFLOP/s | Materialized GFLOP/s | N=4 matmul GFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| int8-row | 36.77 | 1.01 | 0.637 | 0.484 | 2.335 |
| mxfp8 | 37.90 | 0.14 | 0.239 | 0.187 | 0.798 |
| int4 | 20.67 | 0.29 | 0.544 | 0.395 | 1.961 |
| gguf-q8_0 | 39.05 | 0.69 | 0.584 | 0.426 | 2.146 |
| gguf-q4_k | 20.67 | 0.16 | 0.322 | 0.298 | 1.283 |
| gguf-q6_k | 30.15 | 0.20 | 0.294 | 0.274 | 1.172 |

Numbers are the best of three in-run repetitions after warm-up; run-to-run
variation on this phone is roughly ±5% for the stable rows (the first run
after idle can differ by 2-3× on the N=4 column, which is why the table uses
warmed runs). Observations:

- Fused N=4 matmul is **3.3-4.0×** the matvec throughput for the same weight
  bytes: the dequantized block is reused across four output columns, which is
  the whole point of the design.
- The fused path is faster than "expand a row to float then dot" for every
  format (1.1-1.5× here), while using O(block) instead of O(row) scratch.
- Q4_K/Q6_K dequant is the most expensive (bit-field unpacking), so their
  matvec throughput is the lowest despite the smallest footprint. On Apple
  Silicon this is the part a Metal implementation must hide behind MMA
  latency.

---

## 5. H3-size memory savings

From the H3 DiT dimensions in `h3_dit.c:17-27` (`HIDDEN 5376`, `INNER 7168`,
`FFN 14336`, 50 blocks) the four block projections are:

| Projection | Shape | Elements |
| --- | --- | ---: |
| qkv | 21,504 × 5,376 | 115,605,504 |
| attn_out | 5,376 × 7,168 | 38,535,168 |
| fc1 | 28,672 × 5,376 | 154,140,672 |
| fc2 | 5,376 × 14,336 | 77,070,336 |
| **per block** | | **385,351,680** |
| **50 blocks** | | **19,267,584,000** |

Packed footprint of the whole DiT block stack (`sq_h3_inventory_report`, as
printed by `make bench`):

| Format | Size | vs BF16 | Ratio |
| --- | ---: | ---: | ---: |
| bf16 (baseline) | 35.89 GiB | 100.0% | 1.00× |
| int8-row | 17.96 GiB | 50.0% | 2.00× |
| mxfp8 | 18.51 GiB | 51.6% | 1.94× |
| int4 | 10.09 GiB | 28.1% | 3.56× |
| gguf-q8_0 | 19.07 GiB | 53.1% | 1.88× |
| gguf-q4_k | 10.09 GiB | 28.1% | 3.56× |
| gguf-q6_k | 14.72 GiB | 41.0% | 2.44× |

Scope: these are the 50 DiT block weights only. The engine README calls the
transformer 33B parameters (`README.md:810`), and the checkpoint's other
tensors (text refiner, embedders, final projections, VAE/TE) are not in this
table. The practical point stands: 4-bit block formats cut the dominant
weight set by 3.56× (≈25.8 GiB saved) versus BF16, and MXFP8/INT8 cut it by
about half, all while keeping the same fused-dequant access pattern. The
INT8 row scales cost only 12.2 MB (3,046,400 rows × 4 B).

---

## 6. Metal kernel design (DESIGN ONLY, not compiled here)

Target: keep packed weights in `MTLBuffer` for the whole run and dequantize
into threadgroup memory inside the matmul kernel.

### 6.1 Memory layout

- Weights stay in their packed row-major layout, one `MTLBuffer` per tensor
  (no per-run FP16 copy). Row `r` starts at
  `data + r * (columns/block_elems) * block_bytes`; INT8 row scales live in a
  separate `float` buffer, everything else is in-block.
- Activations `X` are BF16 `[k, n]` row-major; output `Y` is BF16 `[rows, n]`.
- Every H3 dimension (5,376; 7,168; 14,336) is a multiple of 256, so Q4_K/Q6_K
  blocks never straddle rows or tiles.

### 6.2 Kernel shape

`h3_quant_matmul_bf16` with tile `BM = 64` weight rows, `BN = 128` output
columns, `BK = block_elems` (32 or 256), 256 threads (8 simdgroups).

Per threadgroup:

1. Cooperatively load one weight block-row tile `[64 rows × BK]` packed bytes
   into registers/threadgroup staging (Q4_K: 64×144 B = 9 KiB; MXFP8:
   64×33 B = 2.1 KiB).
2. Dequantize into a threadgroup BF16 tile `A_tg[64][BK]`
   (64×256×2 = 32 KiB for K-quants) applying the format's scales:
   INT8: row scale applied in the epilogue (keep `A_tg` integer-ish BF16 ×
   row scale? cheaper: apply `scale` when dequantizing, one multiply);
   MXFP8: `E4M3 × E8M0` per 32; Q4_K: `d*sc` and `-dmin*m` per 32; Q6_K:
   `d*sc` per 16.
3. Load the activation tile `X_tg[BK][BN]` (256×128×2 = 64 KiB) from global.
4. `simdgroup_multiply_accumulate` over `A_tg × X_tg` into fp32 accumulators
   (each simdgroup owns a 64×16 output slice; 8 slices = 128 columns).
5. Double-buffer `A_tg`/`X_tg` (2 × (32+64) KiB = 192 KiB threadgroup memory
   for K-quants; well under the 32 KiB-per-threadgroup default only if the
   tile is reduced to BM=32/BK=128 or BK is processed in 32-element
   sub-steps; the exact tile must be tuned against
   `maxThreadgroupMemoryLength` on the target GPU).
6. Epilogue: add bias, apply residual/AdaLN gates in fp32, write BF16.

An alternative for the M5 TensorOps path: dequantize into an INT8 or BF16
threadgroup tile and call the existing TensorOps MMA (`h3_*_int8_nax_*`
kernels already do the INT8 variant). MXFP8/INT4/Q4_K would dequantize to
BF16 and use the BF16 TensorOps MMA, preserving the current accumulator
semantics.

### 6.3 Dequant-in-kernel considerations

- The block dequant functions are branch-heavy; on Metal, template the kernel
  on the format (`template<typename F> kernel void ...` or one kernel per
  format) so the switch disappears at compile time, mirroring the C code's
  per-block switch.
- Keep accumulators and scale arithmetic in fp32; round to BF16 only when
  writing the threadgroup tile. Do not round the packed weight to BF16 before
  scaling if an exact parity test against the C oracle is wanted.
- INT8 can keep the integer dot product (`int32` accumulation) exactly as the
  existing engine does; MXFP8/INT4/Q4_K/Q6_K are best expressed as
  dequant-then-BF16 MMA.
- Coalescing: packed blocks are contiguous per row, so a threadgroup of 256
  threads reads one row-contiguous 144 B (Q4_K) region per 1.8 rows; assign
  lanes along the block dimension as llama.cpp's Metal kernels do.

### 6.4 What is not claimed

The design above has **not** been compiled, dispatched or benchmarked. Metal
syntax, threadgroup-memory limits, simdgroup tile shapes and the TensorOps
availability check must all be validated on the Mac.

---

## 7. What must be validated on Mac

1. **Compile** the Metal source in the h3-metal checkout (`make -j` or the
   engine's build script) with the new kernels; fix any Metal-4-only API use
   behind `tensorOpsEnabled` checks.
2. **Bit/parity:** compare the fused Metal matmul against the C oracle in
   `tools/spark_quant` for each format on small shapes (exact for INT8;
   ≤1e-5 relative for MXFP8/INT4/Q8_0; ≤2e-5 for Q4_K/Q6_K), including
   non-multiple and tail rows.
3. **End-to-end drift:** enable one format at a time in the DiT and compare
   against the BF16 reference with the engine's existing A/B harness
   (`H3_BENCH_INT8_QUICK`, or `--use-slower-bf16-*` for the inverse direction):
   latent cosine, max/RMS error, and decoded-frame quality.
4. **Memory:** `--profile` peak live tensor storage and real RSS/wired
   memory, checking that no BF16 weight copy appears when a quantized format
   is enabled (the point of this design). Include VAE/TE/audio peaks and
   Metal buffer alignment, per the brief's honesty rule 3.
5. **Performance:** the unified benchmark only (1344×768, 124 frames, full
   audio MP4), AnyFlow2 four-step and Pika H3 Flex six-step separately;
   report wall time, peak memory, quality, A/V sync against the 300→180→120→60 s
   ladder. Android CPU numbers in this document must not be extrapolated.
6. **Hardware coverage:** M3 Max (no TensorOps) must fall back to the BF16
   path; M5 Max exercises the TensorOps INT8 path. Confirm
   `h3_gpu_has_int8_mlp()` gating still holds.

Exact next command for a Mac operator (from the h3-metal checkout, after
merging `spark/r03/c`):

```sh
make -j && ./h3 --profile -d ./MiniMax-H3 -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 --steps 20 --layers 50 --reuse 1 \
  -o outputs/quant-parity.mp4
```

then the unified benchmark driver with 1344×768 / 124 frames.

---

## 8. Limitations

- Everything measured here is Android CPU, single-threaded scalar C. It is
  useful for relative format costs and correctness, not for Mac performance.
- ASan is NOT_TESTED (cannot start under proot); UBSan is clean.
- The H3 memory table covers DiT block weights only, not the full checkpoint.
- The Metal design is unverified; no shader file was added because it cannot
  be compiled in this environment.
- GGUF claims come from the `r06_te_gguf` branch, which is not merged into
  this worktree; they are quoted with the branch tip commit.
