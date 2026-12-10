# R04-C: W4A8 integration skeleton, weight repack tool and parity tests

Owner: quant (`spark-mac-r03`)
Worktree: `mac-metal/wt/c`, branch `spark/r04/c`
Base: `58c406b` (R03-E2 integration merge). Engine claims below are against
that branch unless a file is named.
Sources: `docs/spark/R03_QUANT.md` (block dequant reference) and
`docs/spark/R03_METAL_BACKENDS.md` sections 4.3 / 6.2 (R03-B W4A8 prototype,
commit `efd18ecbeeb287964a1f8d9ff430ee7f9a72f631` on `spark/r03/b`).

## Verdict

- **Done here (Android, portable C):** W4A8 block format, streaming repacker
  for H3 safetensors and GGUF, fused reference matmul, engine hook behind
  `H3_SPARK_W4A8`, parity tests (2,687 checks, 0 failures, UBSan clean), a
  refined INT8-activation Metal prototype that passes the static lint, and
  measured Android CPU throughput.
- **BLOCKED on Mac:** Metal compilation and execution, and any Mac
  performance number. The engine hook runs the portable CPU reference only;
  the Metal kernel is not wired into the engine this round.

---

## 1. W4A8 format (canonical, shared by tool / engine / shader)

Defined in `h3_spark_w4a8.h`, implemented in `h3_spark_w4a8.c`.

- **Weights:** INT4 nibbles, two per byte, low nibble = even `k`.
- **Groups:** one FP32 scale and one UINT8 zero point per
  `(output row, group of G consecutive k)`, `G` a power of two, default 32.
  `groups = ceil(K/G)`; the last group may be short.
- **Dequant:** `w[n,k] = (q[n,k] - zero[n,k/G]) * scale[n,k/G]`.
- **Activations (A8):** INT8 per row with one FP32 scale, the same scheme
  h3.c already uses (`h3_quantize_bf16_int8_rows`, `h3_shaders.metal:1320`).
- **Fused product:** `Y[m,n] = a_scale[m] * Σ_g scale_w[n,g] *
  (Σ_{k∈g} a8[m,k]*(q[n,k]-zero[n,g]))`. The inner sum is INT32, so the
  weight is decoded one group at a time and never expanded.

This matches the R03-B prototype's packed/nibble/zero-point layout
(`tests/metal/dequant_ref.h`) with two deliberate changes: FP32 instead of
FP16 group scales (the container's source of truth; the shader may narrow on
upload), and INT8 instead of BF16 activations (hence W4A8).

---

## 2. Weight repack tool

`tools/w4a8_repack/repack.c` (+ `Makefile`).

### Inputs

- **Safetensors** shards: `F32`, `F16`, `BF16` tensors, read from the header's
  `data_offsets`; shapes are flattened to `rows x columns` (last dim = K).
- **GGUF** v1-v3: `F32`, `F16`, `BF16`, `Q8_0` tensors; GGUF dims are
  fastest-first, so `dims[0] = K`. Other GGML types are reported and either
  skipped (`--skip-unsupported`) or fail.
- Multiple `--input` files are scanned into one manifest; `--tensor NAME`
  filters (repeatable).

### Streaming and memory

The tool never loads a tensor, let alone the model, as FP16/FP32:

1. Pass 1 reads only headers/metadata and builds the tensor list and the
   output offsets (each region 256-byte aligned).
2. Pass 2 processes **one row at a time** with `pread`: decode one source row
   (≤ K×4 bytes, 28 KiB at K=7168), quantize it into the row's nibbles, write
   the packed row, and accumulate the error/checksum. Only the per-tensor
   scale/zero arrays (rows×groups×(4+1) bytes, ~24 MB for the largest H3 fc1
   at G=32) are buffered; nothing is expanded to FP16.

### Integrity checks

- Safetensors/GGUF shape × dtype size must equal the declared byte range and
  lie inside the file.
- Non-finite source values fail the tensor unless `--allow-nonfinite`
  (then they are zeroed and counted).
- Per-tensor RMS relative error is reported and gated by
  `--max-rel-error` (default 0.10).
- Each tensor's FNV-1a checksum over `packed || scales || zeros` is stored in
  the container header and **re-read from disk and verified** after writing
  (`--no-verify` to skip).
- The reader validates magic/version, shape↔region-size consistency,
  256-byte alignment, non-overlap and file bounds before any tensor is used
  (`h3_w4a8_validate_manifest`), and re-checks each tensor checksum on load.

### Output container (`H3W4A8` v1)

16-byte header (magic, version, tensor count) + 200-byte entries
(`name[128]`, shape, group, offsets, region sizes, checksum), followed by
256-byte-aligned packed/scales/zeros regions. Little-endian on disk.

### Dry run

`--dry-run` prints the per-tensor plan (name, rows × columns, source dtype,
packed/scales bytes) and the total size, and writes nothing. `--manifest
out.json` writes the per-tensor manifest with checksums and error statistics.

---

## 3. Engine integration (`H3_SPARK_W4A8`)

Compile-time guard, **default off**:

```make
make H3_SPARK_W4A8=1   # CFLAGS += -DH3_SPARK_W4A8; LIB_C += h3_spark_w4a8.c
```

When off, none of the new code is compiled and `h3_spark_w4a8.o` is not part
of `LIB_OBJ`. Verified here by compiling `h3_dit.c` both ways and diffing the
generated assembly: **the only difference is the `.file` directive**; the
guard-off code is otherwise byte-identical to `HEAD`.

What the guard adds (`h3_dit.c`):

- `h3_w4a8_mlp` + `w4a8_loaded` per DiT block (line 53), and a container
  `FILE*`/manifest on the DiT (line 192).
- Load in `load_core` (line 1285): if `H3_SPARK_W4A8_FILE` is set, open and
  validate the container once, then load
  `blocks.N.mlp.fc1.weight` / `fc2.weight` per block.
- A reference MLP branch (line 2038), taken only when both the block is
  loaded and `H3_SPARK_W4A8_REF` is set: read `hidden` BF16 from the GPU
  tensor, run `h3_w4a8_mlp_forward_ref` (SwiGLU between the two fused
  matmuls), write the BF16 result back. Otherwise the existing BF16/INT8
  branches run unchanged.
- Free/close in `free_block` (line 574) and `h3_dit_free` (line 3105).

This is a correctness skeleton for Mac parity, not a fast path: the CPU
reference does O(M·N·K) scalar work and the upload/download crosses the GPU
boundary. The production path is the Metal kernel.

Environment:

| Variable | Meaning |
| --- | --- |
| `H3_SPARK_W4A8_FILE` | path to the `H3W4A8` container |
| `H3_SPARK_W4A8_REF` | enable the CPU reference MLP branch |

---

## 4. Parity tests

`tests/test_spark_w4a8.c` (portable; `make -C tools/w4a8_repack test` or
`make h3_w4a8_tests && ./h3_w4a8_tests`):

- **Quantize/dequantize:** groups 16/32/64, K = 32/37/45/64/100/256 (tail
  groups, odd K), huge (1e30) and denormal (1e-30) ranges, constant positive,
  constant negative and all-zero rows; per-element error ≤ 0.51 × group scale.
- **Activation quantization:** range, rounding bound, all-zero row.
- **Fused matmul vs exact double oracle:** the same quantized operands, no
  float accumulation; tolerance 2e-6 relative. Shapes: 3×7×45 G16 (tail),
  5×9×64 G32, 2×6×100 G64 (tail group), 4×8×128 G32 with scale extremes and
  zero rows, 1×5×256 G32.
- **End-to-end vs float reference (the "BF16 path" analogue):** RMS relative
  error 0.030-0.095 and max absolute ≤ output RMS across those shapes. Max
  *relative* error is unbounded near zero outputs, which is why the gate uses
  the absolute/RMS form; the printed values are 0.4-13.2.
- **Container:** write/read header, structural validation, tensor load with
  checksum, corruption of a payload byte (load must fail), corruption of a
  manifest field (validation must fail).
- **MLP skeleton:** `h3_w4a8_mlp_forward_ref` against a double reference at
  2e-5.

Results on this phone:

```
2687 checks, 0 failures
2687 checks, 0 failures   (-fsanitize=undefined)
2687 checks, 0 failures   (-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror)
```

AddressSanitizer is NOT_TESTED here: it cannot reserve shadow memory under
proot.

---

## 5. Metal kernel refinement

New file `shaders/spark/h3_linear_w4a8_int8_bf16.metal` (the R03-B
`h3_linear_w4a8_bf16.metal` is kept unchanged as the BF16-activation
prototype). Refinements:

- INT8 activations plus a per-row FP32 activation scale, applied in the
  epilogue so the MMA operand is the exact integer value.
- FP32 group scales (matches the container), FP32 zero-point conversion.
- Explicit short-final-group clamp and the documented host contract
  (even K, K may be a non-multiple of G).
- Same 64×64×32 tile, 28,160 B threadgroup memory, 8 buffers, unique indices.

Static lint (`python3 tests/metal/lint_shaders.py`):

```
h3_linear_w4a8_int8_bf16.metal:h3_linear_w4a8_int8_bf16: threadgroup 28160 B, 8 buffers
all shader checks passed
```

**This is not a compile result.** No Metal toolchain exists on this host; the
lint only checks structure, constants, buffer indices and the threadgroup
budget.

---

## 6. Measurements (Android CPU)

Host: Ubuntu 24.04 proot on the Android phone, Qualcomm Oryon-class ARMv8
(implementer `0x51`, part `0x001`, 4 cores visible, max 3.53 GHz), 11 GiB RAM,
Adreno 830. GCC `-O3 -std=c11`, single thread, scalar C.

Repack core (`h3_w4a8_quantize_row`, 1,024 × 7,168 source rows):

| Group | Seconds | Source MB/s | Packed MB/s | Saturated nibbles |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.0813 | 344.3 | 69.9 | 6,144 |
| 32 | 0.0811 | 345.4 | 56.7 | 3,072 |
| 64 | 0.0694 | 403.5 | 58.3 | 3,072 |

Repack tool end-to-end (14.0 MiB BF16 safetensors tensor, G=32, with read-back
verification): 0.26 s wall, 4.59 MiB output.

Fused reference matmul (`h3_w4a8_matmul_ref`):

| M | N | K | G | Seconds | GFLOP/s | Packed MiB | bits/weight |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3584 | 5376 | 32 | 0.0530 | 0.728 | 12.06 | 5.25 |
| 4 | 3584 | 5376 | 32 | 0.0610 | 2.529 | 12.06 | 5.25 |
| 4 | 3584 | 5376 | 16 | 0.0738 | 2.089 | 14.93 | 6.50 |
| 4 | 3584 | 5376 | 64 | 0.0569 | 2.711 | 10.62 | 4.62 |
| 8 | 1024 | 2048 | 32 | 0.0087 | 3.868 | 1.31 | 5.25 |

Reusing one decoded group across M activation rows is what lifts M=1 to M=4
from 0.73 to 2.53 GFLOP/s. Group 64 is fastest per FLOP (fewer scale loads),
group 16 most accurate. These are phone CPU numbers and must not be
extrapolated to Mac.

---

## 7. Mac parity command (one format at a time)

On the Mac checkout of this branch:

```sh
# 1. Portable tests first (no Metal needed).
make h3_w4a8_tests && ./h3_w4a8_tests          # expect "2687 checks, 0 failures"

# 2. Build the engine with the guarded path.
make clean && make -j H3_SPARK_W4A8=1

# 3. Repack one DiT block's MLP (replace the shard paths with real ones).
./spark-w4a8-repack \
  --input MiniMax-H3/transformer/diffusion_pytorch_model-00001-of-*.safetensors \
  --tensor blocks.0.mlp.fc1.weight --tensor blocks.0.mlp.fc2.weight \
  --output /tmp/block0-g32.w4a8 --group-size 32 --manifest /tmp/block0-g32.json

# 4. Run the reference MLP branch and compare with the BF16 path.
H3_SPARK_W4A8_FILE=/tmp/block0-g32.w4a8 H3_SPARK_W4A8_REF=1 \
  ./h3 --profile -d ./MiniMax-H3 -p "A red fox walks through fresh snow." \
  --width 512 --height 512 --frames 22 --steps 20 --layers 1 --reuse 1 \
  -o outputs/w4a8-g32.mp4
```

Numeric tolerance for the parity run: per-element W4A8 vs BF16 MLP output
must satisfy max absolute error ≤ output RMS and RMS relative error ≤ 0.15
(the same gates the portable suite uses; measured 0.030-0.095 here). At the
video level require latent cosine ≥ 0.995 against the BF16 run and no visible
change in the decoded frames. Repeat with `--group-size 16` and `64`, one
container per run. If the Metal kernel is enabled later, compare its output
against `H3_SPARK_W4A8_REF=1` on the same container (exact for INT8, ≤2e-6
for the dequantized operands).

---

## 8. Limitations

- No Metal compilation, no Mac execution, no Mac performance data. The Metal
  prototype is linted, not compiled.
- The engine hook is a CPU reference behind two environment variables; it is
  not a production path and does not use the Metal kernel.
- Measurements are single-threaded scalar C on an Android phone.
- The repack tool supports F32/F16/BF16 safetensors and F32/F16/BF16/Q8_0
  GGUF sources; other GGUF types are skipped or rejected, not silently
  converted.
- ASan is NOT_TESTED (proot limitation); UBSan is clean.
