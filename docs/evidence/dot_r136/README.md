# R136: target-size first-block repeated Metal comparison

The R135 native binary ran six real first DiT blocks at the target
1344x768x124 shape (39,781 packed rows), serially ordered
control 1, pages 1, pages 2, control 2, control 3, pages 3. Control
disables the two mapped I/O views; pages enables them. All runs use
the existing IQ1_S DiT, LoRA and TE Q4 setup with the six-knot recipe.
The component probe intentionally stops before block 1. It did not
produce a target-size MP4 or validate end-to-end quality.

| Arm | First-block DiT region, seconds | Median | Median process wall |
|---|---|---:|---:|
| control | 6.961, 6.987, 6.900 | 6.961 | 22.98 |
| pages | 6.661, 6.638, 6.726 | 6.661 | 22.70 |

Median DiT-region time fell 4.31% for this component. On each run:
5,407,008,768 bytes of the input upload and 10,213,238,784 bytes of
internal output readback were elided, zero fallback bytes. These
are cumulative copy counts, not saved peak memory. Largest sampled
process RSS was 23,700,914,176 bytes; highest physical footprint
9,128,420,208 bytes. Strata localhost health and macOS swap snapshots
were unchanged in each run.

Three sampled row hashes differ even within each arm. The inputs did
not freeze live text-encoder intermediates; the experiment does not
identify their source and does **not** establish target-size arithmetic
parity. R135 established exact 27-tap and native MP4 identity at the
smaller 256x256x22 replay; that MP4 remained visual FAIL. Do not
extrapolate this component speed result to full synthesis or quality.

```sh
for pair in 'control 1' 'pages 1' 'pages 2' 'control 2' 'control 3' 'pages 3'; do
  bash docs/evidence/dot_r136/replay.sh $pair || exit
done
python3 docs/evidence/dot_r136/compare.py
```

Set up .local-r135-bin/h3 using the R135 build recipe before replay.
Use fresh output directories. The next parity control freezes the text
and records actual inputs and output rows before attributing differences.
