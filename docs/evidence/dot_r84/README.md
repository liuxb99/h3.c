# R84 — projection-scoped packed LoRA staging

R83 sized packed linear F32 activation staging by token tile, but the adapter
read and expanded its A matrix, reread packed BF16 B, and allocated the same
scratch for every outer tile. The opt-in H3_PACKED_LORA_STAGE_REUSE=1 retains
exactly one A/B pair and its existing 192-row, 512-channel scratch across the
tiles of one projection. It releases all allocations before the next projection
and on any tile failure. The per-tile matmul, weight format, strength, tensor
rounding, RNG, and schedule are unchanged. No model file is modified and no
full precision trunk is created. The one-shot path remains the default.

The A/B replays use the same executable, local IQ1_S model, Q4 text encoder,
existing Pika FL2VA adapter, 448×256×22 at 24 fps, and six steps. They run
serially under the original resource and read-only Strata health guard.

    bash docs/evidence/dot_r84/replay.sh control
    bash docs/evidence/dot_r84/replay.sh reuse
    bash docs/evidence/dot_r84/collect.sh

The compact CPU oracle compares each process on its own captured live inputs;
this check is not a bit-identical whole-MP4 comparison across processes.
Runtime.txt records actual shape, health, resource and numeric evidence.

## Verdict

At the traced FC1, one source A/B staging operation now services six tiles.
Both MP4s have 22 frames and AAC; for each run 2,304 sampled post-adapter BF16
outputs exactly match the compact CPU oracle. Observed wall time was
141.57 s control versus 150.41 s reuse, so this is **not a speed win**.
Observed footprint was 10.77 GB versus 10.43 GB; one run each is insufficient
to establish a general process-memory reduction. The option stays off by default.
I inspected frames 0/5/11/16/21 of both clips; both remain colorful,
patterned noise with no coherent pilot or motion. **Visual FAIL.** Health and
swap captures are byte-identical before/after each run. 8080 was never changed.
