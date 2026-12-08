# R102 — actual 1344 × 768 × 124 Metal VAE / bounded output control

A real native Metal **component** test of the production-size VAE and mux,
not a Pika or DiT generation run. It encodes the existing first-frame
photo through the exact on-disk FL2VA video VAE and the center-crop
algorithm. It fills all 37 latent time slots with that one encoded latent,
then uses the real temporal-window decoder, overlapping spatial tiles,
and direct (bounded) writer from the engine. AAC is intentionally silence.
No model download, weight replacement, quant-model expansion, GUI,
production-process action, or second native Q4_K run.

```sh
bash docs/evidence/dot_r102/replay.sh "$PWD/.local-r102-replay"
python3 docs/evidence/dot_r102/verify.py .local-r102-replay
```

The guard uses the unchanged local Strata 8080 reply hash, 2-second
resource samples, 65% minimum preflight system free memory, an ongoing
55% free / 25-GiB sampled RSS floor/cap, and 960-second deadline.
The VAE named-buffer estimate is kept below 20 GiB independently of that
external guard; it does not approximate the true process total. Output
uses fixed 256-pixel spatial tiles (7×4) and up to 17 RGB24 frames per
write, followed by a final five-frame tail. The verifier reads back all
124 timestamps, stream dimensions, AAC type/silence and the eight
actual window counts. SHA and measured process peak are recorded.

Repeated *image* latents are not equivalent to a correctly encoded
constant video or disentangled motion latents. Temporally different
decoder positions can change the picture even though the input latent
is repeated. The recorded PSNR is absolute RGB against the preprocessed
original before lossy mux; it is not a synthesis quality score, motion
test, or guarantee of steady frames. The five render-strip tiles are
actual frames 0, 17, 62, 119 and 123; compare chunk starts with mid/tail.
The 1344×768×124 six-step synthesis target remains unverified.

Measured: 160.03 s, peak RSS 11,360,911,360 B (10.58 GiB), peak
physical footprint 11,051,148,024 B, minimum sampled system free 87%.
Seven full windows plus a five-frame tail; read-back confirms all 124
timestamps at 24 fps. Original helmet and orange LEDs are recognizable
in each of the five inspected frames. Mid and tail have perceptible
brightness changes and ghosting; repeated-still input has no real motion.
Pre-mux first-frame 37.92 dB, mid/tail samples 17.28/18.32 dB. Decoder
and mux transport pass; synthesized motion and visual continuity are
not a pass. The sixth, black tile is unused storyboard canvas, not
an encoded frame. Exact read-only 8080 health and swap before/after.
