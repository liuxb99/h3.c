# R134 — borrow the packed Metal graph's result without internal readback

The optional GGML bridge formerly copied the entire F32 projection
output into a second shared MTLBuffer after every graph. New
`H3_GGUF_GGML_OUTPUT_VIEW=1` allocates a page-aligned CPU-owned
result span for each graph slot and maps those pages into Metal via
GGML. After the synchronous graph call, the immediate host consumer
borrows that exact F32 address. This does not eliminate a copy to an
explicit caller-provided destination. View lifetime ends on the next
dispatch. Pointer identity, backend buffer, type, shape, contiguity
and byte span are enforced; no arbitrary backend address is
dereferenced. The weight path, math, default and call-site contract
are unchanged. Live recursive A/B is refused when borrowing.

First diagnostic correctly refused to dereference the backend's
ordinary tensor address, because GGML Metal advertises its buffer
types as non-host at the generic ABI. The new path explicitly owns
each borrowed allocation and maps it; the R126 control still
uses the original readback. No extra model/precision changes.

```sh
bash docs/evidence/dot_r134/build.sh
bash docs/evidence/dot_r134/replay.sh renoise
bash docs/evidence/dot_r134/replay.sh control
python3 docs/evidence/dot_r134/verify.py .local-r134-smoke-pages-renoise .local-r134-smoke-pages-control
```

Actual six-step native 256×256×22 A/B on the same IQ1_S/Q4 TE/Pika
source and fixed text fixture. All 27 tapped video/audio inputs,
raw headings, transitions and final video latent matched byte for
byte. Final real H.264/AAC MP4 and decoded frame hashes matched
exactly. This proves no change to the previously reviewed visual FAIL.

6,008 packed matmuls borrowed the result span, avoiding a total of
61,581,635,584 B of internal copy traffic (not peak savings). Actual
clock 56.70/58.41 s, DiT 45.541/47.669 s, view/control. Max RSS
30,184,685,568/30,165,647,360 B and physical footprints
10,750,155,168/10,774,108,336 B. One independent run per arm,
not a repeatable speed or RSS improvement claim. Verified unchanged
read-only 8080 health and system swap before/after.
