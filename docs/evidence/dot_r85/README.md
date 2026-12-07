# R85 — bounded same-input Q4_K control (no alternative generation)

Run after the real R84 control and reuse MP4 jobs:

    bash docs/evidence/dot_r85/replay.sh

Use the two existing sets of exact live inputs at the first step, eight
tokens per operator in blocks 0/25/49. Read only requested packed rows
from the existing local pruned Q4_K, compare to the mapped original FL2VA
BF16 source rows and to captured Metal IQ1_S projections, applying the same
local LoRA to both CPU counterfactuals before BF16 rounding. Layout is
checked using alternate QKV channels then measured on held-out channels.
All three blocks select plain thirds: ~7.29–7.64% relative row-weight L2,
versus ~136–144% for the wrong per-head order.

Post-adapter paired relative L2 over the measured channels was roughly
15.70–53.68% for native compact IQ1_S versus original, and 2.11–12.70%
for the offline Q4_K counterfactual versus original. Q4_K was lower for
all 12 measured operators in both runs. Block 0 FC2: ~49.25→12.70%;
block 25 FC2: ~53.5→8.1%. This makes quantization a high-value variable
to isolate, not a proven explanation for all visual failure.

Per run: 1,596,672 bytes of packed Q4_K read (hash recorded for these rows,
not for the entire GGUF), 4,128,768 original source bytes and 33,122,304
adapter bytes. 6.43/6.81 s, 227,049,472/225,640,448 B peak resident bytes.
No alternate generation, VAE or TE run, weight install/swap, service change,
or full dequantization. R84 generated videos remain the visual evidence
for IQ1_S only, visual FAIL. Q4_K visual status is NOT_RUN.
