# R90 — causal A/B of the first-frame DiT tensor lane

Use the same real first image, TE (including any image-derived context),
packed IQ1_S trunk, adapter, positional map, conditioning presence mask,
initial noise and six steps. In the diagnostic only, write zeros instead of
the augmented image tensor into the pre-existing image-condition rows.
Leave the reference tensor captured for measurement intact. This is not
a change of model, and does not turn all multimodal conditions off.
A/B debug output stores bounded first-frame slices of input/velocity/x0
to compare with initial latent exactly matched. No tensors are dumped
unless the opt-in diagnostics are invoked. Do not confuse a change in
velocity with successful response to face or object structure.

    bash docs/evidence/dot_r90/replay.sh with
    bash docs/evidence/dot_r90/replay.sh zero
    bash docs/evidence/dot_r90/collect.sh

## Result

Two real 256×256×22 H.264/AAC MP4s; sampled all five panels in each.
Both remain patterned noise without coherent identity or motion, **visual
FAIL**. The first step's sampled entire 6,144-element first slice was
bit-identical before evaluation. Zeroing the image tensor changed
5,974/6,144 sampled first-step velocity values: 7.28% relative L2.
The clean estimate changed 2.92% at step 0 and 5.77% at the final
step; final clean estimate cosine between conditions is 0.99834.
Neither replay produced meaningful aligned reference structure. The
DiT image tensor does contribute to the output under this intervention,
so a completely dead tensor lane is not consistent with the observed A/B.
This does not isolate all image conditioning or prove why the reference is
not reconstructible. Do not treat this as a quality or product improvement.
Independent sampled CPU checks exact after BF16 in both (2,304 samples
each). Read-only Strata health and swap unchanged. Video/slice binaries
remain local; reproducible commands and actual measurements are committed.
