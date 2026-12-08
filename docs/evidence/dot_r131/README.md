# R131 — isolate packed execution from representation errors on real motion

The existing R80 packed row capture previously ran at step 0. Add one
explicit selected-knot option, defaulting to the original behavior.
Use R130's exact same moving input, frozen text, audio and anchor
frames. Collect eight activation rows across four projection classes
at blocks 0, 25 and 49, at knots 2 and 5. No original checkpoint tensor
is used to operate the engine: the independent offline oracle samples
only matched original local FL2VA rows and applies the identical LoRA.
Both native diagnostic videos are byte-identical to the untraced
actual R130 clips (including their established visual FAIL); capture
did not change these outputs.

```sh
bash docs/evidence/dot_r131/build.sh
for i in 2 5; do
  bash docs/evidence/dot_r131/replay.sh "$i"
  H3_R80_OUT="$PWD/.local-r131-smoke-locked-$i" bash docs/evidence/dot_r80/audit.sh
done
python3 docs/evidence/dot_r131/combine.py
```

An aggregate 4,608 actual projected values, each evaluated with the
same recorded activations. Packed Metal vs independently decoded
packed CPU relative L2 is **0.0091–0.0219%** over the 24 tested
operator/knot groups. Packed plus same adapter vs original FL2VA
sampled outputs: **14.92–59.40%**. The largest gap is first-block
FC2 at the late knot (59.4%); it also differs by 53.1% at the earlier
knot. Packed CPU/Metal agreement applies to the sampled operators,
not every Metal operation. Large matched original-weight discrepancies
make the compressed representation a stronger lead than an error
in the tested packed matmul itself; the experiment does not establish
which or how many changed projections cause end-to-end scene failure.

Only 4,128,768 original payload bytes were read per knot. No full model
expansion, no weight replacement, no Q4_K DiT, no Strata 8080 changes.
Health and swap were exact during each native run. Raw activations
and original weight samples are not in Git.
