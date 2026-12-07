# R62: packed whole-adapter execution, visual FAIL

On the Mac M5 Max, the opt-in activation-space path validated 208 Pika
adapter targets on 3.64 GiB resident IQ1_S weights. It ran 200 backbone
targets at every one of six steps plus eight refiner targets once: 1,208
actual low-rank updates. BF16 is used in bounded activation tiles and in
compressed adapter factors, not to expand the base model. Accelerate CPU
performs low-rank residual stages; this is not a full Metal adapter kernel.

The 448x256, 22-frame, six-step result is genuine H.264/AAC, 135.59 s
wall time, 10,414,262,368 B peak physical footprint (RSS high-water
18,118,295,552 B, reported separately). The inspected first, middle, last
frames are colored geometric noise with no recognizable bridge or scene.
This was a text-only pilot, not the production Ref2VA recipe. The
whole adapter is exercised, but Pika quality is not proven. The default
engine remains unchanged. Strata 8080 health was unchanged, swap did not
increase; no service operations or model download.

See reproduce.sh for commands and coverage.json for ordered proof. Run
from this independent worktree using the existing adapter and R59 cond
cache; choose a new empty output path before repeating. Next test the
production reference/conditioning contract while retaining packed weights.
