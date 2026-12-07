# R79 — same matched compact FL2VA, wider canvas

The R78 control's 256×256 canvas is far smaller and squarer than the intended 1344×768. R79 changes only width, to 448 pixels, preserving the 256 short edge, native 22-frame duration, matching weights and local adapter, prompt, seed, Q4 TE, and six-step schedule. This tests sensitivity to aspect and token-grid width together, not whether the upstream training-resolution requirement has been met. The fixed first-frame stretch follows current engine behavior. This is an isolated pilot, not a resolution-success claim. Serial execution, preflight memory >=65% free, ongoing runtime guard >=50% and <=30 GiB sampled RSS, read-only Strata health.

    bash docs/evidence/dot_r79/replay.sh

Actual Mac native six-step video: 448×256 H.264/AAC, 22 decoded frames at 24 fps. Wall 138.32 s, maximum RSS 28,241,248,256 bytes, physical footprint 10,641,085,296 bytes. Opened all five sampled frames (0, 5, 11, 16, 21): still chromatic pattern noise, no recognizable pilot or motion to judge. **Visual FAIL**; a wider low-resolution canvas did not recover the reference. Strata health unchanged; no service control. These results do not justify spending on a full-size pass before another quality variable is isolated.
