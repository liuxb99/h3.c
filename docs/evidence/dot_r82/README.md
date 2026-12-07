# R82 — one transient shared F32 input for the packed Metal stage

H3_PACKED_F32_UPLOAD_VIEW=1 converts BF16 activation values directly into a shared Metal buffer. The dispatcher retains that exact buffer for its synchronous GPU work instead of making a copied upload. The driver retains the original view through the CPU LoRA and audit readers, then releases it at stage end. A staged pointer must match the exact element count; a nested staging allocation is rejected. There is no larger retained high-water buffer, new weight or precision change, and the traditional caller-provided F32 input continues to work.

The same native pilot and bounded runtime audit as R80/R81 are used. R81's BF16 host view is also enabled; this adds the F32 upload change only. The logged bytes are a directly elided allocation and copy, not a peak RSS reduction or model quality proxy.

    bash docs/evidence/dot_r82/replay.sh
    H3_R80_OUT="$PWD/.local-r82-f32-view" bash docs/evidence/dot_r80/audit.sh

Actual native 256×256 H.264/AAC, 22 frames at 24 fps, 89.77 s, max RSS 28.092 GB and footprint 8.737 GB. Opened frames 0/5/11/16/21: visual patterns still noise, no pilot. **Visual FAIL.** Actual FC1 avoided an extra 15,160,320-byte F32 allocation and copy. Paired per-run packed arithmetic and post-adapter audit in runtime.txt. One measurement does not establish a speed or process peak reduction; startup and state differed. 8080 health byte-identical and no service control.
