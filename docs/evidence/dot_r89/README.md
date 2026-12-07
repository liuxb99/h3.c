# R89 — does a compact Pika pass acquire the given first frame?

Opt-in H3_PACKED_ANCHOR_AUDIT=1 captures only the actual preloaded
single-frame conditioning tensor after augmentation (at most 256 KiB;
24,576 B here) and unpacks it into the same channel/spatial order as the
video latent. When the native six-step re-noise sampler has gotten each
velocity, observe predicted x0 = sample − sigma × velocity before the next
noise draw. The existing samples/velocities, weights, scheduler, adapter,
decoder, and output are not touched. Log statistics only, no new latent
file. Prepared-run reconditioning disables the original immutable capture
to prevent reporting against stale references.

    bash docs/evidence/dot_r89/replay.sh my_run
    bash docs/evidence/dot_r89/collect.sh .local-r89-anchor-audit-my_run

Compare first-time-slice and last-time-slice x0 to the real condition,
and compare early-frame x0 to a half-canvas-shifted version of the same
condition (same order and scale, destructured spatial correspondence).
Cosines here measure aligned latent association, not identity or a
trained image pair score. Do not conclude that the network ignores the
condition: that requires a causal on/off experiment at fixed inputs.

## Result

Two independent starts, same model, prompt, seed, first frame and schedule.
Input-shape audit used all 6,144 entries of the aligned first-frame
condition. Initial latent cosine is −0.0091; the six aligned first-slice x0
cosines are approximately −0.064, −0.024, −0.047, −0.043, −0.059,
and −0.071 in both starts. Final aligned/shifted/last cosines are
−0.071 / −0.074 / −0.078; final relative L2 to the actual condition is
1.269. There is **no meaningful acquisition of aligned first-frame
structure** in this replay, before VAE decoding. This is descriptive:
not a supported claim about the absence or cause of conditioning influence.
Real velocities changed and all 2,304 sampled projection values matched
independent compact CPU in each start. Both true 256² 22-frame MP4 strips
were inspected at 0/5/11/16/21 and show patterned noise, **visual FAIL**.
Read-only health and swap are unchanged. First replay's post-run audit
was invoked separately; final replay exercises the entire script.
