# R107: first real packed DiT block at 1344×768×124

R106 used a synthetic estimate of 38,837 rows. Actual FL2VA generates
**39,781 rows**: 37,296 target video + 1,008 keyframe + 414 audio +
**1,063 text-presentation rows**. The target-sized Qwen vision pass
produces more conditioning rows than the low-canvas run; do not size
the target workspace from the 119-row low-canvas condition.

    bash docs/evidence/dot_r107/replay.sh block -bf16
    bash docs/evidence/dot_r107/replay.sh smoke

The target test uses actual IQ1_S DiT, native Q4 TE and all 208 existing
Pika LoRA pairs (no new weights). It runs actual initial FL2VA conditioning
and the *complete first* DiT block: AdaLN, packed QKV and normalized RoPE,
full exact attention, output projection, both MLP projections, SwiGLU,
and both residual gates. Q tiles attend every K/V row, including the
tail; 208 attention dispatches cover all 39,781 queries with 192 rows
per full tile. The command chain is submitted at named stage boundaries
for process measurements. The three sampled hidden rows are read as
BF16 after the final residual. The diagnostic exits intentionally with
a nonzero code before block 1, before the prediction head or even one
complete denoising step, with no target-size MP4.

| Milestone | Resident bytes | Physical footprint bytes |
| --- | ---: | ---: |
| Input | 18,462,441,472 | 5,341,641,008 |
| QKV/RoPE | 20,617,625,600 | 5,001,297,736 |
| Full SDPA | 20,618,002,432 | 5,023,039,304 |
| Out projection | 21,051,375,616 | 5,438,357,680 |
| FC1+SwiGLU | 23,327,080,448 | 8,855,783,184 |
| Residual | 24,467,685,376 | 8,856,341,056 |

33.09 s process wall, 15.995 s first-block region with synchronization
and diagnostics, 24,478,695,424 B maximum RSS and 9,062,081,464 B peak
physical footprint. Sampled first/middle/last row RMS 247.37073 /
151.78885 / 152.25548 (finite, not a correctness oracle). macOS
system-wide free metric stayed ≥91% in guard samples, Strata 8080
health bytes and swap unchanged. Failure of preliminary validation came
from using the float32 reader on a BF16 tensor; the fixed BF16 view
leaves model computation unchanged. No need to repeat that failed run.

At the tested shape the stage-boundary physical footprint grows about
3.18 GiB between output projection and FC1+SwiGLU, rather than at SDPA.
The existing packed FC1 float32 *projection* staging is already capped
at 22,020,096 B per tile. The full-sequence BF16 FC1 and SwiGLU
intermediates are separate from that cap. This suggests testing tiled
FC1→SwiGLU→FC2 liveness before increasing the number of active target
blocks. Resource/finite checks are not a trusted residual oracle or
visual validation, and cannot establish full six-step runtime.

The same binary with the probe **unset** produced a real 256×256×22
MP4 at 24 fps with six denoising steps and H.264/AAC. Opened actual
frames 0/5/11/16/21: multicolor fragments persist throughout; no
recognizable helmet, pilot, or continuous scene. **Visual FAIL**.
See the five-frame strip and exact measurements. Neither a full
target-resolution MP4 nor production readiness is claimed.
