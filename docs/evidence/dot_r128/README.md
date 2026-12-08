# R128 — last-knot cross-check using actual moving source and anchors

Uses the validated R127 tail-padded native VAE latent of a moving clip.
Unlike R125's repeated still, this uses different corresponding first
and last decoded frames as anchors, short matching prompt, and live
Q4 TE rather than the prior still-case text fixture. Noise comes from a
real native seed draw, stereo audio from the separately captured
R126 pre-final latent; no claim of matched observed audio. A real
IQ1_S six-step engine is evaluated at only its last knot for this
measurement; none of the previous five steps are run. This is not
independent generation from pure noise.

```sh
bash docs/evidence/dot_r126/build.sh
bash docs/evidence/dot_r128/prepare.sh
bash docs/evidence/dot_r128/replay.sh renoise
python3 docs/evidence/dot_r125/audit.py .local-r128-input .local-r128-smoke-locked-renoise
bash docs/evidence/dot_r128/decode.sh
python3 docs/evidence/dot_r128/review.py .local-r128-teacher-decode \
  .local-r127-motion/observed.mp4 .local-r128-smoke-locked-renoise/matched.mp4
```

The supplied video/audio tensors match actual engine inputs byte for
byte. Final formula error ≤1.19e-7. The last-head cosine to the known
noise correction is +.0147 (R125 still −.0520). Latent RMS worsens
.49882→.51760 (+3.76%); sign reversal offline is worse at .52170.
But direct-decode RGB pixel PSNR slightly improves at all three actual
samples against the source, 16.408/17.479/17.180 →
17.144/17.976/17.907 dB, and against the unnoised direct decode as well.
These metrics disagree because the nonlinear decoder does not weight
all latent deviations equally. In the five-row actual sheet, noisy
input and prediction both show the existing pilot motion with heavy
chroma noise; they are not acceptable footage.

Actual 256×256 H.264/AAC 22 frames: 18.69 s, max RSS
30,161,010,688 B, peak footprint 10,701,248,712 B. Direct VAE
diagnostic 5.17 s. Exact read-only 8080 and swap for both. This result
does not support a global sign fix or prove quantization is the cause.
No model change/download, no Q4_K DiT, no production action.
