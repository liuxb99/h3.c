# R124 — stage the native packed FFN SiLU as BF16 before multiplication

The [Pika-pinned Diffusers SwiGLU](https://github.com/huggingface/diffusers/blob/3a2f35d4efa4c059c8bfb3bc0d6c906264895c81/src/diffusers/models/activations.py#L135-L146)
uses separate SiLU and multiplication on BF16 matmul output. The
packed path's standalone Metal BF16 activation originally only
rounded the product. `H3_PIKA_SWIGLU_BF16_STAGE=1` rounds the
SiLU in registers before multiplication, without a buffer or dispatch
and without changing the existing gate/value order. It is opt-in;
the other native FP32, INT8 and specialized fused NAX functions are
unchanged. Both arms keep the R123 staged AdaLN setting, exact frozen
raw text and initial noise, installed IQ1_S, Q4 TE and Pika adapter.

```sh
bash docs/evidence/dot_r124/build.sh
bash docs/evidence/dot_r124/replay.sh renoise
bash docs/evidence/dot_r124/replay.sh control
python3 docs/evidence/dot_r124/audit.py .local-r124-smoke-locked-renoise
```

The independent CPU oracle on nine actual first-block rows matched
129,024/129,024 BF16 output lanes exactly; 33,874 lanes differ from the
older fused rounding formula using the same inputs. This checks the
actual native packed path, not all FFN kernels or math elsewhere.

Both arms produced actual 256×256 H.264/AAC 22-frame six-step outputs.
The control reproduces the R123 staged-AdaLN MP4 byte-for-byte. Text
before the refiner, packed video/audio inputs including both anchors,
and initial noise matched exactly. The active variant also runs in
the refiner, so the outgoing packed hidden features need not match.
First raw head changed by 0.8078% relative RMS and terminal latent
by 0.3327%. Staged versus control: 59.90 versus 59.19 s;
max RSS 30,188,961,792 versus 30,165,221,376 B; peak footprint
10,707,196,320 versus 10,702,903,496 B. The exact 8080 health and
swap snapshots match all runs; Strata untouched.

Actual staged frames 0/5/11/16/21 are still colored noise with no
recognizable pilot or visual continuity. **Arithmetic PASS, visual
FAIL.** More accurate arithmetic in these stages alone did not
restore the scene. Do not promote or run another full-size test
merely to validate this isolated change.
