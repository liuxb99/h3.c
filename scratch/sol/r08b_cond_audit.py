#!/usr/bin/env python3
# Candidate (b) audit: conditioning-path comparison, same-layout, CPU-only.
import numpy as np
import json

ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
AC = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"


def rd(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def bf16(p):
    u = np.fromfile(p, dtype="<u2").astype(np.uint32) << 16
    return u.view(np.float32).astype(np.float64)


out = {}
v1 = rd(ORA + "step1_velocity_pred_16_16_12_26_1_f32.raw")
c1 = rd(ORA + "step1_cond_input_16_16_12_26_1_f32.raw")
c2 = rd(ORA + "step2_cond_input_16_16_12_26_1_f32.raw")
init = rd(AC + "step0_denoise_input_latents_73728x1_f32.raw")
after = rd(AC + "s0_latent_after_euler_f32_73728x1_f32.raw")
v2 = rd(ORA + "step2_velocity_pred_16_16_12_26_2_f32.raw") if False else None

out["oracle c1 vs v1"] = round(cos(c1, v1), 4)
out["oracle c1 vs init-prefix"] = round(cos(c1, init), 4)
out["oracle c1 vs after-prefix"] = round(cos(c1[: 24 * 2304] if c1.size > init.size else c1, after), 4)
out["oracle c2 vs after-prefix"] = round(cos(c2[: init.size], after), 4)
out["oracle c2 vs c1"] = round(cos(c2, c1), 4)
# c2 - c1 structure: is cond = model-internal adaLN vector? norms
out["norm c1"] = round(float(np.linalg.norm(c1)), 3)
out["norm c2"] = round(float(np.linalg.norm(c2)), 3)
out["norm v1"] = round(float(np.linalg.norm(v1)), 3)
out["c1 shape size"] = int(c1.size)
# engine condition embedding (bf16 22x5376) — correlate with x_t (video latents)?
e3w = bf16(AC + "e3_condition_w_gpu_22x5376_bf16.raw")
e3g = bf16(AC + "e3_condition_b_gpu_22x5376_bf16.raw")
e1 = bf16(AC + "e1_after_cond_22x5376_bf16.raw")
out["engine e3w size"] = int(e3w.size)
print(json.dumps(out, indent=1))
