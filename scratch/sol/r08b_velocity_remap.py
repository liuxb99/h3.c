#!/usr/bin/env python3
# R08b velocity cross-check in a SINGLE layout:
# hypothesis: engine dumps video_velocity in internal patchify-row layout
# (rows=(t,hp,wp) x cols=(c,dh,dw)); oracle dumps velocity in c-major [c][t][h][w].
# Remap engine patchify -> c-major prefix and compare bitwise/cos against oracle v.
import numpy as np

ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
AC = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
T, H, W, CH = 12, 16, 16, 24


def rd(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def rel(a, b):
    a, b = a.ravel()[:73728], b.ravel()[:73728]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def p2c(d):  # patchify rows (t,hp,wp)x(c,dh,dw) -> c-major [c][t][h][w]
    v = d[: 768 * 96].reshape(T, 8, 8, CH, 2, 2)
    return v.transpose(3, 0, 1, 4, 2, 5).reshape(CH, T, H, W)


def nr2c(d):  # rows (t,hp,wp)x(c,) single-col-per-pixel? (96=24 plain per-token c) -> c-major
    v = d[: 768 * 96].reshape(T, 8, 8, CH)
    return v.transpose(3, 0, 1, 2).reshape(CH, T, H, W)


v1 = rd(ORA + "step1_velocity_pred_16_16_12_26_1_f32.raw")
mr = rd(AC + "s0_model_raw_f32_73728x1_f32.raw")
pd = rd(AC + "s0_pred_f32_73728x1_f32.raw")
init = rd(AC + "step0_denoise_input_latents_73728x1_f32.raw")
after = rd(AC + "s0_latent_after_euler_f32_73728x1_f32.raw")

tests = [
    ("model_raw patchify->cmaj vs v1", p2c(mr), v1),
    ("model_raw 768x96(no dhdw) vs v1", nr2c(mr), v1),
    ("model_raw raw-buf vs v1 (identity)", mr, v1),
    ("pred patchify->cmaj vs v1", p2c(pd), v1),
    ("pred 768x96-no4 vs v1", nr2c(pd), v1),
    ("-pred patchify->cmaj vs v1", -p2c(pd), v1),
    ("init patchify->cmaj vs step1_noised", None, None),
]
for nm, a, b in tests:
    if a is None:
        continue
    print("%-38s cos=%+.6f rel=%.4f" % (nm, cos(a, b), rel(a, b)))
# also: after_euler consistency in patchify domain (x + 11/12 * which pred?)
from itertools import product
for nm, v in [("pred", pd), ("model_raw", mr), ("-pred", -pd)]:
    c = cos(init + (11.0 / 12.0) * v, after)
    print("engine euler closure x+11/12*%s: cos=%+.6f" % (nm, c))
