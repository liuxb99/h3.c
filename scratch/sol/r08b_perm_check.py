#!/usr/bin/env python3
# Deterministic: is the shared byte sequence invariant under the c-major->patchify
# permutation? Test explicitly.
import glob
import numpy as np

ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
AC = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
INJ = "/Volumes/SSD2T/tmp/h3_r02_dumps/inject/"
T, H, W, CH = 12, 16, 16, 24


def rd(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def remap_c2p(d):  # interpret d as c-major [c][t][h][w] 24ch -> patchify rows (t,hp,)x(c,dh,dw)
    v = d[: CH * T * H * W].reshape(CH, T, H, W)
    return v.reshape(CH, T, 8, 2, 8, 2).transpose(1, 2, 4, 0, 3, 5).reshape(768, 96)


def remap_o2p(d):  # interpret d as rows (t,hp,wp)x(c,dh,dw) -> c-major
    v = d[: 768 * 96].reshape(T, 8, 8, CH, 2, 2)
    return v.transpose(3, 0, 1, 4, 2, 5).reshape(CH * T * H * W)


g = glob.glob(AC + "step0_denoise_input_latents*")
eng = rd(g[0])
sd = rd(INJ + "sd_full26.raw")
inj24 = rd(INJ + "h3_video24.raw")
noisy = rd(ORA + "step1_noised_input_16_16_12_26_1_f32.raw")
print("A eng vs sd26 prefix (identity)      : %+.6f" % cos(eng, sd))
print("B eng vs inj24 (identity)            : %+.6f" % cos(eng, inj24))
print("C eng vs noisy prefix (identity)     : %+.6f" % cos(eng, noisy))
print("D remap_c2p(eng) vs remap_c2p(noisy) : %+.6f  [permutation-invariance check]"
      % cos(remap_c2p(eng), remap_c2p(noisy)))
print("E remap_o2p(eng) vs noisy prefix     : %+.6f" % cos(remap_o2p(eng), noisy))
print("F eng vs remap_c2p(noisy)            : %+.6f" % cos(eng, remap_c2p(noisy).ravel()))
# byte-level: does sd26 prefix equal noisy prefix bitwise?
print("G bitwise equal eng[:n]==noisy[:n]   : %.4f"
      % float((np.fromfile(g[0], dtype=np.float32) == np.fromfile(ORA + "step1_noised_input_16_16_12_26_1_f32.raw", dtype=np.float32)[:73728]).mean()))
