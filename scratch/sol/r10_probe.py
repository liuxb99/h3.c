#!/usr/bin/env python3
# R10 final-head probe: bf16 emulation of the engine final head vs engine
# s0_model_raw tap on the AC dumps. Tries all plausible row windows and
# norm/mod variants; prints sorted cosines.
import numpy as np, os
D = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
W = "/Volumes/SSD2T/tmp/h3_r08_emu/"

def rd(path, shape=None, dtype=np.float32):
    a = np.fromfile(path, dtype=dtype).astype(np.float64)
    return a.reshape(shape) if shape else a

raw = rd(D + "s0_model_raw_f32_73728x1_f32.raw", (768, 96))
Wm  = rd(W + "final_layer_video_out_weight.f32.raw", (96, 5376))
wb  = rd(W + "final_layer_video_out_bias.f32.raw")
nw  = rd(W + "final_layer_norm_weight.f32.raw")
hid = np.fromfile(D + "b49_s0_block_out_920x5376_bf16.raw", dtype=np.uint16)
hf = (hid.astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(920, 5376)

print("raw |row| mean:", float(np.linalg.norm(raw, axis=1).mean()),
      "W |row| mean:", float(np.linalg.norm(Wm, axis=1).mean()))
print("hf |row| mean (vid slice):", float(np.linalg.norm(hf[152:920], axis=1).mean()))

def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(axis=1, keepdims=True) + eps) * w

res = []
for rs, re_ in [(152, 920), (22, 790), (0, 768)]:
    xn = hf[rs:re_]
    for norm, eps in [(False, 0.0), (True, 1e-5), (True, 1e-6), (True, 0.0)]:
        v = rms(xn, nw, eps) if norm else xn
        out = v @ Wm.T + wb
        res.append(((rs, re_), norm, eps, cos(out, raw)))
res.sort(key=lambda t: -abs(t[3]))
for r in res[:12]:
    print("rows=%-9s norm=%-5s eps=%-6g cos=%.6f" % r)
