#!/usr/bin/env python3
"""R08: identify the engine's actual uploaded AdaLN weight form by comparing
the dumped bf16 head against candidate dequant recipes."""
import json
import numpy as np

SC = "/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors"
ENG = "/Users/cyliu99/AI/h3c_mac_20261125/h3c/docs/evidence/h3_r08_scheddump_AC_20261201"
GS = 64

f = open(SC, "rb")
n = int.from_bytes(f.read(8), "little")
hdr = json.loads(f.read(n))
BASE = 8 + n

def load(name, npdt, shape=None):
    e = hdr[name]
    f.seek(BASE + e["data_offsets"][0])
    nb = e["data_offsets"][1] - e["data_offsets"][0]
    a = np.frombuffer(f.read(nb), npdt)
    return a.reshape(shape) if shape else a

q = load("blocks.0.adaln_proj.linear.weight", np.int8, (96768, 2688))[:24]
scale = load("blocks.0.adaln_proj.linear.weight_scale", np.float32, (96768, 1))[:24]

def bf_bits(x):
    x = np.asarray(x, np.float32)
    return ((x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)

def bf_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)

h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32)
H = h4.copy()
while H.shape[0] < GS:
    H = np.kron(H, h4).astype(np.float32)

eng_full = bf_f32(np.fromfile(ENG + "/sched_w0_head_bf16.raw", np.uint16))
eng = eng_full[: 24 * 2688].reshape(24, 2688)

def stats(name, cand):
    c = np.asarray(cand, np.float32).reshape(24, 2688)
    ratio = np.divide(eng, c, out=np.full_like(eng, np.nan), where=np.abs(c) > 1e-12)
    good = np.isfinite(ratio) & (np.abs(c) > 1e-6)
    r = ratio[good]
    print(f"{name}: ratio med={np.median(r):.4f} p5={np.percentile(r,5):.3f} p95={np.percentile(r,95):.3f} exact={int((bf_bits(c) == bf_bits(eng)).sum())}/64512")

teq = q.astype(np.float32) * scale
stats("teq (plain scale, no rot)", teq)
stats("teq/8", teq / 8)
rot = np.empty_like(teq)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    rot[:, sl] = teq[:, sl] @ H.T
stats("rot@H.T", rot)
stats("rot@H.T/8 (my Wu)", rot / 8)
stats("rot@H", rot)
teq16 = teq.astype(np.float16).astype(np.float32)
stats("f16-rounded teq", teq16)
stats("f16-rounded teq /8", teq16 / 8)
rot16 = np.empty_like(teq)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    rot16[:, sl] = teq16[:, sl] @ H.T
stats("rot(f16 teq)/8", rot16 / 8)
stats("rot(f16 teq)", rot16)
# raw q only
stats("q raw int", q.astype(np.float32))
