#!/usr/bin/env python3
"""R08 schedule-dump comparison: engine-dumped te / dequantized W head /
bias / folded table vs numpy reconstruction from sidecar weights.
Locates the FIRST divergence among: sinusoidal->te MLP | convrot dequant |
linear fold."""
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

pi_w = load("time_embedder.proj_in.weight", np.float32, (5376, 256))
pi_b = load("time_embedder.proj_in.bias", np.float32)
po_w = load("time_embedder.proj_out.weight", np.float32, (2688, 5376))
po_b = load("time_embedder.proj_out.bias", np.float32)
q = load("blocks.0.adaln_proj.linear.weight", np.int8, (96768, 2688))
scale = load("blocks.0.adaln_proj.linear.weight_scale", np.float32, (96768, 1))
bias_bits = load("blocks.0.adaln_proj.linear.bias", np.uint16)

def bf_bits(x):
    x = np.asarray(x, np.float32)
    return ((x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)

def bf_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)

h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32)
H = h4.copy()
while H.shape[0] < GS:
    H = np.kron(H, h4).astype(np.float32)

teq = q.astype(np.float32) * scale
W = np.empty_like(teq)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    W[:, sl] = teq[:, sl] @ H.T
Wu = bf_bits(W * (1.0 / np.sqrt(GS)))
Wf = bf_f32(Wu)

def te_rows_bits(taus):
    times = np.asarray(taus, np.float32)
    idx = np.arange(128, dtype=np.float32)
    freq = np.exp(-np.log(np.float32(10000.0)) * idx / np.float32(128))
    angle = times[:, None] * freq[None, :]
    feats = np.concatenate([np.cos(angle), np.sin(angle)], 1)
    h = feats @ pi_w.T + pi_b[None, :]
    h = h / (1.0 + np.exp(-h))
    o = h @ po_w.T + po_b[None, :]
    of = bf_f32(bf_bits(o))
    return bf_bits(of / (1.0 + np.exp(-of)))

# ---- engine dumps ----
eng_te = np.fromfile(ENG + "/sched_te.raw", np.uint16).reshape(-1, 2688)
eng_w = np.fromfile(ENG + "/sched_w0_head_bf16.raw", np.uint16)
eng_b = np.fromfile(ENG + "/sched_b0_bf16.raw", np.uint16)
eng_tab = np.fromfile(ENG + "/sched_b0_table_head.raw", np.uint16)
print("eng_te rows:", eng_te.shape, "eng_tab:", eng_tab.size, "=", eng_tab.size // 96768, "rows of 96768")

# ---- 1. te match ----
TAUS = [1.0, 0.0, 0.9881306, 0.999, 0.9999999962, 0.0118694]
tb = te_rows_bits(TAUS)
for r in range(eng_te.shape[0]):
    d = (tb != eng_te[r][None, :]).sum(1)
    o = np.argsort(d)
    print(f"te row {r}: best tau={TAUS[o[0]]} miss={d[o[0]]}/2688 | 2nd tau={TAUS[o[1]]} miss={d[o[1]]}")

# ---- 2. bias ----
print("bias: exact", int((bias_bits == eng_b).sum()), "/", eng_b.size)

# ---- 3. W head ----
n_el = eng_w.size
Wrow = n_el // 2688
my_head = Wu[:Wrow].reshape(-1)
print("W head rows:", Wrow, "exact", int((my_head == eng_w[:Wrow * 2688]).sum()), "/", Wrow * 2688)

# ---- 4. fold table (engine te + engine W-sidecar) ----
# table = 3 tau x [span0|span1|span2] each 32256
etef = bf_f32(eng_te)
bfull = bf_f32(bias_bits)
def fold_bits_from(tef, Ws, bf):
    acc = np.repeat(bf[None, :], tef.shape[0], 0).astype(np.float32)
    for t in range(2688 // 16):
        s = slice(t * 16, (t + 1) * 16)
        acc = acc + tef[:, s] @ Ws[:, s].T
    return bf_bits(acc)
tab = eng_tab.reshape(3, 3, 32256)
for ti in range(3):
    for tag in range(3):
        sl = slice(tag * 32256, (tag + 1) * 32256)
        fb = fold_bits_from(etef[ti:ti + 1], bf_f32(Wu[sl]), bfull[sl])
        d = int((fb[0] != tab[ti, tag]).sum())
        print(f"fold tau{ti} span{tag}: miss={d}/32256")
