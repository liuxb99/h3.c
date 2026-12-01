#!/usr/bin/env python3
"""R08: emulate the exact h3_linear_bf16 Metal kernel accumulation (bias-first
sequential FMA chain in ascending k, 16-wide tiles) for the AdaLN fold and
compare bit-exactly against the engine-dumped table head."""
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

q = load("blocks.0.adaln_proj.linear.weight", np.int8, (96768, 2688))
sc = load("blocks.0.adaln_proj.linear.weight_scale", np.float32, (96768, 1))
bias_bits = load("blocks.0.adaln_proj.linear.bias", np.uint16)

def bf_bits(x):
    x = np.asarray(x, np.float32)
    return ((x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)

def bf_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)

def linear_kernel_emu(in_bits, W_bits, bias_bits_row, cols):
    """in_bits: (rows,2688) u16; W_bits: (cols,2688) u16; returns (rows,cols) u16."""
    K = in_bits.shape[1]
    tiles = (K + 15) // 16
    in_f = bf_f32(in_bits).astype(np.float32)
    W_f = bf_f32(W_bits).astype(np.float32)
    accs = []
    for r in range(in_bits.shape[0]):
        acc = np.zeros(cols, np.float32)
        # bias-first
        acc = bf_f32(bias_bits_row[:cols]).astype(np.float32)
        te_ld = in_f[r].astype(np.longdouble)
        Wc_ld = W_f.astype(np.longdouble)  # (cols, K)
        for t in range(tiles):
            s = slice(t * 16, min((t + 1) * 16, K))
            prod = Wc_ld[:, s] * te_ld[s][None, :]  # (cols,16) exact
            for k in range(prod.shape[1]):
                acc = (acc.astype(np.longdouble) + prod[:, k]).astype(np.float32)
        accs.append(acc)
    return bf_bits(np.stack(accs))

eng_te = np.fromfile(ENG + "/sched_te.raw", np.uint16).reshape(3, 2688)
eng_tab = np.fromfile(ENG + "/sched_b0_table_head.raw", np.uint16).reshape(3, 96768)
bfull = bias_bits

h4 = np.array([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], np.float32)
H = np.array([[1.0]], np.float32)
while H.shape[0] < GS:
    H = np.kron(H, h4)
teq = q.astype(np.float32) * sc
Wu = np.empty((96768, 2688), np.float32)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    Wu[:, sl] = teq[:, sl] @ H.T / 8
W_bits = bf_bits(Wu)

COLS = 32256  # all columns of each span
for ti in range(3):
    for tag in range(3):
        sl = slice(tag * 32256, (tag + 1) * 32256)
        emu = linear_kernel_emu(eng_te[ti:ti + 1], W_bits[sl], bfull[sl], COLS)
        ref = eng_tab[ti, :COLS] if tag == 0 else eng_tab[ti, tag * 32256:tag * 32256 + COLS]
        d = int((emu[0] != ref).sum())
        print(f"tau{ti} span{tag}: mismatch={d}/{COLS}")
