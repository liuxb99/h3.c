#!/usr/bin/env python3
# R08g: positional comparison, oracle-semantics fold vs engine dump.
# fold[o] = bf16_rne( f32(bf16(W[o,:])) @ te + bf16(bias) ), te = table lerp(f32).
# Variants: te {table, silu(table), engine-MLP(32768->512->8)}, post_silu {no,yes},
# engine MLP emulated exactly (f32 linear + bf16 casts as in h3_dit_schedule.c).
import sys
import numpy as np

CACHE = "/Users/cyliu99/.hermes/cache/scratch"
GGUF = "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
H = 5376

Wf = np.load(CACHE + "/r08_Wf32.npy")      # (8, 96768) f32  (f16-exact)
Bf = np.load(CACHE + "/r08_Bbf16.npy")     # (96768,) bf16 bits
Tt = np.load(CACHE + "/r08_T.npy")         # (8, 1025) f32
Wb = np.load(CACHE + "/r08_Wbf16.npy")     # (8, 96768) bf16 bits
Wb_f32 = Wb.astype(np.uint16).astype(np.uint32) << 16
Wb_f32 = Wb_f32.view(np.float32).astype(np.float32).T.copy()  # (96768, 8)

bias_f32 = (Bf.astype(np.uint32) << 16).view(np.float32).astype(np.float32)

def bf16_bits(x):
    b = x.astype(np.float32).view(np.uint32)
    r = b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)

def te_table(t):
    # grid 1025; replicate engine/oracle lerp. Engine prepare_rows: idx = round(t*1024)?
    # try floor + frac (oracle style):
    g = 1024.0
    x = t * g
    i = min(int(np.floor(x)), 1023)
    frac = np.float32(x - i)
    lo = Tt[:, i]; hi = Tt[:, i + 1]
    return (lo + (hi - lo) * frac).astype(np.float32)

def te_table_rn(t):
    x = t * 1024.0
    i = int(np.rint(x))
    if i == x:
        return Tt[:, i].astype(np.float32)
    lo = np.floor(x).astype(int); hi = lo + 1
    frac = np.float32(x - lo)
    return (Tt[:, lo] + (Tt[:, hi] - Tt[:, lo]) * frac).astype(np.float32)

# --- engine MLP te: load proj weights (f16 basis, f32 materialize + bf16 upload) ---
def load_gguf_tensor(name, want_dt):
    f = open(GGUF, "rb")
    f.read(4); f.read(4)
    nt = int.from_bytes(f.read(8), "little")
    nkv = int.from_bytes(f.read(8), "little")
    for _ in range(nkv):
        kl = int.from_bytes(f.read(8), "little"); f.read(kl)
        ty = int.from_bytes(f.read(4), "little")
        sz = {0:1,1:4,3:8,4:4,5:8,6:16,7:1,8:2,9:4,10:8,11:8,12:8,13:1}
        if ty == 2:
            sl = int.from_bytes(f.read(8), "little"); f.read(sl)
        else: f.read(sz[ty])
    for _ in range(nt):
        nl = int.from_bytes(f.read(8), "little"); nm = f.read(nl).decode()
        nd = int.from_bytes(f.read(4), "little")
        dims = tuple(int.from_bytes(f.read(8), "little") for _ in range(nd))
        dt = int.from_bytes(f.read(4), "little")
        off = int.from_bytes(f.read(8), "little")
        if nm == name:
            n = int(np.prod(dims))
            f.seek(f.tell() - (8 * nd + 4 + 8) - nl + nl)  # unused, keep simple below
            ds = None
            # compute data start: reread header length properly
            return dims, dt, off, n
    return None

# data start via first tensor offset alignment: parse fully once
def parse():
    f = open(GGUF, "rb")
    f.read(4); f.read(4)
    nt = int.from_bytes(f.read(8), "little")
    nkv = int.from_bytes(f.read(8), "little")
    for _ in range(nkv):
        kl = int.from_bytes(f.read(8), "little"); f.read(kl)
        ty = int.from_bytes(f.read(4), "little")
        sz = {0:1,1:4,3:8,4:4,5:8,6:16,7:1,8:2,9:4,10:8,11:8,12:8,13:1}
        if ty == 2:
            sl = int.from_bytes(f.read(8), "little"); f.read(sl)
        else: f.read(sz[ty])
    items = {}
    for _ in range(nt):
        nl = int.from_bytes(f.read(8), "little"); nm = f.read(nl).decode()
        nd = int.from_bytes(f.read(4), "little")
        dims = tuple(int.from_bytes(f.read(8), "little") for _ in range(nd))
        dt = int.from_bytes(f.read(4), "little")
        off = int.from_bytes(f.read(8), "little")
        items[nm] = (dims, dt, off)
    return items, f.tell()

ITEMS, DS = parse()

def load(name):
    dims, dt, off = ITEMS[name]
    f = open(GGUF, "rb")
    n = int(np.prod(dims))
    f.seek(DS + off)
    if dt == 1: a = np.frombuffer(f.read(n*2), np.float16)
    elif dt == 0: a = np.frombuffer(f.read(n*4), np.float32)
    elif dt == 17: a = None  # bf16? ggml BF16=? unknown; handle only f16/f32 here
    else: raise SystemExit("dtype %d for %s" % (dt, name))
    return a.reshape(dims)

P = load("model.diffusion_model.time_embedder.proj_in.weight")   # (5376, 256) f16
Pi = load("model.diffusion_model.time_embedder.proj_in.bias")
Q = load("model.diffusion_model.time_embedder.proj_out.weight")  # (8, 5376) f16
Qi = load("model.diffusion_model.time_embedder.proj_out.bias")
print("MLP weights:", P.shape, Pi.shape, Q.shape, Qi.shape, P.dtype)

P32 = P.astype(np.float32); Pi32 = Pi.astype(np.float32)
Q32 = Q.astype(np.float32); Qi32 = Qi.astype(np.float32)

def sinusoidal(t):
    half = 128
    f = np.exp(-np.log(10000.0) * np.arange(half, dtype=np.float32) / np.float32(half - 1))
    ang = np.float32(t) * f
    return np.concatenate([np.cos(ang), np.sin(ang)]).astype(np.float32)

def te_mlp(t):
    x = sinusoidal(t)
    h = (P32 @ x + Pi32).astype(np.float32)
    h = (h / (1.0 + np.exp(-h))).astype(np.float32)      # silu f32
    o = (Q32 @ h + Qi32).astype(np.float32)
    return to_f32_from_bf16(bf16_bits(silu_bf16_f32(bf16_bits(o))))

def silu_bf16_f32(out_bits):
    x = to_f32_from_bf16(out_bits)
    return np.float32(x / (1.0 + np.exp(-x)))

def to_f32_from_bf16(bits):
    return ((bits.astype(np.uint32) << 16).view(np.float32)).astype(np.float32)

def fold(te, post_silu):
    m = Wb_f32 @ te + bias_f32          # (96768,) f32
    if post_silu:
        m = m / (1 + np.exp(-m))
    return bf16_bits(m)

# dump
raw = open(DUMP, "rb").read()
RS = 2 * 32256
rows = [np.frombuffer(raw[i*RS:(i+1)*RS], np.uint16).reshape(6, H) for i in range(len(raw)//RS)]
print("dump rows:", len(rows))

TS = [0.0, 0.999, 1.0, 0.9881306, 0.0118694]
variants = []
for t in TS:
    variants.append(("table_t%.4f" % t, fold(te_table(t), False), fold(te_table(t), True)))
    variants.append(("tableRN_t%.4f" % t, fold(te_table_rn(t), False), fold(te_table_rn(t), True)))
    variants.append(("mlp_t%.4f" % t, fold(te_mlp(t), False), fold(te_mlp(t), True)))
    st = te_mlp(t)
    st = st / (1 + np.exp(-st))
    variants.append(("mlp+silu_t%.4f" % t, fold(st, False), fold(st, True)))

for ri, r in enumerate(rows):
    best = (0, "", None)
    for name, a, b in variants:
        for post, m in ((0, a), (1, b)):
            for g in range(3):
                seg = m[(g*H*6):(g*H*6)+H*6].reshape(6, H)
                eq = int((seg == r).sum())
                if eq > best[0]: best = (eq, name + " post=%d grp=%d" % (post, g), ri)
    print("row%d best %d/32256 (%.4f) <- %s" % (ri, best[0], best[0]/32256.0, best[1]))
