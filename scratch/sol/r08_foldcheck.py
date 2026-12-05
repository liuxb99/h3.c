#!/usr/bin/env python3
# R08 self-check: independently recompute adaln fold (t=0 row) from GGUF
# and bitwise-compare against h3.c engine dump b0_s0_adaln_mod_table.
# GGUF parsed with sd.cpp-fork conventions (per iq1s_gguf_audit.py).
import mmap, os, struct, sys
from array import array

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import iq1s_gguf_audit as aud   # rd_str/rd_val/rd_arr proven on this file

G = aud.GGUF
with open(G, "rb") as fh:
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
    assert mm[:4] == b"GGUF"
    (nt,) = struct.unpack_from("<Q", mm, 8)
    (nkv,) = struct.unpack_from("<Q", mm, 16)
    off = 24
    for _ in range(nkv):
        _, off = aud.rd_str(mm, off)
        (vt,) = struct.unpack_from("<I", mm, off); off += 4
        if vt == 9: _, off = aud.rd_arr(mm, off)
        else: _, off = aud.rd_val(mm, off, vt)
    infos = {}
    for _ in range(nt):
        name, off = aud.rd_str(mm, off)
        (nd,) = struct.unpack_from("<I", mm, off); off += 4
        dims = list(struct.unpack_from("<" + "Q" * nd, mm, off)); off += 8 * nd
        (ttyp,) = struct.unpack_from("<I", mm, off); off += 4
        (toff,) = struct.unpack_from("<Q", mm, off); off += 8
        infos[name] = (dims, ttyp, toff)
    data_start = (off + 0x1f) & ~0x1f

# sd.cpp ggml element types we need: 0 F32, 1 F16, 30 BF16
def tensor_raw(name):
    dims, ttyp, toff = infos[name]
    n = 1
    for d in dims: n *= d
    esz = {0: 4, 1: 2, 30: 2}[ttyp]
    return mm[data_start + toff: data_start + toff + n * esz], dims, ttyp

def as_f32_list(name):
    raw, dims, ttyp = tensor_raw(name)
    if ttyp == 0:
        a = array('f'); a.frombytes(raw); return list(a), dims
    if ttyp == 1:
        return list(struct.unpack("<" + "e" * (len(raw) // 2), raw)), dims
    if ttyp == 30:
        u = array('H'); u.frombytes(raw)
        import struct as st
        return [st.unpack('<f', bytes(0) + b'\0' + bytes([v >> 8, v & 0xFF]))[0] for v in u], dims  # placeholder
    raise SystemExit("dtype %d unsupported" % ttyp)

# --- adaln_t_table: dims [8,1025] F32 -> rows 1025 x cols 8 ---
tab, dims = as_f32_list("model.diffusion_model.adaln_t_table")
assert dims == [8, 1025], dims
GRID, COLS = 1025, 8
W, wd = as_f32_list("model.diffusion_model.blocks.0.adaln_proj.linear.weight")
assert wd == [8, 96768], wd
B, bd = as_f32_list("model.diffusion_model.blocks.0.adaln_proj.linear.bias")

def bf16_bits(x):
    u = struct.unpack('<I', struct.pack('<f', x))[0]
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

def bf16_rt(x):  # bf16 round-trip value
    return struct.unpack('<f', struct.pack('<I', bf16_bits(x) << 16))[0]

from fractions import Fraction

def rbf16(fr):  # exact rounding-to-nearest-even of Fraction -> bf16 bits
    neg = fr < 0
    fr = -fr if neg else fr
    if fr == 0: return 0
    e = 0
    while fr >= 2: fr /= 2; e += 1
    while fr < 1: fr *= 2; e -= 1
    S = fr * 128  # 8-bit significand scale
    n, d = S.numerator, S.denominator
    q, rem = divmod(n, d)
    twice = 2 * rem
    if twice > d: q += 1
    elif twice == d and (q & 1): q += 1  # ties-to-even
    if q >= 256: q //= 2; e += 1
    if e < -126: return 0
    bits = ((127 + e) << 7) | (q & 0x7F)
    return bits | (0x8000 if neg else 0)

def fold_row_exact(t, silu=False, te_bf16=True):
    pos = min(max(t, 0.0), 1.0) * (GRID - 1)
    idx = int(pos)
    if idx > GRID - 2: idx = GRID - 2
    frac = pos - idx
    te = [Fraction(tab[idx * COLS + c] * (1 - frac) + tab[(idx + 1) * COLS + c] * frac) for c in range(COLS)]
    if te_bf16:
        te = [Fraction(struct.unpack('<f', struct.pack('<I', bf16_bits(float(x)) << 16))[0]) for x in te]
    if silu:
        import math
        te = [Fraction(float(x) / (1.0 + math.exp(-float(x)))) for x in te]
        te = [Fraction(struct.unpack('<f', struct.pack('<I', bf16_bits(float(x)) << 16))[0]) for x in te]
    out = bytearray(2 * 96768)
    for j in range(96768):
        acc = Fraction(B[j])
        base = j * 8
        for c in range(8):
            acc += te[c] * Fraction(W[base + c])
        h = rbf16(acc)
        out[2 * j] = h & 0xFF
        out[2 * j + 1] = h >> 8
    return bytes(out)

    out = bytearray(2 * 96768)
    for j in range(96768):
        acc = B[j]
        base = j * 8
        for c in range(8):
            acc += W[base + c] * te[c]
        h = bf16_bits(acc)
        out[2 * j] = h & 0xFF
        out[2 * j + 1] = h >> 8
    return bytes(out)

def check(t, dump_path, silu=False, te_bf16=True):
    mod = fold_row_exact(t, silu, te_bf16)
    with open(dump_path, "rb") as fh:
        raw = fh.read()
    rs = 2 * 96768
    rows = [raw[i * rs:(i + 1) * rs] for i in range(len(raw) // rs)]
    from array import array
    from collections import Counter
    mod16 = array('H'); mod16.frombytes(mod)
    hist_same = []
    best, hit, best_ulp = 0, -1, (0, 0)
    stats = []
    for i, r in enumerate(rows):
        h = array('H'); h.frombytes(r)
        cm = Counter(mod16)
        hist_same.append(sum(min(v, cm.get(k, 0)) for k, v in Counter(h).items()))
        same = 0; maxulp = 0; viol = 0
        for a, b in zip(h, mod16):
            if a == b: same += 1
            else:
                diff = abs(int(a) - int(b))
                if diff > 1: viol += 1
                if diff > maxulp: maxulp = diff
        stats.append((same, viol, maxulp))
        if same > best:
            best, hit, best_ulp = same, i, (maxulp, viol)
    print("t=%.4f rows=%d hist-overlap=%s pos=(same,viol>1ulp,maxdiff)=%s" %
          (t, len(rows), hist_same, stats))

if __name__ == "__main__":
    DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
    for tv in (0.0, 0.999, 1.0, 0.0118694, 0.9881306):
        check(tv, DUMP, silu=False, te_bf16=True)


