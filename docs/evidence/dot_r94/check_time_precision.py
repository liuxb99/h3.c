#!/usr/bin/env python3
"""Offline precision-order witness using existing FL2VA timestep weights."""
import json, math, struct, sys
from pathlib import Path

idx = Path(sys.argv[1])
mapping = json.loads(idx.read_text())["weight_map"]
read_bytes = 0

def data(name, first=0, count=None):
    global read_bytes
    with (idx.parent / mapping[name]).open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        assert 0 < n < 2_000_000
        d = json.loads(f.read(n))[name]
        assert d["dtype"] == "F32"
        lo, hi = d["data_offsets"]
        count = (hi - lo) // 4 if count is None else count
        assert lo <= lo + 4 * first <= lo + 4 * (first + count) <= hi
        assert 0 < count * 4 < 8_000_000
        f.seek(8 + n + lo + 4 * first)
        raw = f.read(count * 4)
        read_bytes += len(raw)
        return struct.unpack(f"<{count}f", raw)

def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]

def bf16(x):
    u, = struct.unpack("<I", struct.pack("<f", x))
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16) & 0xffff

def value(x):
    return struct.unpack("<f", struct.pack("<I", x << 16))[0]

def silu(x):
    return f32(x / (1 + math.exp(-x)))

p = "time_embedder."
w = data(p + "proj_in.weight")
b = data(p + "proj_in.bias")
n = len(b)
assert len(w) == 256*n
ob = data(p + "proj_out.bias")
rows = [i*(len(ob)-1)//127 for i in range(128)]
ow = [data(p+"proj_out.weight", r*n, n) for r in rows]
mis = 0
max_delta = 0
changed = []
for t in (0,.027027027,.076923077,.2,.428571429,.666666667,.999):
    angle = [t*10000**(-i/128) for i in range(128)]
    x = [f32(fn(a)) for fn in (math.cos, math.sin) for a in angle]
    h = [silu(f32(v + sum(a*z for a,z in zip(x,w[i*256:(i+1)*256]))))
         for i,v in enumerate(b)]
    y = [f32(ob[r] + sum(a*z for a,z in zip(h,wr))) for r,wr in zip(rows,ow)]
    ref = [bf16(silu(a)) for a in y]
    old = [bf16(silu(value(bf16(a)))) for a in y]
    count = sum(a!=b for a,b in zip(ref,old))
    changed.append(count)
    mis += count
    max_delta = max(max_delta, max(abs(value(a)-value(b)) for a,b in zip(ref,old)))

assert 0 < mis < 896 and read_bytes < 9_000_000
print(json.dumps({"weights_bytes": read_bytes, "lanes":896, "rounded_outputs_changed":mis,
                  "count_by_clean_t":changed,"max_absolute_bf16_output_delta":max_delta}))
