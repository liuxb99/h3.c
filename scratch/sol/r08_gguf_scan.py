#!/usr/bin/env python3
"""R08: locate precomputed adaln_t_table inside the pruned-IQ1_S GGUF and dump rows."""
import struct, sys, json

F = "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
TYPES = {0: ("UINT8",1),1:("I8",1),2:("UINT16",2),3:("I16",2),4:("UINT32",4),5:("I32",4),
         6:("FLOAT32",4),7:("BOOL",1),10:("FLOAT16",2),11:("BFLOAT16",2),
         16:("Q4_0",1),17:("Q4_1",1),18:("Q5_0",1),19:("Q5_1",1),20:("Q8_0",1),23:("IQ4_NL",1),
         24:("IQ3_S",1),25:("IQ3_M",1),26:("IQ2_S",1),27:("IQ2_M",1),28:("IQ4_XS",1),29:("IQ1_S",1),
         30:("IQ1_M",1),31:("BF16",2)}

def scan(f):
    f.seek(0)
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    L = "<Q" if ver >= 3 else "<I"
    LB = 8 if ver >= 3 else 4
    n_kv = struct.unpack(L, f.read(LB))[0]
    n_tensors = struct.unpack(L, f.read(LB))[0]
    print(f"ver={ver} n_kv={n_kv} n_tensors={n_tensors}", flush=True)
    def rd_str():
        l = struct.unpack(L, f.read(LB))[0]; return f.read(l).decode()
    meta = {}
    for _ in range(n_kv):
        k = rd_str(); t = struct.unpack("<I", f.read(4))[0]
        if t == 8: v = rd_str()
        elif t == 9:
            it = struct.unpack("<I", f.read(4))[0]; n = struct.unpack(L, f.read(LB))[0]
            v = ([rd_str() for _ in range(n)] if it == 8 else [None]*n)
        elif t == 4: v = struct.unpack("<i", f.read(4))[0]
        elif t == 5: v = struct.unpack("<q", f.read(8))[0]
        elif t == 6: v = struct.unpack("<f", f.read(4))[0]
        elif t == 7: v = f.read(1)[0]
        else: v = f"<type {t}>"
        meta[k] = v
    tensors = {}
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack(L, f.read(LB))[0] for _ in range(nd)]
        dt, esz = TYPES[struct.unpack("<I", f.read(4))[0]]
        off = struct.unpack(L, f.read(LB))[0]
        tensors[name] = (dims, dt, off)
    return ver, n_tensors, meta, tensors

with open(F, "rb") as f:
    ver, n_tensors, meta, tensors = scan(f)
print("ver", ver, "tensors", n_tensors)
kv_show = {k: v for k, v in meta.items()
           if any(s in k for s in ("adaln", "curve", "time", "quant", "arch", "name"))}
print("META:", json.dumps(kv_show, indent=0)[:800])
hits = {n: t for n, t in tensors.items() if any(s in n for s in ("adaln", "curve", "time_embed"))}
for n, t in hits.items():
    print("TENSOR", n, t)
