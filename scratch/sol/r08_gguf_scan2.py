#!/usr/bin/env python3
"""GGUF v3 scanner (fixed: consumes all KV value types incl. nested arrays)."""
import struct, json, sys

F = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"

def scan(f):
    f.seek(0)
    assert f.read(4) == b"GGUF"
    ver = struct.unpack("<I", f.read(4))[0]
    L = "<Q" if ver >= 3 else "<I"
    LB = 8 if ver >= 3 else 4
    n_kv = struct.unpack(L, f.read(LB))[0]
    n_tensors = struct.unpack(L, f.read(LB))[0]
    def rd_str():
        l = struct.unpack(L, f.read(LB))[0]; return f.read(l).decode()
    def rd_val(t, depth=0):
        if t == 0: return struct.unpack("<B", f.read(1))[0]
        if t == 1: return struct.unpack("<b", f.read(1))[0]
        if t == 2: return struct.unpack("<H", f.read(2))[0]
        if t == 3: return struct.unpack("<h", f.read(2))[0]
        if t == 4: return struct.unpack("<i", f.read(4))[0]
        if t == 5: return struct.unpack("<q", f.read(8))[0]
        if t == 6: return struct.unpack("<f", f.read(4))[0]
        if t == 7: return struct.unpack("<?", f.read(1))[0]
        if t == 8: return rd_str()
        if t == 9:
            it = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack(L, f.read(LB))[0]
            return [rd_val(it) for _ in range(n)]
        if t == 10:
            return rd_val(8)
        if t == 11:
            it = struct.unpack("<I", f.read(4))[0]
            return rd_val(it)
        if t == 12:
            return struct.unpack("<d", f.read(8))[0]
        if t == 13:
            it = struct.unpack("<I", f.read(4))[0]
            n = struct.unpack(L, f.read(LB))[0]
            return [rd_val(it) for _ in range(n)]
        raise ValueError(f"type {t}")
    meta = {}
    for i_ in range(n_kv):
        pos = f.tell()
        try:
            k = rd_str(); t = struct.unpack("<I", f.read(4))[0]
            meta[k] = rd_val(t)
        except Exception as e:
            print(f"KV #{i_} FAIL at pos {pos}: {type(e).__name__} {e}", file=sys.stderr)
            f.seek(pos)
            print("hexdump:", f.read(64).hex(), file=sys.stderr)
            meta[f"<corrupt@{i_}>"] = str(e)
            break
    TYPES = {0:("U8",1),1:("I8",1),2:("U16",2),3:("I16",2),4:("U32",4),5:("I32",4),
             6:("F32",4),7:("BL",1),10:("F16",2),11:("BF16",2),12:("F64",8),
             16:("Q4_0",0),17:("Q4_1",0),18:("Q5_0",0),19:("Q5_1",0),20:("Q8_0",0),
             24:("IQ3_S",0),25:("IQ3_M",0),26:("IQ2_S",0),27:("IQ2_M",0),28:("IQ4_XS",0),
             29:("IQ1_S",0),30:("IQ1_M",0),32:("Q2K",0),33:("Q3K",0),34:("Q4K",0),35:("Q5K",0),
             36:("Q6K",0),37:("Q8K",0),38:("TQ1",0),39:("TQ2",0)}
    tensors = {}
    for _ in range(n_tensors):
        name = rd_str()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = [struct.unpack(L, f.read(LB))[0] for _ in range(nd)]
        dt, esz = TYPES[struct.unpack("<I", f.read(4))[0]]
        off = struct.unpack(L, f.read(LB))[0]
        tensors[name] = (dims, dt, off)
    return ver, n_kv, n_tensors, meta, tensors

with open(F, "rb") as f:
    ver, n_kv, n_tensors, meta, tensors = scan(f)
print(f"ver={ver} n_kv={n_kv} n_tensors={n_tensors}")
hits = {n: t for n, t in tensors.items() if any(s in n for s in ("adaln", "curve", "time_embed"))}
for n, t in sorted(hits.items()):
    print("TENSOR", n, t)
print("n_adaln_proj:", sum(1 for n in tensors if "adaln_proj" in n))
print("KV keys w/ curve|adaln|time:", [k for k in meta if any(s in k for s in ("adaln","curve","time"))])
# save full meta + tensor map for downstream
out = {"meta": meta, "tensors": {n: [d, dt, hex(o)] for n,(d,dt,o) in tensors.items()}}
with open("/Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/sol/gguf_meta.json","w") as fo:
    json.dump(out, fo, default=str)
print("meta saved")
