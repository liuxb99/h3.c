#!/usr/bin/env python3
"""R08: cross-correlate engine-dumped dequantized weight head against my
sidecar dequant to detect an offset/stride misread of the GGUF blob."""
import json
import numpy as np

SC = "/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors"
GGUF = "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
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
scale = load("blocks.0.adaln_proj.linear.weight_scale", np.float32, (96768, 1))
teq = q.astype(np.float32) * scale

def bf_bits(x):
    x = np.asarray(x, np.float32)
    return ((x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)

def bf_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)

eng = bf_f32(np.fromfile(ENG + "/sched_w0_head_bf16.raw", np.uint16))
print("engine mag: std", float(np.std(eng)), "p1/p99", float(np.percentile(eng,1)), float(np.percentile(eng,99)), "max", float(np.max(np.abs(eng))))
print("teq mag: std", float(np.std(teq[:64512])), "max", float(np.max(np.abs(teq[:64512]))))
print("teq/8: std", float(np.std(teq[:64512]))/8, "max", float(np.max(np.abs(teq[:64512])))/8)

h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], np.float32)
H = h4.copy()
while H.shape[0] < GS:
    H = np.kron(H, h4).astype(np.float32)
Wu = np.empty_like(teq)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    Wu[:, sl] = teq[:, sl] @ H.T / 8

# decode GGUF IQ1_S blob for the same tensor
g = open(GGUF, "rb")
g.read(4); g.read(4)
nt = int.from_bytes(g.read(8), "little"); nkv = int.from_bytes(g.read(8), "little")
sz = {0:1,1:4,3:8,4:4,5:8,6:16,7:1,8:2,9:4,10:8,11:8,12:8,13:1}
for _ in range(nkv):
    kl = int.from_bytes(g.read(8), "little"); g.read(kl); ty = int.from_bytes(g.read(4), "little")
    if ty == 2:
        sl_ = int.from_bytes(g.read(8), "little"); g.read(sl_)
    else:
        g.read(sz[ty])
infos = []
for _ in range(nt):
    kl = int.from_bytes(g.read(8), "little"); nm = g.read(kl).decode()
    nd = int.from_bytes(g.read(4), "little"); dims = [int.from_bytes(g.read(8), "little") for _ in range(nd)]
    dt = int.from_bytes(g.read(4), "little"); off = int.from_bytes(g.read(8), "little")
    infos.append((nm, dims, dt, off))
for nm, dims, dt, off in infos:
    if nm == "blocks.0.adaln_proj.linear.weight":
        print("GGUF info:", nm, dims, "dt", dt, "offset", off)
        elems = int(np.prod(dims))
        if dt == 13:  # IQ1_S
            nblk = elems // 128
            g.seek(off)
            raw = np.frombuffer(g.read(nblk * 34), np.uint8).reshape(nblk, 34)
            signs = raw[:, 2:18].reshape(nblk, 16)
            idxs = raw[:, 18:34].reshape(nblk, 16)
            scales = raw[:, 0:2].view(np.float16).astype(np.float32)
            grid = ((2 * (idxs & 7).astype(np.float32) + 1) * ((idxs >= 8).astype(np.float32) * 2 + 1))
            hi = signs & 0x0F; lo = signs >> 4
            v1 = np.where((hi & 8) != 0, -grid[:, :, 0::2], grid[:, :, 0::2]) * 2
            v2 = np.where((lo & 8) != 0, -grid[:, :, 1::2], grid[:, :, 1::2]) * 2
            v3 = np.where((hi & 16) != 0, -v2 - 1, v2 + 1)
            v4 = np.where((lo & 16) != 0, -v1 - 1, v1 + 1)
            vals = np.zeros((nblk, 4, 32), np.float32)
            vals[:, 0] = v3; vals[:, 1] = v4; vals[:, 2] = v1; vals[:, 3] = v2
            vals = vals.reshape(nblk, 128) * scales[:, None]
            dec = vals.reshape(-1)[:elems]
            mydec = teq.reshape(-1)[:elems]
            agree = int((np.abs(dec - mydec) <= 0.35 * np.abs(mydec) + 1e-3).sum())
            print("gguf-decode vs sidecar teq:", agree, "/", elems)
            # cross-correlate engine head against gguf decode (and rot), various shifts
            decr = dec.copy()
            dr = decr.reshape(96768, 2688)
            for b in range(2688 // GS):
                sl = slice(b * GS, (b + 1) * GS)
                dr[:, sl] = decr.reshape(96768, 2688)[:, sl] @ H.T / 8
            for name, ref in (("plain dec", dec), ("rot dec/8", dr.reshape(-1))):
                rf = np.asarray(ref, np.float32)
                best = None
                e0 = eng[:20000]
                for shift in range(0, 4000):
                    seg = rf[shift:shift + 20000]
                    if seg.size < 20000: break
                    c = float(np.corrcoef(e0, seg)[0, 1])
                    if best is None or c > best[1]:
                        best = (shift, c)
                print(f"corr(eng head, {name}) best shift {best[0]}: {best[1]:.3f}")
        break
