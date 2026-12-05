#!/usr/bin/env python3
# R08f-prep: extract oracle adaln tensors from GGUF -> npy caches.
# ggml types: 0=F32, 1=F16. Engine conversion: f32 -> bf16 RN-even (+0x7fff+lsb).
import numpy as np

GGUF = "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
CACHE = "/Users/cyliu99/.hermes/cache/scratch"

f = open(GGUF, "rb")
assert f.read(4) == b"GGUF"
ver = int(np.frombuffer(f.read(4), np.uint32)[0])
n_tensors = int(np.frombuffer(f.read(8), np.uint64)[0])
nkv = int(np.frombuffer(f.read(8), np.uint64)[0])
print("n_tensors", n_tensors, "n_kv", nkv)
for _ in range(nkv):
    klen = int(np.frombuffer(f.read(8), np.uint64)[0]); f.read(klen)
    t = int(np.frombuffer(f.read(4), np.uint32)[0])
    sizes = {0:1,1:4,3:8,4:4,5:8,6:16,7:1,8:2,9:4,10:8,11:8,12:8,13:1}
    if t == 2:
        slen = int(np.frombuffer(f.read(8), np.uint64)[0]); f.read(slen)
    else:
        f.read(sizes[t])
items = {}
for _ in range(n_tensors):
    nlen = int(np.frombuffer(f.read(8), np.uint64)[0]); name = f.read(nlen).decode()
    nd = int(np.frombuffer(f.read(4), np.uint32)[0])
    dims = tuple(int(x) for x in np.frombuffer(f.read(8*nd), np.uint64))
    dt = int(np.frombuffer(f.read(4), np.uint32)[0])
    off = int(np.frombuffer(f.read(8), np.uint64)[0])
    items[name] = (dims, dt, off)
data_start = f.tell()

def rn_even_bf16_bits(f32):
    b = f32.astype(np.float32).view(np.uint32)
    r = b + np.uint32(0x7fff) + ((b >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)

def load(name, want_dt):
    dims, dt, off = items[name]
    assert dt == want_dt, (name, dt)
    n = int(np.prod(dims))
    f.seek(data_start + off)
    dtype = np.float16 if dt == 1 else np.float32
    a = np.frombuffer(f.read(n * dtype().itemsize), dtype=dtype).reshape(dims)
    return a

W = load("model.diffusion_model.blocks.0.adaln_proj.linear.weight", 1)  # (96768, 8) f16
B = load("model.diffusion_model.blocks.0.adaln_proj.linear.bias", 1)
T = load("model.diffusion_model.adaln_t_table", 0)
print("W", W.shape, W.dtype, "B", B.shape, "T", T.shape)

np.save(CACHE + "/r08_Wbf16.npy", rn_even_bf16_bits(W.astype(np.float32)))
np.save(CACHE + "/r08_Wf32.npy", W.astype(np.float32))
np.save(CACHE + "/r08_Bbf16.npy", rn_even_bf16_bits(B.astype(np.float32)))
np.save(CACHE + "/r08_T.npy", T)
print("cached under", CACHE)
