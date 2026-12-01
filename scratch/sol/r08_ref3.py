#!/usr/bin/env python3
"""R08 step-2/3 decisive reference: reconstruct the ENGINE'S OWN te/fold
semantics in numpy (bit-level where feasible) and match every dumped
`s0_adaln_mod_table` row against candidate (tau, modality-tag) rows.

Engine pipeline replicated (sources cited):
- sinusoidal: h3_dit_schedule_timestep_embeddings input builder (f32)
- te MLP: linear_f32 (tiled f32 kernel) -> silu_f32 -> linear_f32 ->
  cast_bf16 (RN) -> silu_bf16 [value/(1+exp(-value)) in f32, RN once]
- adaln W: sidecar int8 convrot dequant (h3_dequant_convrot_rows:
  out = (q @ H) * scale_row * 1/sqrt(G) -> bf16 RN; H = hadamard_transposed
  = H_{G-1} kron H_4 rows; q/scale read from the sidecar verbatim)
- fold: h3_linear_bf16 exact accumulation (bias f32 start, 16-wide ordered
  tiles, fma, single RN at store)
- per-seq-row gather: row = te[tau(row)] @ W_slice(tag)^T + bias_slice(tag)
Matching = u16 Hamming distance on bf16 bits (<=1 ulp tolerance).
"""
import json
import numpy as np

SC = "/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors"
TAPS = "/Users/cyliu99/AI/h3c_mac_20261125/h3c/docs/evidence/h3_r08_diskcheck_AC_20261201/taps"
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
scale = load("blocks.0.adaln_proj.linear.weight_scale", np.float32)
bias_full = load("blocks.0.adaln_proj.linear.bias", np.float32)
print("loaded W q", q.shape, "scale", scale.shape, "bias", bias_full.shape)

# ---- Hadamard transposed (engine had[] layout) ----
h4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float32)
H = h4.copy()
while H.shape[0] < GS:
    H = np.kron(H, h4).astype(np.float32)  # hadamard_transposed == kron structure
INV = 1.0 / np.sqrt(GS)

# ---- engine dequant exactly ----
sc = scale.reshape(-1, 1).astype(np.float32)
te = q.astype(np.float32) * sc
W = np.zeros_like(te)
for b in range(2688 // GS):
    sl = slice(b * GS, (b + 1) * GS)
    W[:, sl] = te[:, sl] @ H.T
# ---- bfloat16 helpers (engine f32_to_bf16 == RN-even truncation to bf16) ----
def bf_bits(x_f32: np.ndarray) -> np.ndarray:
    x = np.asarray(x_f32, dtype=np.float32)
    return ((x.view(np.uint32) + 0x7FFF + ((x.view(np.uint32) >> 16) & 1)) >> 16).astype(np.uint16)

def bf_f32(bits: np.ndarray) -> np.ndarray:
    return (bits.astype(np.uint32) << 16).view(np.float32)

# dequant kernel output = bf16 bits; feed consumers via bf_f32 (exact)
Wu = bf_bits(W)                      # (96768, 2688) bf16 bits
Wf = bf_f32(Wu)
print("W dequanted; sample row0[:3]", Wf[0, :3])

# ---- engine linear_bf16 fold: out[r,o] = RN32( bias32[o] + Σ_ordered tiles ) ----
def fold_bits(te_bits, W_slice_bits, bias_bits):
    """te (R,2688) bf16 bits x W_slice (O,2688) -> (R,O) bf16 bits, exact kernel order."""
    te = bf_f32(te_bits); Ws = bf_f32(W_slice_bits); b = bf_f32(bias_bits)
    R, O = Ws.shape[0], te.shape[0] and Ws.shape[0] or 0
    acc = np.repeat(b[None, :], te_bits.shape[0], 0).astype(np.float32)
    for tile in range(2688 // 16):
        sl = slice(tile * 16, (tile + 1) * 16)
        acc = acc + te[:, sl] @ Ws[:, sl].T
    return bf_bits(acc)

# ---- engine te MLP (f32 linear kernel + silu f32 + cast + silu_bf16) ----
def te_rows_bits(tau_list) -> np.ndarray:
    """Engine h3_dit_schedule_timestep_embeddings features builder verbatim."""
    times = np.asarray(tau_list, dtype=np.float32)
    half = 128
    idx = np.arange(half, dtype=np.float32)
    freq = np.exp(-np.log(np.float32(10000.0)) * idx / np.float32(half))
    angle = times[:, None] * freq[None, :]
    feats = np.concatenate([np.cos(angle), np.sin(angle)], axis=1)  # (R,256) f32
    h = feats @ pi_w.T + pi_b[None, :]          # f32
    h = h / (1.0 + np.exp(-h))                  # silu f32 kernel
    o = h @ po_w.T + po_b[None, :]              # f32
    of = bf_f32(bf_bits(o))                     # cast to bf16
    return bf_bits(of / (1.0 + np.exp(-of)))    # silu_bf16 (f32 math, RN once)

# ---- sidecar bias entries (stored BF16: bits verbatim) ----
print("sidecar bias entry:", hdr["blocks.0.adaln_proj.linear.bias"])
b_bits = load("blocks.0.adaln_proj.linear.bias", np.uint16)

# ---- dumps (raw layout: 9 contiguous rows x 32256 bf16 LE) ----
RAW = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu"
raw = np.fromfile(RAW + "/b0_s0_adaln_mod_table_0x32256_bf16.raw", np.uint16)
print("raw elements:", raw.size, "=> rows:", raw.size // 32256)
rows = [raw[i * 32256:(i + 1) * 32256] for i in range(raw.size // 32256)]
print("dump rows:", len(rows), "elem/row", rows[0].shape)

# ---- brute force (tau x tag) ----
TAUS = [1.0, 0.0, 0.9881306, 0.999, 0.9999999962]
te_b = te_rows_bits(TAUS)
cands = {}
for ti, tau in enumerate(TAUS):
    for tag in range(3):
        sl = slice(tag * 32256, (tag + 1) * 32256)
        fb = fold_bits(te_b[ti:ti + 1], Wu[sl], b_bits[sl])
        cands[(ti, tag)] = fb[0]
cand_keys = list(cands)
C = np.stack([cands[k] for k in cand_keys])   # (15, 32256)
for i, r in enumerate(rows):
    dist = (C != r[None, :]).sum(axis=1)
    order = np.argsort(dist)
    k0 = cand_keys[order[0]]
    print(f"row {i}: best tau={TAUS[k0[0]]:.9g} tag={k0[1]} exact={32256-dist[order[0]]} "
          f"(1ulp-miss={dist[order[0]]}) | 2nd {cand_keys[order[1]]} d={dist[order[1]]}")


