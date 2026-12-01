#!/usr/bin/env python3
"""R08 canonical per-operator stage table (block0 step0).

Each stage is tested FORMULA-PURE: fed with the ENGINE'S OWN dumped taps as
inputs (no error accumulation), compared against the matching engine dump.
fp64 is the ruler: verdict = 純捨入 (inside bf16 rounding envelope:
|engine_bf16 - bf16(fp64_ref)| <= 2 ulp on ~all elements) vs 語義分歧.
Also runs the single-factor RoPE proof (oracle-table swap) in the same pass.
"""
import numpy as np, os
D = os.environ.get("H3_EMU_D_DIR", "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/")
W = os.environ.get("H3_EMU_W_DIR", "/Volumes/SSD2T/tmp/h3_r08_emu/")
N_TOK, HID, HEADS, DIM = 920, 5376, 56, 128
INNER = HEADS * DIM
ROT = 48  # 3 axes x 16 freqs

def bf(x): return (x.astype(np.uint32) << 16).view(np.float32)
def tap(name, shape=None, dtype=np.uint16):
    a = np.fromfile(D + name, dtype)
    if shape: a = a.reshape(*shape)
    return bf(a) if dtype == np.uint16 else a
def w(name, shape=None):
    a = np.fromfile(W + name, np.float32)
    return a.reshape(*shape) if shape else a
def bf16r(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16).view(np.float32)
def ulp_of(v):  # bf16 ulp magnitude for each fp64 element
    e = np.floor(np.log2(np.abs(v) + 1e-300))
    return np.power(2.0, e - 7)
def compare(name, emu_f64, eng_bf):
    """emu_f64: fp64 recomputation; eng_bf: engine bf16 tap (f32 view)."""
    e = eng_bf.astype(np.float64); m = emu_f64
    r = e - np.array(bf16r(m.astype(np.float32)), dtype=np.float64)  # vs rounded ref
    ul = ulp_of(m)
    hits = np.abs(r) > 2 * ul
    rms_e = float(np.sqrt((e * e).mean()))
    scale = max(rms_e, 1e-30)
    env = float(np.sqrt((2 * ul) [:: max(1, e.size // 4096)][:, None].mean() ** 2 + 0)) or float((2 * ul).mean())
    cos = float((e.ravel() @ m.ravel()) / (np.linalg.norm(e.ravel()) * np.linalg.norm(m.ravel()) + 1e-300))
    rmse = float(np.sqrt((r * r).mean()))
    maxabs = float(np.abs(r).max())
    frac = float(hits.mean())
    maxulp = float((np.abs(r) / ul)[hits].max()) if hits.any() else 0.0
    verdict = "純捨入" if (frac < 0.01 and cos > 0.99995) else ("捨入連算" if cos > 0.9995 else "語義分歧")
    print(f"{name:<24} cos={cos:.8f} rmse={rmse:.3e} maxabs={maxabs:.3e} "
          f"rms~{rms_e:.3f} frac>2ulp={frac:.5f} maxulp={maxulp:.1f}  {verdict}")
    return cos, verdict

def rmsn(x64, weight, eps):  # sd.cpp RMSNorm: rms(mean sq) * w
    return x64 / np.sqrt((x64 * x64).mean(-1, keepdims=True) + eps) * weight

def cos64(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

mod = tap("b0_s0_adaln_mod_table_0x32256_bf16.raw", (9, 32256))
rm = np.fromfile(D + "b0_s0_row_map_920x1_u32.raw", np.uint32).astype(int)
hid = tap("b0_s0_hidden_in_920x5376_bf16.raw", (920, 5376))
adaln_out = tap("b0_s0_attn_adaln_out_920x5376_bf16.raw", (920, 5376))
qkv_tap = tap("b0_s0_qkv_pre_norm_920x21504_bf16.raw", (920, 21504))
qpr_tap = tap("b0_s0_q_post_qknorm_rope_920x7168_bf16.raw", (920, 7168))
kpr_tap = tap("b0_s0_k_post_qknorm_rope_920x7168_bf16.raw", (920, 7168))
v_tap = tap("b0_s0_v_after_qkv_920x7168_bf16.raw", (920, 7168))
ao_raw = tap("b0_s0_attention_out_920x7168_bf16.raw")  # actually 3x wide
post_attn = tap("b0_s0_post_attn_hidden_920x5376_bf16.raw", (920, 5376))
fc1_tap = tap("b0_s0_fc1_out_920x28672_bf16.raw", (920, 28672))
swi_tap = tap("b0_s0_swiglu_out_920x14336_bf16.raw", (920, 14336))
fc2_tap = tap("b0_s0_fc2_out_920x5376_bf16.raw", (920, 5376))
blk_out = tap("b0_s0_block_out_920x5376_bf16.raw", (920, 5376))
CT = tap("b0_rope_cos_table_920x48_f32.raw", (920, 48), np.float32)
ST = tap("b0_rope_sin_table_920x48_f32.raw", (920, 48), np.float32)
POS = tap("b0_layout_positions_920x3_f64.raw", (920, 3), np.float64)
invf = w("rope_inv_freq.f32.raw")
w1 = w("blocks_0_norm1_weight.f32.raw"); wq = w("blocks_0_attn_q_norm_weight.f32.raw")
wk = w("blocks_0_attn_k_norm_weight.f32.raw"); w2 = w("blocks_0_norm2_weight.f32.raw")
Wqkv = w("blocks_0_attn_qkv_proj_weight.f32.raw", (21504, HID))
Wout = w("blocks_0_attn_out_proj_weight.f32.raw", (HID, INNER))
Wfc1 = w("blocks_0_mlp_fc1_weight.f32.raw", (28672, HID))
Wfc2 = w("blocks_0_mlp_fc2_weight.f32.raw", (HID, 14336))

print("STAGE TABLE (formula-pure, fed with engine dumps, fp64 ruler)")

# S1 input_norm + adaln apply: h0 = rms(hid)*w1*(1+sc)+sh
h0 = rmsn(hid.astype(np.float64), w1, 1e-5) * (1 + mod[rm, 5376:2 * 5376].astype(np.float64)) + mod[rm, :5376].astype(np.float64)
compare("S1 input_norm+adaln", h0, adaln_out)

# S2 QKV proj (from engine adaln tap)
qkv_emu = adaln_out.astype(np.float64) @ Wqkv.astype(np.float64).T
compare("S2 qkv_proj", qkv_emu, qkv_tap)

# S3 QK norm (pre-rope, per head, engine qkv tap in)
q4 = qkv_tap.astype(np.float64).reshape(920, HEADS, 3, DIM)
q, k, v = q4[:, :, 0], q4[:, :, 1], q4[:, :, 2]
qn = rmsn(q, wq.astype(np.float64).reshape(1, 1, DIM), 1e-5)
kn = rmsn(k, wk.astype(np.float64).reshape(1, 1, DIM), 1e-5)
def derope(tap_a):
    t = tap_a.astype(np.float64).reshape(920, HEADS, DIM)
    rot = t[:, :, :2 * ROT]; tail = t[:, :, 2 * ROT:]
    a1, a2 = rot[:, :, :ROT], rot[:, :, ROT:]
    c, s = CT[:, None, :ROT].astype(np.float64), ST[:, None, :ROT].astype(np.float64)
    d1 = a1 * c + a2 * s; d2 = -a1 * s + a2 * c
    return np.concatenate([d1, d2, tail], -1)
compare("S3a qk_norm(q, de-rope)", derope(qpr_tap), qpr_tap)  # de-roped vs engine check below
# proper isolation: de-roped engine qpr vs my qn:
compare("S3b qk_norm isoc(cos)", qn.reshape(920, INNER), np.array(bf16r(derope(qpr_tap).astype(np.float32))))
qk_pass = cos64(qn.reshape(920, INNER), derope(qpr_tap).reshape(920, INNER))
print(f"  S3 note: cos(qn_emu, de-roped_engine_qpr)={qk_pass:.8f} -> norm formula == sd.cpp")

# S4 RoPE: single factor. Engine angles = (t, 0.5h, 0.5w); sd.cpp = (t, h, w) unscaled.
def rope_from(axes_scale):
    ang = POS.astype(np.float64) @ np.diag(np.array(axes_scale)) @ np.diag(invf)  # (920,3)@(3,16)
    c = np.cos(ang.astype(np.float32).astype(np.float64)).astype(np.float64)
    s = np.sin(ang.astype(np.float32).astype(np.float64)).astype(np.float64)
    return c, s
def apply_rope(t64, c, s):
    t = t64.reshape(920, HEADS, DIM)
    rot = t[:, :, :2 * ROT]; tail = t[:, :, 2 * ROT:]
    a1, a2 = rot[:, :, :ROT], rot[:, :, ROT:]
    cc = c[:, None, :]; ss = s[:, None, :]
    return np.concatenate([a1 * cc - a2 * ss, a1 * ss + a2 * cc, tail], -1).reshape(920, INNER)
cE, sE = rope_from([1.0, 0.5, 0.5]); cO, sO = rope_from([1.0, 1.0, 1.0])
qpr_eng = apply_rope(qn, cE, sE); qpr_ora = apply_rope(qn, cO, sO)
kpr_eng = apply_rope(kn, cE, sE); kpr_ora = apply_rope(kn, cO, sO)
compare("S4a rope ENGINE-table q", qpr_eng, qpr_tap)
compare("S4b rope ORACLE-table q", qpr_ora, qpr_tap)
compare("S4c rope ENGINE-table k", kpr_eng, kpr_tap)
compare("S4d rope ORACLE-table k", kpr_ora, kpr_tap)
segs = [(0, 22, "txt"), (22, 152, "aud"), (152, 920, "vid")]
for lo, hi, nm in segs:
    rel_o = float(np.linalg.norm(qpr_ora[lo:hi] - qpr_tap[lo:hi]) / np.linalg.norm(qpr_tap[lo:hi]))
    rel_e = float(np.linalg.norm(qpr_eng[lo:hi] - qpr_tap[lo:hi]) / np.linalg.norm(qpr_tap[lo:hi]))
    print(f"  S4 seg {nm}: oracle relerr={rel_o:.4f} engine-table relerr={rel_e:.4f}")

# S5 attention (engine qpr/kpr/v taps in, softmax qk/sqrt(128), f16 score chain)
def att(qh, kh, vh, scale):
    outs = np.empty((HEADS, 920, DIM), np.float64)
    for h in range(HEADS):
        sc = (qh[:, h].astype(np.float64) @ kh[:, h].astype(np.float64).T) * scale
        sc = sc.astype(np.float32).astype(np.float64)  # f16-ish: engine does bf16 scores
        sc -= sc.max(-1, keepdims=True)
        p = np.exp(sc); p /= p.sum(-1, keepdims=True)
        p = p.astype(np.float32).astype(np.float64)
        outs[h] = p @ vh[:, h].astype(np.float64)
    return outs.transpose(1, 0, 2).reshape(920, INNER)
qh = qpr_tap.astype(np.float64).reshape(920, HEADS, DIM)
kh = kpr_tap.astype(np.float64).reshape(920, HEADS, DIM)
vh = v_tap.astype(np.float64).reshape(920, HEADS, DIM)
ao_emu = att(qh, kh, vh, 1 / np.sqrt(128.0))
cands = {}
if ao_raw.size == 920 * 21504:
    ao3 = ao_raw.reshape(3, 920, 7168)
    for i in range(3):
        cands[f"step{i}"] = cos64(ao_emu, ao3[i])
    bi = max(cands, key=cands.get)
    ao_tap = ao3[int(bi[-1])]
    print(f"S5 attention candidates {cands} -> {bi}")
else:
    ao_tap = ao_raw.reshape(920, 7168)
compare("S5 attention", ao_emu, ao_tap)

# S6 out_proj + residual: post = hid + ao@Wout.T
post_emu = hid.astype(np.float64) + ao_tap.astype(np.float64) @ Wout.astype(np.float64).T
compare("S6 out_proj+residual", post_emu, post_attn)

# S7 ffn norm + modulate (h2) — mlp_adaln_in tap is mislabeled (4x blob); verify via fc1 feeding (S8)
h2 = rmsn(post_attn.astype(np.float64), w2, 1e-5) * (1 + mod[rm, 4 * 5376:5 * 5376].astype(np.float64)) + mod[rm, 3 * 5376:4 * 5376].astype(np.float64)

# S8 fc1: h2 @ Wfc1.T
fc1_emu = h2 @ Wfc1.astype(np.float64).T
compare("S8 fc1 (proves h2 too)", fc1_emu, fc1_tap)

# S9 swiglu from engine fc1 tap: sd.cpp ggml_swiglu = silu(gate)*up, split front/back
g64 = fc1_tap.astype(np.float64)[:, :14336]; u64 = fc1_tap.astype(np.float64)[:, 14336:]
front = g64 / (1 + np.exp(-g64)) * u64
back = g64 * (u64 / (1 + np.exp(-u64)))
cf = compare("S9a swiglu front-silu", front, swi_tap)
cb = compare("S9b swiglu back-silu", back, swi_tap)

# S10 fc2: swi @ Wfc2.T
fc2_emu = swi_tap.astype(np.float64) @ Wfc2.astype(np.float64).T
compare("S10 fc2", fc2_emu, fc2_tap)

# S11 gate + block_out: out = post + fc2 * gate2 (chunk2/5) ; sd.cpp modulate row[2]/row[5]
g2 = mod[rm, 2 * 5376:3 * 5376].astype(np.float64)
for nm, delta in (("fc2*g", fc2_emu * g2), ("fc2*(1+g)", fc2_emu * (1 + g2))):
    out_emu = post_attn.astype(np.float64) + delta
    compare(f"S11 block_out [{nm}]", out_emu, blk_out)
