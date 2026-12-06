#!/usr/bin/env python3
"""R41 decisive probe (numpy): replay sd.cpp's TokenRefiner on the engine's
post-condition_proj input under BOTH attention scales; compare vs the
oracle's refined_text. The matching scale is the true model contract."""
import struct, math, sys
import numpy as np

W = "/Volumes/SSD2T/tmp/h3_r41_weights"
E = "/Volumes/SSD2T/tmp/h3_r41_engine_a2"
O = "/Volumes/SSD2T/tmp/h3_r41_oracle_b0"
HID, TOK, HEADS, HDIM, FFN = 5376, 22, 56, 128, 14336
INNER = HEADS * HDIM

def f32(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)

def bf16(p):
    d = np.fromfile(p, dtype=np.uint16)
    s = np.where(d & 0x8000, -1.0, 1.0).astype(np.float64)
    e = ((d >> 7) & 0xff).astype(np.int64)
    m = (d & 0x7f).astype(np.float64)
    out = np.where(e == 0, s * m * 2.0**-133,
                   s * (1 + m/128.0) * np.power(2.0, (e - 127).astype(np.float64)))
    return out

def rmsnorm(x, g, eps=1e-5):
    ss = np.mean(x*x)
    return x * (1.0/math.sqrt(ss + eps)) * g

def head_rms(v, g, eps=1e-5):
    v = v.reshape(HEADS, HDIM)
    ss = np.mean(v*v, axis=1, keepdims=True)
    inv = 1.0/np.sqrt(ss + eps)
    return (v * inv * g).reshape(-1)

def attend(q, k, v, scale):
    # q,k,v: [TOK][HID] -> per-head softmax
    qh = q.reshape(TOK, HEADS, HDIM); kh = k.reshape(TOK, HEADS, HDIM); vh = v.reshape(TOK, HEADS, HDIM)
    out = np.zeros((TOK, HEADS, HDIM))
    for h in range(HEADS):
        logits = qh[:, h, :] @ kh[:, h, :].T * scale       # [TOK, TOK]
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits); w /= w.sum(axis=1, keepdims=True)
        out[:, h, :] = w @ vh[:, h, :]
    return out.reshape(TOK, INNER)

def refiner(x, scale):
    for b in (0, 1):
        p = f"{W}/token_refiner_blocks_{b}"
        n1 = f32(f"{p}_norm1_weight.f32.raw"); n2 = f32(f"{p}_norm2_weight.f32.raw")
        qn = f32(f"{p}_attn_q_norm_weight.f32.raw"); kn = f32(f"{p}_attn_k_norm_weight.f32.raw")
        qkv_w = f32(f"{p}_attn_qkv_proj_weight.f32.raw").reshape(INNER*3, HID)
        out_w = f32(f"{p}_attn_out_proj_weight.f32.raw").reshape(HID, INNER)
        fc1_w = f32(f"{p}_mlp_fc1_weight.f32.raw").reshape(FFN*2, HID)
        fc2_w = f32(f"{p}_mlp_fc2_weight.f32.raw").reshape(HID, FFN)
        nr = np.stack([rmsnorm(r, n1) for r in x])
        qkv = nr @ qkv_w.T                                  # [TOK][HID*3]
        qs = np.stack([head_rms(r[:INNER], qn) for r in qkv])
        ks = np.stack([head_rms(r[INNER:2*INNER], kn) for r in qkv])
        vs = qkv[:, 2*INNER:]
        att = attend(qs, ks, vs, scale)
        proj = att @ out_w.T
        x = x + proj
        nr = np.stack([rmsnorm(r, n2) for r in x])
        fc1o = nr @ fc1_w.T                                 # [TOK][2*FFN]
        g_, u = fc1o[:, :FFN], fc1o[:, FFN:]
        act = g_/(1.0 + np.exp(-g_)) * u
        x = x + act @ fc2_w.T
        print(f"  block{b} done", file=sys.stderr)
    fn = f32(f"{W}/token_refiner_final_norm_weight.f32.raw")
    return np.stack([rmsnorm(r, fn) for r in x])

def cmp(a, b, label):
    A = a.reshape(-1); B = b.reshape(-1)
    n = min(len(A), len(B))
    cos = float(np.dot(A[:n], B[:n]) / (np.linalg.norm(A[:n]) * np.linalg.norm(B[:n])))
    mx = float(np.max(np.abs(A[:n] - B[:n])))
    print(f"{label}: cos={cos:.6f} maxabs={mx:.4g} normratio={float(np.linalg.norm(A[:n])/np.linalg.norm(B[:n])):.4f}")

x0 = bf16(f"{E}/e1_after_cond_22x5376_bf16.raw").reshape(TOK, HID).astype(np.float64)
oracle = f32(f"{O}/mid_step1_refined_text_5376_22_f32.raw")
# oracle tensor: dims (5376, 22) — check both orders
o_rows = oracle.reshape(TOK, HID)   # ggml ne[0]=5376 fastest -> [token][hidden] row-major
scale = 1.0/math.sqrt(128.0)
# Stage-by-stage vs the ENGINE's own subtaps (rb0_*)
import numpy as np
b = 0
Wb = f"{W}/token_refiner_blocks_{b}"
n1 = f32(f"{Wb}_norm1_weight.f32.raw")
qkv_w = f32(f"{Wb}_attn_qkv_proj_weight.f32.raw").reshape(INNER*3, HID)
nr = np.stack([rmsnorm(r, n1) for r in x0])
eng_norm1 = bf16(f"{E}/rb0_norm1_22x5376_bf16.raw").reshape(TOK, HID)
cmp(nr, eng_norm1, "my norm1 vs engine rb0_norm1")
qkv = nr @ qkv_w.T
eng_qkv = bf16(f"{E}/rb0_qkv_22x5376_bf16.raw").reshape(TOK, INNER*3)
cmp(qkv, eng_qkv, "my qkv vs engine rb0_qkv")
qn = f32(f"{Wb}_attn_q_norm_weight.f32.raw"); kn = f32(f"{Wb}_attn_k_norm_weight.f32.raw")
qs = np.stack([head_rms(r[:INNER], qn) for r in qkv])
eng_q = bf16(f"{E}/rb0_q_22x5376_bf16.raw").reshape(TOK, INNER)
cmp(qs, eng_q, "my q vs engine rb0_q")
vs = qkv[:, 2*INNER:]
eng_v = bf16(f"{E}/rb0_v_22x5376_bf16.raw").reshape(TOK, INNER)
cmp(vs, eng_v, "my v vs engine rb0_v")
ks = np.stack([head_rms(r[INNER:2*INNER], kn) for r in qkv])
att = attend(qs, ks, vs, scale)
eng_sdpa = bf16(f"{E}/rb0_sdpa_22x5376_bf16.raw").reshape(TOK, INNER)
cmp(att, eng_sdpa, "my sdpa vs engine rb0_sdpa")
out_w = f32(f"{Wb}_attn_out_proj_weight.f32.raw").reshape(HID, INNER)
proj = att @ out_w.T
eng_outp = bf16(f"{E}/rb0_outproj_22x5376_bf16.raw").reshape(TOK, HID)
cmp(proj, eng_outp, "my outproj vs engine rb0_outproj")
resid = x0 + proj
eng_resid = bf16(f"{E}/rb0_resid_22x5376_bf16.raw").reshape(TOK, HID)
cmp(resid, eng_resid, "my resid vs engine rb0_resid")
