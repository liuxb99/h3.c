#!/usr/bin/env python3
"""R41 decisive probe: replay sd.cpp's TokenRefiner (2 blocks + final RMSNorm)
on the ENGINE's post-condition_proj input (e1_after_cond), under BOTH
attention scale candidates, and compare each result with the ORACLE's
refined_text tap. The scale that matches identifies the true model contract.

Pure python f64. Weights: /Volumes/SD2T/tmp/h3_r41_weights (f32 dumps of the
same GGUF both engines consumed). Taps: /Volumes/SSD2T/tmp/h3_r41_engine_a2.
Layouts: taps are [rows=22][dim] row-major bf16/f32.
Weights (h3_gguf_dump): ggml order, ne[0] fastest -> [out][in] row-major.
"""
import struct, math, sys

W = "/Volumes/SSD2T/tmp/h3_r41_weights"
E = "/Volumes/SSD2T/tmp/h3_r41_engine_a2"
O = "/Volumes/SSD2T/tmp/h3_r41_oracle_b0"
HID, TOK, HEADS, HDIM, FFN = 5376, 22, 56, 128, 14336

def f32(p):
    d = open(p, "rb").read()
    return list(struct.unpack(f"<{len(d)//4}f", d))

def bf16(p):
    d = open(p, "rb").read()
    out = []
    for i in range(len(d)//2):
        h = struct.unpack_from("<H", d, i*2)[0]
        s = -1.0 if h & 0x8000 else 1.0
        e = (h >> 7) & 0xff; m = h & 0x7f
        out.append(0.0 if h == 0 else (s * (1 + m/128.0) * 2**(e-127)) if e else s * m * 2.0**-133)
    return out

def matvec(w, x, n_in, n_out):
    # w: [n_out][n_in] row-major
    out = [0.0]*n_out
    for i in range(n_out):
        base = i*n_in
        acc = 0.0
        row = w[base:base+n_in]
        for j in range(n_in):
            acc += row[j]*x[j]
        out[i] = acc
    return out

def rmsnorm(x, g, eps=1e-5):
    n = len(x)
    ss = sum(v*v for v in x)/n
    inv = 1.0/math.sqrt(ss + eps)
    return [x[i]*inv*g[i] for i in range(n)]

def head_rms(v, g, eps=1e-5):
    # v: [HEADS*HDIM], per-head RMSNorm
    out = [0.0]*len(v)
    for h in range(HEADS):
        base = h*HDIM
        seg = v[base:base+HDIM]
        ss = sum(t*t for t in seg)/HDIM
        inv = 1.0/math.sqrt(ss + eps)
        for i in range(HDIM):
            out[base+i] = seg[i]*inv*g[i]
    return out

def attend(q, k, v, scale):
    # q,k,v: [TOK][HEADS*HDIM]; bidirectional full attention, heads averaged out
    out = [[0.0]*(HEADS*HDIM) for _ in range(TOK)]
    for h in range(HEADS):
        base = h*HDIM
        for t in range(TOK):
            logits = []
            for s in range(TOK):
                dot = sum(q[t][base+i]*k[s][base+i] for i in range(HDIM))
                logits.append(dot*scale)
            mx = max(logits)
            exps = [math.exp(l-mx) for l in logits]
            z = sum(exps)
            for s in range(TOK):
                w = exps[s]/z
                for i in range(HDIM):
                    out[t][base+i] += w*v[s][base+i]
    return out

def swiglu(fc1_out):
    # fc1: [TOK][2*FFN] -> gate,u halves
    out = []
    for row in fc1_out:
        r = [0.0]*FFN
        for i in range(FFN):
            g_ = row[i]; u = row[FFN+i]
            r[i] = (g_/(1.0+math.exp(-g_)))*u
        out.append(r)
    return out

def refiner(xrows, wq, scale, tag):
    # xrows: [TOK][HID]
    for b in (0, 1):
        p = f"{W}/model.diffusion_model.token_refiner.blocks.{b}"
        n1 = f32(f"{p}.norm1.weight_f32.raw")
        n2 = f32(f"{p}.norm2.weight_f32.raw")
        qn = f32(f"{p}.attn.q_norm.weight_f32.raw")
        kn = f32(f"{p}.attn.k_norm.weight_f32.raw")
        qkv_w = f32(f"{p}.attn.qkv_proj.weight_f32.raw")
        out_w = f32(f"{p}.attn.out_proj.weight_f32.raw")
        fc1_w = f32(f"{p}.mlp.fc1.weight_f32.raw")
        fc2_w = f32(f"{p}.mlp.fc2.weight_f32.raw")
        # attention
        qkv_rows = [matvec(qkv_w, rmsnorm(r, n1), HID, HID*3) for r in xrows]
        qs, ks, vs = [], [], []
        for r in qkv_rows:
            qs.append(head_rms(r[0:HID], qn))
            ks.append(head_rms(r[HID:2*HID], kn))
            vs.append(r[2*HID:3*HID])
        att = attend(qs, ks, vs, scale)
        proj = [matvec(out_w, a, HID, HID) for a in att]
        xrows = [[xrows[t][i] + proj[t][i] for i in range(HID)] for t in range(TOK)]
        # mlp
        for t in range(TOK):
            nr = rmsnorm(xrows[t], n2)
            fc1o = matvec(fc1_w, nr, HID, FFN*2)
            act = swiglu([fc1o])[0]
            mlp = matvec(fc2_w, act, FFN, HID)
            xrows[t] = [xrows[t][i] + mlp[i] for i in range(HID)]
        print(f"  {tag}: block{b} done", file=sys.stderr)
    fn = f32(f"{W}/token_refiner_final_norm_weight.f32.raw")
    return [rmsnorm(r, fn) for r in xrows]

def cmp(a, b, label):
    flatA = [v for r in a for v in r] if isinstance(a[0], list) else a
    flatB = [v for r in b for v in r] if isinstance(b[0], list) else b
    n = min(len(flatA), len(flatB))
    dot = sum(flatA[i]*flatB[i] for i in range(n))
    na = math.sqrt(sum(v*v for v in flatA[:n]))
    nb = math.sqrt(sum(v*v for v in flatB[:n]))
    cos = dot/(na*nb) if na*nb else float('nan')
    mx = max(abs(flatA[i]-flatB[i]) for i in range(n))
    print(f"{label}: cos={cos:.6f} maxabs={mx:.4g} normratio={na/nb if nb else float('nan'):.4f}" if nb else f"{label}: nb=0")

# engine input: post condition_proj (bf16 tap)
x0 = [bf16(f"{E}/e1_after_cond_22x5376_bf16.raw")[t*HID:(t+1)*HID] for t in range(TOK)]
# oracle target
oracle = f32(f"{O}/mid_step1_refined_text_5376_22_f32.raw")
oracle_rows = [oracle[t*HID:(t+1)*HID] for t in range(TOK)]

for scale, name in ((1.0/128.0, "kv_scale=1/128 (sd.cpp)"), (1.0/math.sqrt(128.0), "kv_scale=1/sqrt128 (engine)")):
    print(f"=== refiner replay under {name} ===", file=sys.stderr)
    result = refiner([r[:] for r in x0], None, scale, name)
    cmp(result, oracle_rows, f"refined vs oracle ({name})")
