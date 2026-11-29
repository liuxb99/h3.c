#!/usr/bin/env python3
# R02 tap diff between two H3_DUMP_DIR trees (gguf arm vs mainline arm).
# usage: r02_tapcmp.py <dirA=gguf> <dirB=mainline>
# For every tap present in both: rel_rms = ||A-B|| / ||B|| (B = reference), maxabs, cos.
# Same seed => identical initial latents; deviations localize the first GGUF stage
# that leaves BF16 reference tolerance (expect ~1e-2 quant noise for IQ1_S matmul
# outputs; ~0 for passthrough taps like s0_t_emb/s0_cond_mean).
import os, re, sys, json
import numpy as np

DT = {"f32": np.float32, "f64": np.float64, "bf16": "bf16", "f16": np.float16, "u32": np.uint32}

def load(path, dtype, shape):
    if dtype == "bf16":
        x = np.fromfile(path, np.uint16)
        x = np.frombuffer(x.tobytes(), np.uint32) if False else x
        u = np.zeros(x.size * 2, np.uint16)
        b = np.fromfile(path, np.uint8).reshape(-1, 2)
        v = np.zeros(b.shape[0], np.uint32)
        v[:] = (b[:, 0].astype(np.uint32) << 16) | (b[:, 1].astype(np.uint32) << 24)
        x = v.view(np.float32)
    else:
        x = np.fromfile(path, DT[dtype])
    return x.reshape(shape) if shape else x

def scan(d):
    taps = {}
    for dp, dns, fns in os.walk(d):
        for fn in fns:
            if not fn.endswith(".raw"):
                continue
            stem = fn[:-4]
            m = re.match(r"^(.+)_(\d+)x(\d+)_(f32|f64|bf16|f16|u32)$", stem)
            if m:
                tag, r_, c_, dt_ = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
            else:
                m2 = re.match(r"^(.+)_(f32|f64|bf16|f16|u32)$", stem)
                if not m2:
                    continue
                tag, dt_ = m2.group(1), m2.group(2)
                r_ = c_ = 0
            taps.setdefault(tag, []).append((os.path.join(dp, fn), dt_, (r_, c_)))
    return taps

dirA, dirB = sys.argv[1], sys.argv[2]
A, B = scan(dirA), scan(dirB)
common = sorted(set(A) & set(B))
print(f"# taps A-only={sorted(set(A)-set(B))[:5]}{'...' if len(set(A)-set(B))>5 else ''}")
print("# tag,rel_rms,maxabs_rel,maxabs,cos_a_b,nanA,infA")
bad = 0
for tag in common:
    for (pa, dta, sha) in A[tag]:
        pb, dtb, shb = B[tag][0]
        try:
            a = load(pa, dta, sha if sha[0] else None)
            b = load(pb, dtb, shb if shb[0] else None)
        except Exception as e:
            print(f"# SKIP {tag}: {e}")
            continue
        if a.shape != b.shape or a.size != b.size:
            print(f"# SKIP {tag}: shape {a.shape} vs {b.shape}")
            continue
        a = a.astype(np.float64); b = b.astype(np.float64)
        nanA = int(np.isnan(a).sum()); infA = int(np.isinf(a).sum())
        den = float(np.sqrt((b * b).sum())) or 1e-12
        rel = float(np.sqrt(((a - b) ** 2).sum()) / den)
        dmax = float(np.abs(a - b).max())
        dmaxrel = dmax / (float(np.abs(b).max()) or 1e-12)
        cos = float((a * b).sum() / (np.sqrt((a*a).sum()) * np.sqrt((b*b).sum()) + 1e-12))
        flag = ""
        if rel > 0.08 or nanA or infA:
            flag = "  <-- DEV"; bad += 1
        print(f"{tag},{rel:.5f},{dmaxrel:.4f},{dmax:.4f},{cos:.4f},{nanA},{infA}{flag}")
sys.exit(0 if bad == 0 else 1)
