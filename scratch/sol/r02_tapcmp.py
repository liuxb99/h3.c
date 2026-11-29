#!/usr/bin/env python3
# R02 tap diff between two H3_DUMP_DIR trees -> machine-readable JSON (Steering 4 schema).
# usage: r02_tapcmp.py <dirA> <dirB> [out.json]
# Per matched tap tag: cosine, rel_rmse, mean/std/min/max both sides, NaN/Inf counts.
import os, re, sys, json
import numpy as np

DT = {"f32": np.float32, "f64": np.float64, "f16": np.float16, "u32": np.uint32}

def load(path, dtype, shape):
    if dtype == "bf16":
        b = np.fromfile(path, np.uint8).reshape(-1, 2)
        v = (b[:, 1].astype(np.uint32) << 24) | (b[:, 0].astype(np.uint32) << 16)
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
            m = re.match(r"^(.+)_(\d+)x(\d+)_(f32|f64|bf16|f16|u32)$", fn[:-4])
            if m:
                tag, r_, c_, dt_ = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
            else:
                m2 = re.match(r"^(.+)_(f32|f64|bf16|f16|u32)$", fn[:-4])
                if not m2:
                    continue
                tag, dt_ = m2.group(1), m2.group(2)
                r_ = c_ = 0
            taps.setdefault(tag, []).append((os.path.join(dp, fn), dt_, (r_, c_)))
    return taps

dirA, dirB = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else None
tag_filter = sys.argv[4] if len(sys.argv) > 4 else None   # optional regex (Steering4 subset runs)
A, B = scan(dirA), scan(dirB)
result = {"a_dir": dirA, "b_dir": dirB,
          "a_only_tags": sorted(set(A) - set(B)), "b_only_tags": sorted(set(B) - set(A)),
          "taps": []}
for tag in sorted(set(A) & set(B)):
    if tag_filter and not re.search(tag_filter, tag):
        continue
    for (pa, dta, sha) in A[tag]:
        pb, dtb, shb = B[tag][0]
        try:
            a = load(pa, dta, sha if sha[0] else None).astype(np.float64)
            b = load(pb, dtb, shb if shb[0] else None).astype(np.float64)
        except Exception as e:
            result["taps"].append({"tag": tag, "skip": str(e)}); continue
        if a.shape != b.shape:
            result["taps"].append({"tag": tag, "skip": f"shape {a.shape} vs {b.shape}"}); continue
        nan_a, inf_a, nan_b, inf_b = (int(np.isnan(a).sum()), int(np.isinf(a).sum()),
                                      int(np.isnan(b).sum()), int(np.isinf(b).sum()))
        den = float(np.sqrt((b * b).sum())) or 1e-12
        na, nb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
        e = a - b
        ent = {"tag": tag, "shape": list(a.shape),
               "cos": float((a * b).sum() / (na * nb + 1e-12)),
               "rel_rmse": float(np.sqrt((e * e).sum()) / den),
               "maxabs": float(np.abs(e).max()),
               "a": {"mean": float(np.nanmean(a)), "std": float(np.nanstd(a)),
                     "min": float(np.nanmin(a)), "max": float(np.nanmax(a))},
               "b": {"mean": float(np.nanmean(b)), "std": float(np.nanstd(b)),
                     "min": float(np.nanmin(b)), "max": float(np.nanmax(b))},
               "nan_a": nan_a, "inf_a": inf_a, "nan_b": nan_b, "inf_b": inf_b,
               "verdict": "OK"}
        if ent["nan_a"] or ent["inf_a"] or ent["nan_b"] or ent["inf_b"]:
            ent["verdict"] = "NONFINITE"
        elif ent["cos"] < 0.98:
            ent["verdict"] = "DIVERGED"
        elif ent["rel_rmse"] > 0.08:
            ent["verdict"] = "SUSPECT"
        result["taps"].append(ent)
txt = json.dumps(result, indent=1)
if out:
    open(out, "w").write(txt)
else:
    print(txt)
div = [t["tag"] for t in result["taps"] if t.get("verdict") in ("DIVERGED", "NONFINITE")]
print(f"# diverged={len(div)} suspect={sum(1 for t in result['taps'] if t.get('verdict')=='SUSPECT')} of {len(result['taps'])}", file=sys.stderr)
