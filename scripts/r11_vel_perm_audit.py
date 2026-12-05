#!/usr/bin/env python3
"""r11 CPU-only audit: is the engine-vs-oracle velocity cos=0.842 / normratio 1.257
a tap layout/channel-subset artifact, or a real numeric gap?

Ground facts (verified prior):
- oracle taps (sd.cpp fork ggml dumps) file 16_16_12_26_1: ggml ne printed =
  [16,16,12,26,1]; ggml ne[0]=fastest => C(ne[3]) outermost = c-major on wire.
  BUT a numpy/torch dump with the same printed shape would be c-LAST. Untested.
- video is 24 of 26 channels; WHICH two are non-video is an inherited untested
  assumption ("truncation = first 24", FACT-carryover per audit json).
- engine layout fixed by meta: unpatched c-t-h-w, 24*12*16*16 = 73728.

Scans (all on real dumps, CPU, mmap):
 A) Euler-law per-position residual on the wire (layout-invariant sanity).
 B) all hypotheses: wire layout {c-major(26,T,H,W), c-last(T,H,W,C),
    c-last(H,W,T,C)} x excluded channel pair C(26,2)=325 x sign {+,-}
    vs engine s0_pred; report top cos + normratio + per-channel spread of best.
 C) best candidate: denoised-domain cross-check (x1 - sigma*v both sides,
    sigma1=1.0 from audited table) and step2 leg.
"""
import json, sys, math, itertools
import numpy as np
from pathlib import Path

AC = Path("/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu")
O2 = Path("/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2")
SIG1, SIG2 = 1.0, 0.0118694
DT0 = SIG1 - SIG2

def rd(p, n=None):
    a = np.fromfile(p, dtype="<f4")
    if n is not None and a.size != n:
        raise SystemExit(f"size mismatch {p}: {a.size} != {n}")
    return a

x1 = rd(AC / "step0_denoise_input_latents_73728x1_f32.raw", 73728)
pred = rd(AC / "s0_pred_f32_73728x1_f32.raw", 73728)
raw = rd(AC / "s0_model_raw_f32_73728x1_f32.raw", 73728)
after = rd(AC / "s0_latent_after_euler_f32_73728x1_f32.raw", 73728)

v1_full = rd(O2 / "step1_velocity_pred_16_16_12_26_1_f32.raw", 79872)
den_full = rd(O2 / "step1_denoised_scaled_16_16_12_26_1_f32.raw", 79872)
x2_full = rd(O2 / "step2_noised_input_16_16_12_26_1_f32.raw", 79872)
x1o_full = rd(O2 / "step1_noised_input_16_16_12_26_1_f32.raw", 79872)

N = 24 * 12 * 16 * 16
def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else 0.0

# A) layout-invariant: Euler law on wire prefix x2 = x1 - dt0*v1 ?
r_euler = x2_full[:N] - (x1o_full[:N] - DT0 * v1_full[:N])
out = {}
out["euler_law_prefix_residual_rel"] = float(np.linalg.norm(r_euler) / (np.linalg.norm(x2_full[:N]) + 1e-30))

# B) layout hypotheses: return list of (view_fn_label, extract24(vfull)->array73728)
def cmaj(a):   # ggml ne [W16,H16,T12,C26] -> wire c-major (C outermost): reshape (26,12,16,16)
    return a.reshape(26, 12, 16, 16)
def clast_thwc(a):  # numpy (T12,H16,W16,C26) c-last
    return a.reshape(12, 16, 16, 26).transpose(3, 0, 1, 2)
def clast_hwtc(a):  # numpy (H16,W16,T12,C26) c-last  (literal manifest order)
    return a.reshape(16, 16, 12, 26).transpose(3, 2, 0, 1)

layouts = [("c-major (26,12,16,16)", cmaj), ("c-last (12,16,16,26) T,H,W,C", clast_thwc), ("c-last (16,16,12,26) H,W,T,C", clast_hwtc)]
results = []
for lab, fn in layouts:
    vC = fn(v1_full)      # (26, 12,16,16)
    xC = fn(x1o_full)
    for i, j in itertools.combinations(range(26), 2):
        keep = [c for c in range(26) if c not in (i, j)]
        v24 = vC[keep].reshape(-1)
        for sgn in (1.0, -1.0):
            c_ = pred @ (sgn * v24) / (np.linalg.norm(pred) * np.linalg.norm(v24))
            results.append((float(c_), lab, (i, j), sgn, float(np.linalg.norm(pred) / np.linalg.norm(sgn * v24))))
results.sort(key=lambda t: -t[0])
out["scan_combos"] = len(results)
out["top10"] = [{"cos": round(c, 6), "layout": lab, "excluded_channels": list(ex), "sign": s, "normratio_eng_over_ora": round(nr, 4)} for c, lab, ex, s, nr in results[:10]]
out["baseline_trunc_first24_cmajor_cos"] = round(cos(pred, v1_full[:N]), 6)

# C) best candidate deep-dive
c0, lab, ex, sgn, nr = results[0]
fn = dict(layouts)[lab]
vC, xC, dC = fn(v1_full), fn(x1o_full), fn(den_full)
keep = [c for c in range(26) if c not in ex]
v24, xC24, dC24 = (t[keep].reshape(-1) for t in (vC, xC, dC))
v24 *= sgn
pc = []
for k, c in enumerate(keep):
    a = pred[k * 3072:(k + 1) * 3072]; b = v24[k * 3072:(k + 1) * 3072]
    pc.append(round(cos(a, b), 4))
out["best"] = {"layout": lab, "excluded": ex, "sign": sgn, "cos": round(c0, 6), "normratio": round(nr, 4), "perchannel_cos": pc}
den_eng = x1 - SIG1 * pred
out["best"]["den_domain"] = {"cos_eng_x0_vs_ora_den": round(cos(den_eng, dC24), 6), "normratio": round(float(np.linalg.norm(den_eng) / np.linalg.norm(dC24)), 4)}
# engine euler closure (engine-side only, sanity):
out["engine_euler_closure_cos"] = round(cos(x1 + DT0 * (-pred), after), 6)
out["sign_leg_pred_vs_modelraw_cos"] = round(cos(pred, raw), 6)

print(json.dumps(out, indent=1))
with open(Path(__file__).resolve().parent.parent / "docs/evidence/h3_r11_cpuparity_20261205/vel_perm_audit.json", "w") as f:
    json.dump(out, f, indent=1)
