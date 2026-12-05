#!/usr/bin/env python3
# Final same-layout velocity audit (meta.txt: all CPU-path taps unpatched c_t_h_w).
import os

import numpy as np
import json

ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
AC = os.environ.get("R08B_NEW_DUMPDIR", "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu") + "/"
if not AC.endswith("/"):
    AC += "/"
T, H, W, CH = 12, 16, 16, 24


def rd(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def cos(a, b):
    a, b = a.ravel(), b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


v1 = rd(ORA + "step1_velocity_pred_16_16_12_26_1_f32.raw").reshape(26, T * H * W)
mr = rd(AC + "s0_model_raw_f32_73728x1_f32.raw").reshape(CH, T * H * W)
pd = rd(AC + "s0_pred_f32_73728x1_f32.raw").reshape(CH, T * H * W)
out = {"full_model_raw_vs_v1": cos(mr, v1[:CH]), "full_pred_vs_v1": cos(pd, v1[:CH])}
rows = []
for c in range(CH):
    rows.append({"c": c,
                 "cos_mr_v1": round(cos(mr[c], v1[c]), 4),
                 "cos_pd_v1": round(cos(pd[c], v1[c]), 4),
                 "ratio_norm": round(float(np.linalg.norm(mr[c]) / np.linalg.norm(v1[c])), 4)})
out["per_channel"] = rows
print(json.dumps(out, indent=None)[:1990])

# verdict classification (Appendix A of h3_r08b_preaudit_20261202.md)
c = out["full_pred_vs_v1"]
if c >= 0.99:
    out["A_verdict"] = "(a) CONFIRMED: ref-rope restores oracle velocity semantics"
elif c >= 0.90:
    out["A_verdict"] = "(a) PARTIAL: escalate to (b) conditioning-path branch"
else:
    out["A_verdict"] = "(a) REJECTED (if C1-C4 PASS): open (b)/(c) diagnostics"
out["dumpdir"] = AC
out_path = os.environ.get("R08B_VELOCITY_OUT", "/Volumes/SSD2T/tmp/h3_r08b_velocity_spectrum.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=1)
print("A_verdict:", out["A_verdict"])
