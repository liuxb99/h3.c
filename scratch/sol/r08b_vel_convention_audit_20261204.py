#!/usr/bin/env python3
"""R08b probe (i): velocity-convention / sigma-scheduler audit (CPU-light).

Decisive tests, all on already-landed 2-step ladder dumps (same seed,
same sigma table {1, 0.01186939981, 0} on BOTH sides per scalars.csv/meta):
 1. exact LSQ Euler coefficients (the 11/12 preaudit value was cos-only,
    and cos cannot discriminate dt when the latent dominates);
 2. oracle step-update formula identification (Euler vs re-noise(+scaled
    denoised)) via 3-term global-scalar fit x2 = a*x1 + b*den1 + c*v1;
 3. DIRECT trajectory compare engine-after vs oracle-step2 (the closure
    compare used synthetic x0+K*v on both sides, never the real arrays);
 4. velocity norm structure: global + per-channel scale fits.
No GPU, no Metal, zero Strata ops.
"""
import json
import numpy as np

AD = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
N = 24 * 12 * 16 * 16  # 73728; oracle files are 26ch (79872), first N = 24ch data (carryover from perch-validated alignment, marked FACT-carryover)
NF = N
CH = 3072  # per channel
SIG = [1.0, 0.01186939981, 0.0]
DT0 = SIG[0] - SIG[1]  # 0.98813060019


def f32(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def lsq_c(base, step, target):
    """LSQ scalar c minimizing ||base + c*step - target||."""
    d = target - base
    c = float(step @ d / (step @ step))
    res = float(np.linalg.norm(d - c * step) / (np.linalg.norm(d) + 1e-30))
    return c, res


out = {"layout_note": "oracle 16_16_12_26_1 truncated to first 73728 (=24ch), engine tap_order unpatched_c_t_h_w; truncation/slice carried over from perch-validated (0.63-0.97) alignment, marked FACT-carryover",
       "sigma_table_both": SIG, "dt0": DT0}

xe = f32(AD + "step0_denoise_input_latents_73728x1_f32.raw")
p0 = f32(AD + "s0_pred_f32_73728x1_f32.raw")
a0 = f32(AD + "s0_latent_after_euler_f32_73728x1_f32.raw")
p1 = f32(AD + "s1_pred_f32_73728x1_f32.raw")
a1 = f32(AD + "s1_latent_after_euler_f32_73728x1_f32.raw")
x1o = f32(ORA + "step1_noised_input_16_16_12_26_1_f32.raw")[:NF]
v1 = f32(ORA + "step1_velocity_pred_16_16_12_26_1_f32.raw")[:NF]
den1 = f32(ORA + "step1_denoised_scaled_16_16_12_26_1_f32.raw")[:NF]
x2o = f32(ORA + "step2_noised_input_16_16_12_26_1_f32.raw")[:NF]
v2 = f32(ORA + "step2_velocity_pred_16_16_12_26_1_f32.raw")[:NF]
ini = f32(ORA + "init_x_t_16_16_12_26_1_f32.raw")[:NF]

# 1. exact Euler coefficients
out["engine_euler_step0"], out["engine_euler_step0_resratio"] = lsq_c(xe, p0, a0)
out["engine_euler_step1"], out["engine_euler_step1_resratio"] = lsq_c(a0, p1, a1)
cands = {"11/12": 11.0 / 12.0, "dt0": DT0, "1.0": 1.0, "-1.0": -1.0, "-dt0": -DT0}
def cres(c, base, step, target):
    return float(np.linalg.norm(target - (base + c * step)) / (np.linalg.norm(target - base) + 1e-30))
out["engine_step0_resid_by_candidate"] = {k: round(cres(v, xe, p0, a0), 6) for k, v in cands.items()}
out["oracle_euler_step0"], out["oracle_euler_step0_resratio"] = lsq_c(x1o, v1, x2o)
out["oracle_euler_step0_cand_resids"] = {k: round(cres(v, x1o, v1, x2o), 6) for k, v in cands.items()}

# 2. oracle formula ID: x2 = a*x1 + b*den1 + c*v1 (global scalars, normal equations)
M = np.stack([x1o, den1, v1])
A = M @ M.T
bvec = M @ x2o
abc = np.linalg.solve(A, bvec)
res = float(np.linalg.norm(x2o - abc @ M) / (np.linalg.norm(x2o - x1o) + 1e-30))
out["oracle_3fit"] = {"a_x1": round(float(abc[0]), 6), "b_den1": round(float(abc[1]), 6),
                      "c_v1": round(float(abc[2]), 6), "resrel": round(res, 6),
                      "euler_pred": "a=1,c=dt_o", "renoise_pred": "b=(1-t2),c=t2-or-scaled"}

# 3. direct trajectory comparison (never done by the closure)
out["cos_xe_vs_oracle_init"] = round(cos(xe, ini), 6)
out["cos_xe_vs_oracle_step1"] = round(cos(xe, x1o), 6)
De, Do = a0 - xe, x2o - x1o
out["cos_after_engine_vs_step2_oracle"] = round(cos(a0, x2o), 6)
out["cos_deltax_engine_vs_oracle"] = round(cos(De, Do), 6)
out["normratio_deltax_engine_vs_oracle"] = round(float(np.linalg.norm(De) / np.linalg.norm(Do)), 6)

# 4. velocity norm structure
out["cos_pred0_vs_oracle_v1"] = round(cos(p0, v1), 6)  # closure sanity: expect ~0.845
out["normratio_pred0_vs_oracle_v1"] = round(float(np.linalg.norm(p0) / np.linalg.norm(v1)), 6)
pr = [round(float(np.linalg.norm(p0[i * CH:(i + 1) * CH]) / np.linalg.norm(v1[i * CH:(i + 1) * CH])), 4) for i in range(24)]
out["per_channel_norm_ratio_p0_v1"] = pr
out["per_channel_ratio_min_median_max"] = [min(pr), sorted(pr)[12], max(pr)]
sc = [float(p0[i*CH:(i+1)*CH] @ v1[i*CH:(i+1)*CH] / (v1[i*CH:(i+1)*CH] @ v1[i*CH:(i+1)*CH])) for i in range(24)]
out["per_channel_lsq_scale_p0_on_v1"] = [round(float(s), 4) for s in sc]
out["normratio_engine_v0_vs_v1"] = round(float(np.linalg.norm(p0) / np.linalg.norm(p1)), 6)
out["normratio_oracle_v1_vs_v2"] = round(float(np.linalg.norm(v1) / np.linalg.norm(v2)), 6)
out["cos_oracle_v1_vs_v2"] = round(cos(v1, v2), 6)
out["cos_engine_p0_vs_p1"] = round(cos(p0, p1), 6)

ce, co = out["engine_euler_step0"], out["oracle_euler_step0"]
out["verdict_frame_check"] = ("same-sign consumption => cos(p0,v1) sign = sign(co/ce); "
                              f"measured cos(p0,v1)={out['cos_pred0_vs_oracle_v1']}, ce={round(ce,4)}, co={round(co,4)}")
print(json.dumps(out, indent=1))
json.dump(out, open("docs/evidence/h3_r08_maint_20261203/audit_velocity_convention_20261204.json", "w"), indent=1)
