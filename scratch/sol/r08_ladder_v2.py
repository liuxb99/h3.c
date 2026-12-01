#!/usr/bin/env python3
"""R08 ladder v2: AA full (r07a unified-input) + AD full vs oracle, with magnitudes."""
import numpy as np

ORACLE = "/Volumes/SSD2T/tmp/h3_r07_dumps/oracle"
ARMS = {
    "AA": "/Volumes/SSD2T/tmp/h3_r02_dumps/r07a_taps_AA_cpu",
    "AD": "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AD_cpu",
}
V = slice(0, 73728)
SIG = [1.0, 0.0118694]

def f32(path):
    return np.fromfile(path, np.float32)

def stats(a, b, name):
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    n = min(a.size, b.size)
    if n == 0:
        print(f"{name}: MISSING")
        return
    a, b = a[:n], b[:n]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    d = a - b
    print(f"{name}: cos={cos:.6f} rmse={float(np.sqrt((d*d).mean())):.6g} "
          f"maxabs={float(np.abs(d).max()):.6g} stdA={float(a.std()):.4g} stdB={float(b.std()):.4g}")

for arm, D in ARMS.items():
    print(f"===== {arm} =====")
    for i in (0, 1):
        step = i + 1
        try:
            mr = f32(f"{D}/s{i}_model_raw_f32_73728x1_f32.raw")
            pred = f32(f"{D}/s{i}_pred_f32_73728x1_f32.raw")
            lat = f32(f"{D}/s{i}_latent_after_euler_f32_73728x1_f32.raw")
        except FileNotFoundError as e:
            print(f" step{i}: missing {e}")
            continue
        vp = f32(f"{ORACLE}/step{step}_velocity_pred_16_16_12_26_1_f32.raw")
        st = f32(f"{ORACLE}/step{step}_noised_input_16_16_12_26_1_f32.raw")
        stats(mr, vp, f"s{i} model_raw vs oracle velocity")
        # oracle x0 = x - sigma*out ; engine pred (PM-dependent); check both mappings
        x0o = st[V] - SIG[i] * vp[V]
        stats(pred, x0o, f"s{i} pred vs (x - sig*out)")
        stats(pred, st[V] + SIG[i] * vp[V], f"s{i} pred vs (x + sig*out)")
        sig_next = SIG[i + 1] if i + 1 < len(SIG) else 0.0
        # engine delta (whatever PM) and oracle delta
        lat_o_next = f32(f"{ORACLE}/step{i+2}_noised_input_16_16_12_26_1_f32.raw")[V] if i == 0 else None
        if lat_o_next is not None:
            stats(lat, lat_o_next, f"s{i} latent_after_euler vs oracle step{i+2}")
            dO = lat_o_next - st[V]
            dE = lat - st[:73728] if lat.size >= 73728 else lat - st[V][:lat.size]
            dE = dE[V] if dE.size >= 73728 else dE
            cos = float(dE @ dO / (np.linalg.norm(dE) * np.linalg.norm(dO) + 1e-30))
            print(f"s{i} delta vs: cos={cos:.6f} stdE={float(dE.std()):.4g} stdO={float(dO.std()):.4g}")
