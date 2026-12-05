#!/usr/bin/env python3
"""R08 ladder: AD arm (TM1/PM1 = oracle-aligned) full taps vs oracle sd.cpp dumps."""
import numpy as np

ORACLE = "/Volumes/SSD2T/tmp/h3_r07_dumps/oracle"
AD = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AD_cpu"
V = slice(0, 73728)

def f32(path):
    return np.fromfile(path, np.float32)

def stats(a, b, name):
    a = a.astype(np.float64)[V]
    b = b.astype(np.float64)[V]
    n = min(a.size, b.size)
    a, b = a[:n], b[:n]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    d = a - b
    print(f"{name}: n={n} cos={cos:.6f} rmse={float(np.sqrt((d*d).mean())):.6g} "
          f"maxabs={float(np.abs(d).max()):.6g} exact={int((a==b).sum())}/{n}")

sig = [1.0, 0.0118694]  # engine meta/CSV sigma grid (step0, step1)

for i in (0, 1):
    step = i + 1
    mr = f32(f"{AD}/s{i}_model_raw_f32_73728x1_f32.raw")
    vp = f32(f"{ORACLE}/step{step}_velocity_pred_16_16_12_26_1_f32.raw")
    st = f32(f"{ORACLE}/step{step}_noised_input_16_16_12_26_1_f32.raw")
    nx = f32(f"{ORACLE}/step{step+1}_noised_input_16_16_12_26_1_f32.raw") if step + 1 <= 2 else None
    x0o = f32(f"{ORACLE}/step{step}_denoised_scaled_16_16_12_26_1_f32.raw")
    pred = f32(f"{AD}/s{i}_pred_f32_73728x1_f32.raw")
    lat = f32(f"{AD}/s{i}_latent_after_euler_f32_73728x1_f32.raw")

    print(f"--- step {i} (oracle step{step}, sigma={sig[i]}) ---")
    stats(mr, vp, "3 model_raw vs velocity_pred")
    # stage 4: engine pred (x0) vs oracle denoised (= x - sigma*out)
    x0e = st[V][:73728] - sig[i] * vp[V][:73728]
    stats(pred, x0e, "4 pred vs oracle-x-minus-sigma-out")
    stats(pred, x0o, "4b pred vs oracle denoised_scaled")
    # stage 5/6: Euler delta + updated latent (video slice only; audio differs by design)
    sig_next = sig[i + 1] if i + 1 < len(sig) else 0.0
    lat_next_oracle = nx[V][:73728] if nx is not None else None
    if lat_next_oracle is not None:
        stats(lat, lat_next_oracle, "6 latent_after_euler vs step2_noised(video)")
