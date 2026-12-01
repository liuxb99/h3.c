#!/usr/bin/env python3
"""R08: decode the oracle adaln_t_table structure (rows=?, cols=1025) to recover
the oracle's time-embedding basis, then compare against the engine's formula basis."""
import numpy as np

O = "/Volumes/SSD2T/tmp/h3_r07_dumps/oracle"
T = np.fromfile("docs/evidence/h3_r06_qkv_rowmap_20261130/metal3way/oracle_cpu_model.diffusion_model.adaln_t_table.bin",
                np.float32).reshape(512, 1025)

# 1) find constant columns (bias?)
col_std = T.std(axis=0)
const_cols = np.where(col_std < 1e-6)[0]
print("constant cols:", const_cols[:8], "count", len(const_cols), "value:", T[0, const_cols[:3]] if len(const_cols) else None)

# 2) check unit-circle pairing: cols (0..1023) as interleaved cos/sin pairs?
pair_amp = np.sqrt(T[:, :1024:2] ** 2 + T[:, 1:1024:2] ** 2)
print("interleaved pair amp row0 mean/std:", pair_amp[0].mean(), pair_amp[0].std(),
      "row255 mean:", pair_amp[255].mean())
half_amp = np.sqrt(T[:, :512] ** 2 + T[:, 512:1024] ** 2)
print("split-halves amp row0 mean/std:", half_amp[0].mean(), half_amp[0].std(),
      "row255 mean:", half_amp[255].mean())

# 3) recover angles assuming interleaved (cos,sin) pairs, rows = increasing tau
theta = np.arctan2(T[:, 1:1024:2], T[:, :1024:2])  # (512,512)
dtheta = theta[1:] - theta[:-1]
print("dtheta row mean per pair (first 6):", np.round(dtheta.mean(axis=0)[:6], 6))
dth = dtheta.mean(axis=0)
rows_ok = np.abs(dtheta - dth[None, :]).max(axis=1)
print("linear-in-row dtheta consistent? max dev:", np.abs(rows_ok).max())
print("freq (rad/row) j=0..5:", np.round(dth[:6], 6), " j=511:", np.round(dth[511], 6))
# engine formula basis: check what engine te used (from AC sched dump)
import importlib.util
eng_te_bits = np.fromfile("docs/evidence/h3_r08_scheddump_AC_20261201/sched_te.raw", np.uint16).reshape(3, 2688)
eng_te = (eng_te_bits.astype(np.uint32) << 16).view(np.float32)
print("engine te row0 vs row2 cos:", float(eng_te[0] @ eng_te[2] / (np.linalg.norm(eng_te[0]) * np.linalg.norm(eng_te[2]))))
print("engine te dim:", eng_te.shape, "row0 head:", np.round(eng_te[0, :6], 4))
