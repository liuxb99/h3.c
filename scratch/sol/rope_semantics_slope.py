import numpy as np, sys, importlib.util
sys.path.insert(0, "/Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/sol")
sys.argv = ["x"]
from r08b_rope_expect import load_f, inv_freq_from_safetensors
spec = importlib.util.spec_from_file_location("emu", "/Users/cyliu99/AI/h3c_mac_20261125/h3c/scripts/emu_blocks_r09.py")
emu = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(emu)
except SystemExit:
    pass
inv = inv_freq_from_safetensors()
D = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu"
pos = load_f(D, "b0_layout_positions", "<f8").reshape(-1, 3)
ac_ang = (np.stack([pos[:, 0], pos[:, 1] * 0.5, pos[:, 2] * 0.5], 1).astype(np.float32)[:, :, None] * inv.reshape(1, 1, 16))
octab, ostab = emu.build_positions(inv.astype(np.float64))
oc_ang = np.arctan2(ostab.astype(np.float64), octab.astype(np.float64))
for ax in range(3):
    f = 15
    a_ac = ac_ang[:, ax, f]
    a_oc_u = np.unwrap(oc_ang[:, ax * 16 + f])
    m = np.abs(a_ac) > 1e-3
    if m.sum() > 10:
        slope = np.polyfit(a_ac[m], a_oc_u[m], 1)
        print("axis%d slowfreq: oracle/AC slope=%.4f intercept=%.4f corr=%.4f  (n=%d)" %
              (ax, slope[0], slope[1], np.corrcoef(a_ac[m], a_oc_u[m])[0, 1], m.sum()))
