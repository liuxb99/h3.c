#!/usr/bin/env python3
"""Verify hypothesis: GGUF adaln_t_table (oracle curve basis) == engine
sinusoid->MLP te evaluated at tau = 1 - t_oracle (i.e. table was exported
from the FL2VA-style MLP engine uses)?  Compare against AC sched_te dump."""
import numpy as np

GRID = "/Volumes/SSD2T/tmp/h3_r08_AC_verify/adaln_t_table.bin"          # bf16 1025? x 512? unknown order
TE = "/Users/cyliu99/AI/h3c_mac_20261125/h3c/docs/evidence/h3_r08_scheddump_AC_20261201/sched_te.raw"
GRID_DIM = 1025          # coef cols
ROWS = 512

grid = np.fromfile(GRID, dtype=np.uint16).view(np.uint16)
# expected 512*1025 = 524800 elements
print("grid elems:", grid.size, "expect", ROWS*GRID_DIM)
te = np.fromfile(TE, dtype=np.uint16).view(np.uint16)  # bf16 rows x 2688 (3 rows)
n_rows = te.size // 2688
print("te rows:", n_rows, "cols", te.size//n_rows)

def bf16_to_f32(u16arr):
    return (u16arr.astype(np.uint32) << 16).view(np.float32)

G = bf16_to_f32(grid.reshape(ROWS, GRID_DIM))   # candidate layout A: row-major rows=grid t-steps? or cols?
# layout A: (512,1025); layout B: transpose
T = bf16_to_f32(te.reshape(n_rows, 2688))

# AC schedule te rows: [video τ=0.988?/τ...]. From AC run (TM0 default): times = [1-σv, 1-σa?, 0.999, 1.0]?
# sched_te dump elem_count = time_rows*H3_DIT_TIME_DIM; n_rows observed above tells rows count.
# AC σv: [1.0000, 0.9881,...] σa:[1.0000,0.9846,0.9746] -> video==audio at step0 (1==1? sigma both 1.0000?) rows collapse.
# Print per-row mean/std then search which grid row (any layout) correlates with each te row.
for r in range(T.shape[0]):
    print(f"te row {r}: mean {T[r].mean():+.4f} std {T[r].std():.4f}")
for layout_name, M in (("A", G), ("A.T", G.T)):
    if M.shape[1] != GRID_DIM: continue
    for r in range(T.shape[0]):
        trow = T[r]
        # grid rows have coef dim 1025 but te cols 2688 — compare overlap? MLP out 2688 != coef 1025;
        # hypothesis: te(MLP tau) vs grid coef are DIFFERENT spaces -> compare via adaln W fold instead.
        # cheap check: grid row mean/std magnitude profile
    best = max(((float(np.corrcoef(M[i][:min(M.shape[1],T.shape[1])], trow[:min(M.shape[1],T.shape[1])])[0,1]), i)
                for i in range(M.shape[0])) if M.shape[1] >= 1 else (0,-1)
    print(layout_name, "row0 best corr:", best)
# grid overall stats
print("grid mean", G.mean(), "std", G.std(), "| row0 head:", G[0,:6], "| row511 head:", G[511,:6])
print("row variance across grid:", np.var(G, axis=0)[:6])
