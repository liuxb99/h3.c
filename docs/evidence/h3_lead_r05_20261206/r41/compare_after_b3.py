#!/usr/bin/env python3
"""R41 final comparison suite (after B''' with the DIRECT injection).
Verifies: noised input == engine x0 (bit-exact), then compares the engine's
taps vs the oracle's taps under the truly matched latent:
  1. velocity (s0_model_raw vs step1_velocity_pred)
  2. block0 video embeds (row-order search over candidate token orders)
  3. block0 text rows (fixed)
"""
import sys
import numpy as np

def bf16_arr(p):
    d = np.fromfile(p, dtype=np.uint16)
    s = np.where(d & 0x8000, -1.0, 1.0).astype(np.float64)
    e = ((d >> 7) & 0xff).astype(np.int64); m = (d & 0x7f).astype(np.float64)
    return np.where(e == 0, s * m * 2.0**-133,
                    s * (1 + m/128.0) * np.power(2.0, (e-127).astype(np.float64)))

def f32_arr(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)

def cos(a, b):
    A = a.reshape(-1); B = b.reshape(-1); n = min(len(A), len(B))
    return float(A[:n] @ B[:n] / (np.linalg.norm(A[:n]) * np.linalg.norm(B[:n])))

E = '/Volumes/SSD2T/tmp/h3_r41_engine_a2'
O = '/Volumes/SSD2T/tmp/h3_r41_oracle_bprime'
import os
noised = f32_arr(f"{O}/step1_noised_input_16_16_12_26_1_f32.raw")
engx = f32_arr(f"{E}/step0_denoise_input_latents_73728x1_f32.raw")
c = cos(noised[:73728], engx)
print(f"1) noised video vs engine x0 (SAME order): cos={c:.6f} maxabs={float(np.max(np.abs(noised[:73728]-engx))):.4g}")
print("   audio zero on oracle:", bool(np.all(noised[73728:] == 0)))

orav = f32_arr(f"{O}/step1_velocity_pred_16_16_12_26_1_f32.raw")
engv = f32_arr(f"{E}/s0_model_raw_f32_73728x1_f32.raw")
print(f"2) GOLD velocity: cos={cos(engv, orav[:73728]):.6f} "
      f"maxabs={float(np.max(np.abs(engv - orav[:73728]))):.4g} "
      f"normratio={float(np.linalg.norm(engv)/np.linalg.norm(orav[:73728])):.4f}")

hidden = bf16_arr(f"{E}/b0_s0_hidden_in_920x5376_bf16.raw").reshape(920, 5376)
rowmap = np.fromfile(f"{E}/b0_s0_row_map_920x1_u32.raw", dtype=np.uint32)
eng = hidden[np.where(rowmap == 0)[0]]
ora = f32_arr(f"{O}/mid_step1_video_embeds_5376_768_f32.raw").reshape(768, 5376)
print(f"3) video embeds direct: cos={cos(eng, ora):.6f}")
# row-order search: engine row i -> oracle index under candidate formulas
def orders():
    yield "t,h,w (identity)", lambda i: i
    yield "ph,t,pw", lambda i: (i//96)*64 + ((i//8)%12)*8 + (i%8)
    yield "t,ph,pw", lambda i: (i//64)*64 + ((i%64)//8)*8 + (i%8)  # same as identity
    yield "pw,ph,t", lambda i: (i%8)*8 + ((i//8)%8)*64 + (i//64)
    yield "pw,t,ph", lambda i: (i%8)*96 + ((i//8)%12)*8 + (i//96)*64 + ((i//8)%12)*8
    yield "ph,pw,t", lambda i: (i//96)*64 + (i%96)//12*8 + (i%96)%12
best = -1; bestname = None
# brute force small permutations via per-token best match histogram
bm = np.argmax(ora @ eng.T, axis=1)   # for each oracle row, best engine row
print("   oracle-row -> engine-row sample:", bm[:16].tolist())
print("   oracle row 64 -> engine", int(bm[64]), " oracle 128 -> engine", int(bm[128]))
# text rows fixed
txt_idx = np.where(rowmap == 1)[0]
txt_ref = f32_arr(f"{O}/mid_step1_refined_text_5376_22_f32.raw").reshape(22, 5376)
print(f"4) text rows: cos={cos(hidden[txt_idx], txt_ref):.6f}")
