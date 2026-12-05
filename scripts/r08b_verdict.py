#!/usr/bin/env python3
"""R08b verdict: single-factor --use-reference-rope verification.

Checks (rule: single variable, compare immediately):
 C1 layout tap new vs AC          -> expect bitwise equal (flag does not touch layout)
 C2 rope table new vs oracle calc -> expect max|diff| ~ 0 (engine now builds sd.cpp table)
 C3 rope table new vs AC          -> expect nonzero (0.5 angle factor removed)
 C4 hidden_in new vs AC           -> expect near-equal (identical injection/seed)
 C5 q/k post_rope new vs oracle-table formula recompute from AC's de-roped qkv
    -> expect rounding-level (cos >= 0.99998, >2ulp ~0) == old S4b/S4d flip to PASS
plus full ladder via r08_stage_table.py (run separately).
"""
import numpy as np, os, json, sys

NEW = os.environ.get("R08B_NEW_DIR", "/Volumes/SSD2T/tmp/h3_r08b_fixrope_ACref/")
AC  = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
W   = "/Volumes/SSD2T/tmp/h3_r08_emu/"
N_TOK, HID, HEADS, DIM = 920, 5376, 56, 128
ROT = 48
THETA = 2000.0  # h3_rope_theta(); verify below against engine const if mismatch

def load(d, name, shape, dtype):
    p = os.path.join(d, name)
    if not os.path.exists(p):
        return None
    return np.fromfile(p, dtype=dtype).reshape(*shape)

def bf16_to_f32(x):
    return (x.astype(np.uint32) << 16).view(np.float32)

def stats(e, r):
    e = np.asarray(e, dtype=np.float64).ravel(); r = np.asarray(r, dtype=np.float64).ravel()
    cos = float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r) + 1e-30))
    mags = np.abs(r) + 1e-30
    ulp = mags * (2 ** np.floor(np.log2(mags)) * 2 ** -7)
    d = np.abs(e - r) / ulp
    return cos, float(d.max()), float((d > 2).mean() * 100)

out = {}
new_lay = load(NEW, "b0_layout_positions_920x3_f64.raw", (N_TOK, 3), np.float64)
ac_lay  = load(AC,  "b0_layout_positions_920x3_f64.raw", (N_TOK, 3), np.float64)
if new_lay is None:
    print("FATAL: new run dump missing (run not finished?)"); sys.exit(2)

# C1
out["C1_layout_maxdiff_new_vs_AC"] = float(np.abs(new_lay - ac_lay).max())

# C2: oracle table = trig(pos[:,a] * inv_freq) concat over 3 axes.
# inv_freq comes from the GGUF dequant (same source stage_table uses).
invf = np.fromfile(os.path.join(W, "rope_inv_freq.f32.raw"), dtype=np.float32)
assert invf.size == 16, f"invf size {invf.size}"
ang = np.concatenate([new_lay[:, a][:, None] * invf for a in range(3)], axis=-1).astype(np.float32)
new_cos = load(NEW, "b0_rope_cos_table_920x48_f32.raw", (N_TOK, ROT), np.float32)
new_sin = load(NEW, "b0_rope_sin_table_920x48_f32.raw", (N_TOK, ROT), np.float32)
ac_cos  = load(AC,  "b0_rope_cos_table_920x48_f32.raw", (N_TOK, ROT), np.float32)
out["C2_oracle_table_maxdiff"] = float(max(np.abs(np.cos(ang) - new_cos).max(), np.abs(np.sin(ang) - new_sin).max()))
out["C3_table_new_vs_AC_maxdiff"] = float(np.abs(new_cos - ac_cos).max())

# C4 hidden_in
nh = load(NEW, "b0_s0_hidden_in_920x5376_bf16.raw", (N_TOK, HID), np.uint16)
ah = load(AC,  "b0_s0_hidden_in_920x5376_bf16.raw", (N_TOK, HID), np.uint16)
if nh is not None and ah is not None:
    out["C4_hidden_identical_frac"] = float((nh == ah).mean())

# C5 q/k vs oracle-table rotation of de-roped qkv_pre_norm from NEW run itself:
# stage-table script does the rigorous version; here quick: rotate qkv_pre_norm
# (q part) by oracle ang and compare to new q_post tap.
qkv = load(NEW, "b0_s0_qkv_pre_norm_920x21504_bf16.raw", (N_TOK, 3 * 7168), np.uint16)
qpr = load(NEW, "b0_s0_q_post_qknorm_rope_920x7168_bf16.raw", (N_TOK, 7168), np.uint16)
kpr = load(NEW, "b0_s0_k_post_qknorm_rope_920x7168_bf16.raw", (N_TOK, 7168), np.uint16)
if qkv is not None and qpr is not None:
    # NOTE: post_tap includes QK-norm; pure-rope comparison not apples-to-apples.
    # Use AC's q_post de-roped? complex. Skip numeric; stage table covers S3/S4.
    out["C5_note"] = "covered by r08_stage_table.py S3/S4a/S4b/S4c/S4d rows"
else:
    out["C5_note"] = "missing taps for C5"

# diff pattern C3: expect diff concentrated in h/w axes (cols 16..47), zero in t-axis (0..15)
dcol = np.abs(new_cos - ac_cos).max(0)
out["C3_axisblocks_maxdiff"] = [dcol[0:16].max().item(), dcol[16:32].max().item(), dcol[32:48].max().item()]

# C0 PREFLIGHT (fixed 2026-12-02 after layout audit scratch/sol/r08b_layout_audit.py):
# engine dump init buffer is c-major [c][t][h][w] and equals the inject file
# bit-for-bit; the correct oracle-side alignment target is step1_noised_input
# (init_x_t is the pre-injection noise stream and is NOT the comparison key).
# Gate: cos(engine init 24ch prefix, oracle step1_noised 24ch prefix) >= 0.999.
try:
    import glob
    g = glob.glob(NEW + "step0_denoise_input_latents*") or glob.glob(NEW + "*denoise_input*")
    ora_noisey = np.fromfile("/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
                             "step1_noised_input_16_16_12_26_1_f32.raw", dtype=np.float64)
    if g:
        e = np.fromfile(g[0], dtype=np.float64)[:73728]
        o = ora_noisey[:73728]  # first 24 channels c-major, same layout
        c0 = float(e @ o / (np.linalg.norm(e) * np.linalg.norm(o) + 1e-30))
        out["C0_init_vs_oracle_cos"] = c0
        out["C0_init_gate"] = "PASS" if c0 >= 0.999 else "FAIL(cross-engine numbers not interpretable)"
    else:
        out["C0_init_gate"] = "N/A(no engine init tap in dump)"
except Exception as ex:
    out["C0_init_vs_oracle_cos"] = None
    out["C0_gate_note"] = str(ex)

with open(os.environ.get("R08B_OUT", "/Volumes/SSD2T/tmp/h3_r08b_verdict.json"), "w") as f:
    json.dump(out, f, indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
