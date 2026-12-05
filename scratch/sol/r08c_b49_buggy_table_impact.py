#!/usr/bin/env python3
"""R08c watchdog 2026-12-04 17:3x (CPU-zero-gate): quantify the pre-fix build_positions
rope-table bug at the chain terminus (block49 final latent) and attribute the error
energy across token classes / RoPE axes, using only existing artifacts."""
import numpy as np, json, time

D = '/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/'
REF = '/Volumes/SSD2T/tmp/h3_r08_emu/refchain/'
OLD = '/Volumes/SSD2T/tmp/h3_r08_emu/refchain_preFixTable_badrope_20261204/'
OUT = '/Users/cyliu99/AI/h3c_mac_20261125/h3c/docs/evidence/h3_r08_maint_20261203/r08c_buggy_table_impact_b49_20261204.json'
t0 = time.time()

def cos(a, b):
    a = a.ravel(); b = b.ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))

def bf16_to_f32(u16):
    # emu_blocks_r09.py:24 semantics: bf16 bits (u16) -> f32 bits (u16 << 16)
    return (u16.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

new = np.load(REF + 'b49.npy').astype(np.float64)
old = np.load(OLD + 'b49.npy').astype(np.float64)
eng = bf16_to_f32(np.fromfile(D + 'b49_s0_block_out_920x5376_bf16.raw', dtype=np.uint16)).reshape(920, 5376)
pos = np.fromfile(D + 'b0_layout_positions_920x3_f64.raw', dtype=np.float64).reshape(920, 3)

res = {}
res['cos_new_vs_engine'] = cos(new, eng); res['rel_new_vs_engine'] = rel(new, eng)
res['cos_old_vs_engine'] = cos(old, eng); res['rel_old_vs_engine'] = rel(old, eng)
res['cos_old_vs_new'] = cos(old, new); res['rel_old_vs_new'] = rel(old, new)

row_map = np.fromfile(D + 'b49_s0_row_map_920x1_u32.raw', dtype=np.uint32)
g = {'video_rows': np.flatnonzero(row_map == 0), 'text_rows': np.flatnonzero(row_map == 1), 'audio_rows': np.flatnonzero(row_map == 2)}
res['row_counts'] = {k: len(v) for k, v in g.items()}
res['row_map_legend'] = 'engine row_map u32: 0=video 768, 1=text 22, 2=audio 130 (matches mod-row legend txt=1/aud=2/vid=0)'
assert sum(len(v) for v in g.values()) == 920

d = old.astype(np.float64) - new.astype(np.float64)  # pure bug delta
tot = float((d ** 2).sum())
res['bug_delta_energy_share'] = {k: float((d[v] ** 2).sum() / tot) if len(v) else 0.0 for k, v in g.items()}
res['per_rowgroup'] = {
    k: {'cos_old_vs_engine': cos(old[v], eng[v]), 'rel_old_vs_engine': rel(old[v], eng[v]),
        'rel_new_vs_engine': rel(new[v], eng[v]), 'bug_delta_rmse_vs_signal': rel(d[v], eng[v])}
    for k, v in g.items() if len(v)}

# spatial-vs-temporal signature on video rows
m = g['video_rows']
e = (d ** 2).sum(1)
hv = pos[:, 1] ** 2 + pos[:, 2] ** 2
tv = pos[:, 0] ** 2
res['video_rows_absdelta_sq_corr_with_hw2'] = float(np.corrcoef(e[m], hv[m])[0, 1])
res['video_rows_absdelta_sq_corr_with_t2'] = float(np.corrcoef(e[m], tv[m])[0, 1])
res['notes'] = {
    'layout': 'b0_layout_positions 920x3 (t,h,w); tap_order unpatched_c_t_h_w (meta.txt); latent t12 h16 w16',
    'semantics': 'new=post-fix emu chain b49 (loads oracle table files, row-exact engine); old=pre-fix chain b49 (emu-generated build_positions table, 89% non-text rows wrong); engine=AC dump block_out',
    'interpretation': 'if bug_delta concentrates on non-text rows and correlates with h/w magnitude, it confirms the build_positions column-mapping root cause (spatial axes corrupted, t-axis intact)'}
res['wall_s'] = round(time.time() - t0, 2)
with open(OUT, 'w') as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1))
