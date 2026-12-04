#!/usr/bin/env python3
# R09: per-DiT-block NumPy ladder (sd.cpp oracle semantics) vs h3.c engine
# step-0 taps, one block per invocation with streamed weight dequant
# (driver: scratch/sol/r09_blocks.sh). Semantics frozen by R08: engine-confirmed
# structure (std rope pairs, scale 1/sqrt128, no fold, no swiglu-norm) with the
# ORACLE rope table (positions x GGUF inv_freq, no 0.5 spatial scale).
# Known tap quirks carried from certified R08 script:
#   - adaln_mod_table: rows 0..2 = step0 slot rows; row_map selects them per token
#   - attention_out tap dumped 3x wide: 6-candidate alignment probe (cols/blocks/rows)
#   - mlp_adaln_in tap dumped 4x wide with no valid alignment = pseudo tap (dump bug);
#     chain continues from emu value, alignment probed but not gating.
# Emits one CSV row per (block,stage): cos/rmse/ulp stats + verdict.
import numpy as np, os, sys, argparse

N_TOK, HID, HEADS, DIM = 920, 5376, 56, 128
INNER = HEADS * DIM
TEXT_LEN, AUD_T, LAT_T, LAT_HW = 22, 65, 12, 16

def bf16r(x):
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16 << 16
    return r.view(np.float32)

def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)

def rms(x, wgt, eps):
    ms = (x.astype(np.float64) ** 2).mean(-1, keepdims=True)
    return (x * (1.0 / np.sqrt(ms + eps))).astype(np.float32) * wgt

def stats(emu, ref):
    e, r = np.asarray(emu, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    if e.size != r.size:
        return float("nan"), 0, 0, 0, 0
    cos = float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r) + 1e-30))
    eb = bf16r(np.asarray(emu, np.float32)).astype(np.float64).ravel()
    rmse = float(np.sqrt(((eb - r) ** 2).mean()))
    mags = np.abs(r) + 1e-30
    ulp = mags * (2 ** np.floor(np.log2(mags)) * 2 ** -7)
    du = np.abs(eb - r) / ulp
    return cos, rmse, float(np.abs(eb - r).max()), float(du.mean()), float(du.max())

def spatial_axis(dim, sqrt_area):
    count = dim // 2
    ratio = dim / sqrt_area
    return np.array([(i * (ratio / count) + (1 - ratio) * 0.5) * 32.0 for i in range(count)], dtype=np.float64)

def video_span(t):
    return (5.0 / 3.0) * np.array([1, 4, 4, 4, 4])[t % 5]

def build_positions(invf):
    h_axis = spatial_axis(16, np.sqrt(LAT_HW * LAT_HW))
    pos = []
    for i in range(TEXT_LEN): pos.append((float(i), 0.0, 0.0))
    cur = float(TEXT_LEN)
    for ch in range(2):
        ww = h_axis[0] if ch == 0 else h_axis[-1]
        for t in range(AUD_T): pos.append((cur + t, 0.0, ww))
    cur_v = cur
    for t in range(LAT_T):
        for h in h_axis:
            for ww in h_axis:
                pos.append((cur_v, h, ww))
        cur_v += video_span(t)
    pos = np.array(pos, dtype=np.float64)
    ang = np.concatenate([pos[:, a][:, None] * invf for a in range(3)], axis=-1).astype(np.float32)
    return np.cos(ang), np.sin(ang)

def apply_rope_std(x, cos, sin):
    xr = x.reshape(N_TOK, HEADS, DIM)
    out = xr.copy()
    a, b = xr[..., :48], xr[..., 48:96]
    out[..., :48] = a * cos[:, None, :] - b * sin[:, None, :]
    out[..., 48:96] = a * sin[:, None, :] + b * cos[:, None, :]
    return out.reshape(N_TOK, INNER)

def attention(q, k, v, scale):
    qh = q.reshape(N_TOK, HEADS, DIM).transpose(1, 0, 2)
    kh = k.reshape(N_TOK, HEADS, DIM).transpose(1, 0, 2)
    vh = v.reshape(N_TOK, HEADS, DIM).transpose(1, 0, 2)
    s = (qh @ kh.transpose(0, 2, 1)).astype(np.float32) * scale
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s); p /= p.sum(-1, keepdims=True)
    o = (p @ vh).astype(np.float32)
    return o.transpose(1, 0, 2).reshape(N_TOK, INNER)

def find_tap(d_dir, blk, stage):
    pre = f"b{blk}_s{STEP}_"
    names = {"q_post_rope": "q_post_qknorm_rope", "k_post_rope": "k_post_qknorm_rope",
             "adaln_mod": "adaln_mod_table", "row_map": "row_map"}
    key = names.get(stage, stage)
    for f in os.listdir(d_dir):
        if f.startswith(pre + key):
            return os.path.join(d_dir, f)
    raise FileNotFoundError(f"tap {stage} blk{blk} in {d_dir}")

def tap_bf16_wide(d_dir, blk, stage):
    p = find_tap(d_dir, blk, stage)
    raw = np.fromfile(p, dtype=np.uint16)
    if stage == "adaln_mod":
        return bf16_to_f32(raw).reshape(raw.size // 32256, 32256)
    return bf16_to_f32(raw).reshape(N_TOK, raw.size // N_TOK)

def align_candidates(ref, W):
    """Return {name: view} for every plausible layout of a kx-wide tap."""
    cands = {}
    if ref.shape[1] == W:
        return {"direct": ref}
    k = ref.shape[1] // W
    if k * W == ref.shape[1]:
        for i in range(k):
            cands[f"cols{i}"] = ref[:, i*W:(i+1)*W]
            cands[f"blk{i}"] = ref.reshape(N_TOK, k, W)[:, i]
        slabs = ref.size // (N_TOK * W)  # stacked sub-tensors (R08 'step' layout)
        if slabs > 1 and slabs * N_TOK * W == ref.size:
            for i in range(slabs):
                cands[f"slab{i}"] = ref.reshape(slabs, N_TOK, W)[i]
    return cands

ANCHOR = True
STEP = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-reanchor", action="store_true",
                    help="chain from emu values (cumulative-drift mode, R10); "
                         "default re-anchors each stage to aligned engine taps (R08 semantics)")
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--w-dir", default="/Volumes/SSD2T/tmp/h3_r09_w")
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--step", type=int, default=0, help="denoise step of dump taps (R10 two-step ladder)")
    ap.add_argument("--prev-out", default=None, help="npy of previous block emu block_out; overrides hidden_in tap (cross-block chain, R10)")
    ap.add_argument("--save-final", default=None, help="npy path for final block_out (chained handoff)")
    ap.add_argument("--emu-tables", action="store_true", help="use oracle rope tables (refrope runs); else engine b0 tables")
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    global ANCHOR, STEP
    ANCHOR = not a.no_reanchor
    STEP = a.step
    b, W, D = a.block, a.w_dir, a.dump_dir
    def wraw(nm, shape):
        return np.fromfile(os.path.join(W, f"blocks_{b}_{nm}.f32.raw"), dtype=np.float32).reshape(*shape)
    Wqkv = wraw("attn_qkv_proj_weight", (21504, HID)); Wout = wraw("attn_out_proj_weight", (HID, INNER))
    Wfc1 = wraw("mlp_fc1_weight", (28672, HID));       Wfc2 = wraw("mlp_fc2_weight", (HID, 14336))
    w1 = wraw("norm1_weight", (HID,)); w2 = wraw("norm2_weight", (HID,))
    wq = wraw("attn_q_norm_weight", (DIM,)); wk = wraw("attn_k_norm_weight", (DIM,))
    invf = np.fromfile("/Volumes/SSD2T/tmp/h3_r08_emu/rope_inv_freq.f32.raw", dtype=np.float32)
    rm_path = os.path.join(D, next((f for f in os.listdir(D) if f.startswith(f"b{b}_s{STEP}_row_map")), None) or "_") \
        if any(f.startswith(f"b{b}_s{STEP}_row_map") for f in os.listdir(D)) else \
        os.path.join(D, next(f for f in os.listdir(D) if f.startswith(f"b0_s{STEP}_row_map")))
    row_map = np.fromfile(rm_path, dtype=np.uint32).astype(np.int64)
    mod = tap_bf16_wide(D, b, "adaln_mod")
    hidden = np.asarray(np.load(a.prev_out), dtype=np.float32) if a.prev_out else tap_bf16_wide(D, b, "hidden_in")
    if a.emu_tables:
        # 2026-12-04 R08c fix: build_positions() column mapping is WRONG for
        # audio/video rows (oracle uses t=invf[0:16], h/w = shifted invf[1:]
        # with per-axis pos offsets; only rows 0..86 text agree). The oracle
        # table files (b0_rope_*_table) are row-exact vs engine taps (cos 1.0),
        # so prefer them; keep build_positions only as last-resort fallback.
        _oc = os.path.join(D, next((f for f in os.listdir(D) if f.startswith("b0_rope_cos_table")), ""))
        _os = os.path.join(D, next((f for f in os.listdir(D) if f.startswith("b0_rope_sin_table")), ""))
        if _oc and _os:
            ctab = np.fromfile(_oc, dtype=np.float32).reshape(N_TOK, 48)
            stab = np.fromfile(_os, dtype=np.float32).reshape(N_TOK, 48)
        else:
            ctab, stab = build_positions(invf)
    else:
        ctab = np.fromfile(os.path.join(D, next(f for f in os.listdir(D) if f.startswith("b0_rope_cos_table"))), dtype=np.float32).reshape(N_TOK, 48)
        stab = np.fromfile(os.path.join(D, next(f for f in os.listdir(D) if f.startswith("b0_rope_sin_table"))), dtype=np.float32).reshape(N_TOK, 48)
    rows = []
    def emit(stage, emu, ref, gating=True):
        """Compare with layout-agnostic alignment and return the value the next
        stage should consume: the aligned ref view when re-anchoring is on and
        alignment passed (cos>0.9999), else the emu value (cumulative-drift
        mode via --no-reanchor)."""
        emu = np.asarray(emu, np.float32)
        Wx = emu.shape[1]
        cands = align_candidates(np.atleast_2d(ref), Wx)
        if not cands:
            rows.append((b, stage, "nan", "-", "-", "-", "-", "PSEUDO[no-layout]"))
            print(f"b{b} {stage:18s} cos=nan PSEUDO[no-layout] (ref {ref.shape} vs emu {emu.shape})")
            return None
        scored = {nm: stats(emu, view)[0] for nm, view in cands.items()}
        best = max(scored, key=scored.get)
        bestv = cands[best]
        cos, rmse, mx, mu, xu = stats(emu, bestv)
        # robust ulp stats: near-zero-ref cancellation tails blow up mean/max;
        # R08 FINDINGS standard is cos envelope + fraction of elements >2ulp.
        ebv = bf16r(emu).astype(np.float64).ravel(); rv = np.asarray(bestv, np.float64).ravel()
        mg = np.abs(rv) + 1e-30
        du = np.abs(ebv - rv) / (mg * 2 ** np.floor(np.log2(mg)) * 2 ** -7)
        du = du[np.isfinite(du)]
        med = float(np.median(du))
        relrmse = rmse / (float(np.sqrt((rv ** 2).mean())) + 1e-30)
        if not np.isfinite(cos):
            ok = "PSEUDO"
        elif cos > 0.9999 and relrmse < 0.01 and med < 8:
            ok = "OK"
        elif not gating and bestv.shape != emu.shape and scored[best] < 0.9:
            ok = "PSEUDO"
        else:
            ok = "DIVERGE"
        lay = "" if list(cands) == ["direct"] else f"[align {best}]"
        rows.append((b, stage, f"{cos:.6f}", f"{rmse:.3e}", f"{mx:.3e}", f"{med:.2f}", f"{relrmse:.5f}", ok + lay))
        print(f"b{b} {stage:18s} cos={cos:.6f} rel_rmse={relrmse:.5f} ulp_med={med:.2f} {ok}{lay}")
        if ANCHOR and cos > 0.9999 and bestv.shape == emu.shape:
            return np.asarray(bestv, np.float32)
        return emu
    # modulation: engine row_map indexes the full 9-row time-slot table globally
    # (step0 -> rows 0/1/2 = vid/aud/txt; step1 -> rows 5/6/7 = aud/vid/txt, verified from dumps)
    M = mod[row_map].reshape(-1, 6, HID)
    sh1, sc1, g1, sh2, sc2, g2 = [M[:, i] for i in range(6)]
    eps = 1e-5
    h0 = bf16r(rms(hidden, w1, eps))
    adaln_out = bf16r(h0 * (1.0 + sc1) + sh1)
    adaln_out = bf16r(emit("attn_adaln_out", adaln_out, tap_bf16_wide(D, b, "attn_adaln_out")))
    qkv = bf16r((bf16r(adaln_out) @ Wqkv.T).astype(np.float32))
    qkv = bf16r(emit("qkv_pre_norm", qkv, tap_bf16_wide(D, b, "qkv_pre_norm")))
    qkv4 = qkv.reshape(N_TOK, HEADS, 3, DIM)
    q, k, v = (x.reshape(N_TOK, INNER) for x in (qkv4[:, :, 0], qkv4[:, :, 1], qkv4[:, :, 2]))
    qn = bf16r(rms(bf16r(q).reshape(-1, DIM), wq, eps).reshape(N_TOK, INNER))
    kn = bf16r(rms(bf16r(k).reshape(-1, DIM), wk, eps).reshape(N_TOK, INNER))
    qpr = bf16r(apply_rope_std(qn, ctab, stab)); kpr = bf16r(apply_rope_std(kn, ctab, stab))
    qpr = bf16r(emit("q_post_rope", qpr, tap_bf16_wide(D, b, "q_post_rope")))
    kpr = bf16r(emit("k_post_rope", kpr, tap_bf16_wide(D, b, "k_post_rope")))
    v = bf16r(emit("v_after_qkv", v, tap_bf16_wide(D, b, "v_after_qkv")))
    ao = bf16r(attention(bf16r(qpr), bf16r(kpr), bf16r(v), 1 / np.sqrt(128.0)))
    ao = bf16r(emit("attention_out", ao, tap_bf16_wide(D, b, "attention_out")))
    proj = bf16r((ao @ Wout.T).astype(np.float32))
    proj = bf16r(emit("out_proj_out", proj, tap_bf16_wide(D, b, "out_proj_out")))
    res = bf16r(bf16r(hidden) + bf16r(proj * g1))
    res = bf16r(emit("post_attn_hidden", res, tap_bf16_wide(D, b, "post_attn_hidden")))
    h2 = bf16r(bf16r(rms(bf16r(res), w2, eps)) * (1.0 + sc2) + sh2)
    h2 = bf16r(emit("mlp_adaln_in", h2, tap_bf16_wide(D, b, "mlp_adaln_in"), gating=False))
    fc1 = bf16r((bf16r(h2) @ Wfc1.T).astype(np.float32))
    fc1 = bf16r(emit("fc1_out", fc1, tap_bf16_wide(D, b, "fc1_out")))
    gate, val = fc1[:, :14336], fc1[:, 14336:]
    act = bf16r((val * gate / (1.0 + np.exp(-gate))).astype(np.float32))
    act = bf16r(emit("swiglu_out", act, tap_bf16_wide(D, b, "swiglu_out")))
    fc2 = bf16r((act @ Wfc2.T).astype(np.float32))
    fc2 = bf16r(emit("fc2_out", fc2, tap_bf16_wide(D, b, "fc2_out")))
    out = bf16r(bf16r(res) + bf16r(fc2 * g2)); out = bf16r(emit("block_out", out, tap_bf16_wide(D, b, "block_out")))
    if a.save_final:
        np.save(a.save_final, np.asarray(out, np.float32))
    new = not os.path.exists(a.csv)
    with open(a.csv, "a") as f:
        if new: f.write("block,stage,cos,rmse,maxabs,ulp_median,rel_rmse,verdict\n")
        for r in rows: f.write(",".join(map(str, r)) + "\n")
    div = [r[1] for r in rows if str(r[-1]).startswith("DIVERGE")]
    print(f"b{b} DONE diverge={div if div else 'none'}")

if __name__ == "__main__":
    main()
