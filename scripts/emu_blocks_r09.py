#!/usr/bin/env python3
# R09: per-DiT-block NumPy ladder (sd.cpp oracle semantics) vs h3.c engine
# step-0 taps, one block per invocation with streamed weight dequant
# (driver: scratch/sol/r09_blocks.sh). Semantics frozen by R08: engine-confirmed
# structure (std rope pairs, scale 1/sqrt128, no fold, no swiglu-norm) with the
# ORACLE rope table (positions x GGUF inv_freq, no 0.5 spatial scale).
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
    e, r = emu.astype(np.float64).ravel(), ref.astype(np.float64).ravel()
    cos = float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r) + 1e-30))
    eb = bf16r(emu).astype(np.float64).ravel()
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

STAGES = ["attn_adaln_out", "qkv_pre_norm", "q_post_rope", "k_post_rope",
          "v_after_qkv", "attention_out", "out_proj_out", "post_attn_hidden",
          "mlp_adaln_in", "fc1_out", "swiglu_out", "fc2_out", "block_out"]
SUFFIX = {"attn_adaln_out": "920x5376", "qkv_pre_norm": "920x21504",
          "q_post_rope": "920x7168", "k_post_rope": "920x7168", "v_after_qkv": "920x7168",
          "attention_out": "920x21504", "out_proj_out": "920x5376", "post_attn_hidden": "920x5376",
          "mlp_adaln_in": "920x5376", "fc1_out": "920x28672", "swiglu_out": "920x14336",
          "fc2_out": "920x5376", "block_out": "920x5376", "hidden_in": "920x5376",
          "adaln_mod": "0x32256"}

def find_tap(d_dir, blk, stage):
    pre = f"b{blk}_s0_"
    names = {"q_post_rope": "q_post_qknorm_rope", "k_post_rope": "k_post_qknorm_rope"}
    key = names.get(stage, stage)
    for f in os.listdir(d_dir):
        if f.startswith(pre + key) or (stage == "adaln_mod" and f.startswith(pre + "adaln_mod_table")):
            return os.path.join(d_dir, f)
    raise FileNotFoundError(f"tap {stage} blk{blk} in {d_dir}")

def tap_bf16(d_dir, blk, stage):
    p = find_tap(d_dir, blk, stage)
    raw = np.fromfile(p, dtype=np.uint16)
    per = {"adaln_mod": 32256}.get(stage)
    if per:
        return bf16_to_f32(raw).reshape(raw.size // per, per)
    return bf16_to_f32(raw).reshape(N_TOK, raw.size // N_TOK)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--block", type=int, required=True)
    ap.add_argument("--w-dir", default="/Volumes/SSD2T/tmp/h3_r09_w")
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--emu-tables", action="store_true", help="use oracle rope tables (refrope runs); else engine b0 tables")
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()
    b, W, D = a.block, a.w_dir, a.dump_dir
    def wraw(nm, shape):
        return np.fromfile(os.path.join(W, f"blocks_{b}_{nm}.f32.raw"), dtype=np.float32).reshape(*shape)
    Wqkv = wraw("attn_qkv_proj_weight", (21504, HID)); Wout = wraw("attn_out_proj_weight", (HID, INNER))
    Wfc1 = wraw("mlp_fc1_weight", (28672, HID));       Wfc2 = wraw("mlp_fc2_weight", (HID, 14336))
    w1 = wraw("norm1_weight", (HID,)); w2 = wraw("norm2_weight", (HID,))
    wq = wraw("attn_q_norm_weight", (DIM,)); wk = wraw("attn_k_norm_weight", (DIM,))
    invf = np.fromfile("/Volumes/SSD2T/tmp/h3_r08_emu/rope_inv_freq.f32.raw", dtype=np.float32)
    row_map = np.fromfile(find_tap(D, b, "row_map") if os.path.exists(os.path.join(D, f"b{b}_s0_row_map_920x1_u32.raw")) else find_tap(D, 0, "row_map"),
                          dtype=np.uint32).astype(np.int64)
    mod = tap_bf16(D, b, "adaln_mod")
    hidden = tap_bf16(D, b, "hidden_in")
    if a.emu_tables:
        ctab, stab = build_positions(invf)
    else:
        ctab = np.fromfile(os.path.join(D, next(f for f in os.listdir(D) if f.startswith("b0_rope_cos_table"))), dtype=np.float32).reshape(N_TOK, 48)
        stab = np.fromfile(os.path.join(D, next(f for f in os.listdir(D) if f.startswith("b0_rope_sin_table"))), dtype=np.float32).reshape(N_TOK, 48)
    rows = []
    def emit(stage, emu, ref):
        cos, rmse, mx, mu, xu = stats(emu, ref)
        ok = "OK" if (cos > 0.99995 and xu < 40) else "DIVERGE"
        rows.append((b, stage, f"{cos:.6f}", f"{rmse:.3e}", f"{mx:.3e}", f"{mu:.1f}", f"{xu:.1f}", ok))
        print(f"b{b} {stage:18s} cos={cos:.6f} ulp(mean/max)={mu:.1f}/{xu:.1f} {ok}")
    # per-token modulation chunks from engine's own fold rows (same as R08):
    # row_map values select the dumped slot/modality rows; step0 = first 3 rows.
    sel_max = int(row_map.max())
    mod_sel = mod[:3] if sel_max <= 2 else mod
    M = mod_sel[row_map].reshape(-1, 6, HID)
    sh1, sc1, g1, sh2, sc2, g2 = [M[:, i] for i in range(6)]
    eps = 1e-5
    h0 = bf16r(rms(hidden, w1, eps))
    adaln_out = bf16r(h0 * (1.0 + sc1) + sh1); emit("attn_adaln_out", adaln_out, tap_bf16(D, b, "attn_adaln_out"))
    qkv = bf16r((bf16r(adaln_out) @ Wqkv.T).astype(np.float32)); emit("qkv_pre_norm", qkv, tap_bf16(D, b, "qkv_pre_norm"))
    qkv4 = qkv.reshape(N_TOK, HEADS, 3, DIM)
    q, k, v = (x.reshape(N_TOK, INNER) for x in (qkv4[:, :, 0], qkv4[:, :, 1], qkv4[:, :, 2]))
    qn = bf16r(rms(bf16r(q).reshape(-1, DIM), wq, eps).reshape(N_TOK, INNER))
    kn = bf16r(rms(bf16r(k).reshape(-1, DIM), wk, eps).reshape(N_TOK, INNER))
    qpr = bf16r(apply_rope_std(qn, ctab, stab)); kpr = bf16r(apply_rope_std(kn, ctab, stab))
    emit("q_post_rope", qpr, tap_bf16(D, b, "q_post_rope"))
    emit("k_post_rope", kpr, tap_bf16(D, b, "k_post_rope"))
    emit("v_after_qkv", v, tap_bf16(D, b, "v_after_qkv"))
    ao = bf16r(attention(bf16r(qpr), bf16r(kpr), bf16r(v), 1 / np.sqrt(128.0)))
    ref_ao = tap_bf16(D, b, "attention_out")
    if ref_ao.shape[1] == 3 * INNER:
        cands = {f"cols{i}": stats(ao, ref_ao[:, i*INNER:(i+1)*INNER])[0] for i in range(3)}
        best = max(cands, key=cands.get)
        rows.append((b, "attention_out", f"{cands[best]:.6f}", "3xwide:" + best, "-", "-", "-", "OK" if cands[best] > 0.999 else "DIVERGE"))
        print(f"b{b} attention_out      [3x-wide best={best}] cos={cands[best]:.6f}")
    else:
        emit("attention_out", ao, ref_ao)
    proj = bf16r((ao @ Wout.T).astype(np.float32)); emit("out_proj_out", proj, tap_bf16(D, b, "out_proj_out"))
    res = bf16r(bf16r(hidden) + bf16r(proj * g1)); emit("post_attn_hidden", res, tap_bf16(D, b, "post_attn_hidden"))
    h2 = bf16r(bf16r(rms(bf16r(res), w2, eps)) * (1.0 + sc2) + sh2); emit("mlp_adaln_in", h2, tap_bf16(D, b, "mlp_adaln_in"))
    fc1 = bf16r((bf16r(h2) @ Wfc1.T).astype(np.float32)); emit("fc1_out", fc1, tap_bf16(D, b, "fc1_out"))
    gate, val = fc1[:, :14336], fc1[:, 14336:]
    act = bf16r((val * gate / (1.0 + np.exp(-gate))).astype(np.float32)); emit("swiglu_out", act, tap_bf16(D, b, "swiglu_out"))
    fc2 = bf16r((act @ Wfc2.T).astype(np.float32)); emit("fc2_out", fc2, tap_bf16(D, b, "fc2_out"))
    out = bf16r(bf16r(res) + bf16r(fc2 * g2)); emit("block_out", out, tap_bf16(D, b, "block_out"))
    new = not os.path.exists(a.csv)
    with open(a.csv, "a") as f:
        if new: f.write("block,stage,cos,rmse,maxabs,ulp_mean,ulp_max,verdict\n")
        for r in rows: f.write(",".join(map(str, r)) + "\n")
    div = [r[1] for r in rows if r[-1] == "DIVERGE"]
    print(f"b{b} DONE diverge={div if div else 'none'}")

if __name__ == "__main__":
    main()
