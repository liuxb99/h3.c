#!/usr/bin/env python3
"""R08b final-head emulation (CPU-only), validated semantics.

FACTS (probe-validated vs engine AC step0 taps, 2026-12-02/03):
- engine head input = b49 block_out video rows h[152:920] (bf16-stored;
  h3_dit.c:3616 final GEMM over video rows; AC tap
  b49_s0_block_out_920x5376_bf16.raw).
- final head APPLIES adaLN modulation (cracked 2026-12-03): table =
  t=0.0 time-embed -> final_layer.adaln_proj (bf16 single-round GEMM);
  fused kernel (h3_shaders.metal:3397 h3_adaln_linear_bf16): out = bf16(
  sum_16tile fma( bf16(xn*(1+scale)+shift) , Wf32 ) + bias_f32_seed);
  shift_slot=0, scale_slot=1; normed never rounded separately — the single
  bf16 round is at the modulated state. Ported from probe r08b_head_v5.py:
  cos(pred, s0_model_raw) = -0.998 (was -0.9777 unmodded; affine-solve
  ceiling 0.9984 = bf16 rounding floor). --no-mod reproduces legacy path.
- s0_model_raw tap is UNPATCHED latent order (meta.txt: tap_order
  unpatched_c_t_h_w). Engine h3_dit_unpatchify_video (h3_dit.c:~4540):
  flat rows in patchify order (t,hp,wp,c,dh,dw) -> latent flat
  ((c*T+t)*H + h)*W + w. Identical element permutation either way.
- model_raw = -velocity (established earlier); validate sign vs oracle.
"""
import argparse
import json

import numpy as np

AD = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/"
W8 = "/Volumes/SSD2T/tmp/h3_r08_emu/"
ORA = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/"
HID, VP, VROWS, VSTART = 5376, 96, 768, 152
NDIM, T, HH, WW = 24, 12, 16, 16
N = NDIM * T * HH * WW  # 73728


def u16f(p):
    return (np.fromfile(p, np.uint16).astype(np.uint32) << 16).view(np.float32)


def cos(a, b):
    a = np.ravel(a).astype(np.float64); b = np.ravel(b).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))


def unpatchify_video(flat_rows):
    """h3_dit_unpatchify_video: rows in (t,hp,wp,c,dh,dw) order -> latent c-major flat."""
    lat = np.empty(N, np.float32)
    i = 0
    for t in range(T):
        for h in range(0, HH, 2):
            for w in range(0, WW, 2):
                for c in range(NDIM):
                    for dh in range(2):
                        for dw in range(2):
                            lat[((c * T + t) * HH + (h + dh)) * WW + (w + dw)] = flat_rows[i]
                            i += 1
    return lat


def load_b49(path, kind=None):
    if path.endswith(".npy"):
        a = np.load(path)
        if a.dtype == np.uint16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        if a.dtype == np.float32:
            f = a.astype(np.float32)
            # packed bf16-in-f32 detection: low 16 mantissa bits all zero
            if np.all((f.view(np.uint32) & 0xFFFF) == 0):
                return f
            return f
        return a.astype(np.float32)
    if kind == "bf16":
        return u16f(path)
    if kind == "f32":
        return np.fromfile(path, dtype=np.float32)
    raise SystemExit(f"unknown --b49-raw-kind {kind!r} for {path}")


def v5_time_table_row0():
    """Engine schedule->final table row for step0: t=0.0 time-embedding ->
    final_layer.adaln_proj (bf16 GEMM, single round). Proven in v5 probe
    (scratch r08b_head_v5.py): gives 0.998 vs engine s0_model_raw.
    Returns (shift[5376], scale[5376]) f64."""
    import os
    import struct

    FL = "/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/transformer/"
    need = {"time_embedder.proj_in.weight", "time_embedder.proj_in.bias",
            "time_embedder.proj_out.weight", "time_embedder.proj_out.bias",
            "final_layer.adaln_proj.linear.weight", "final_layer.adaln_proj.linear.bias"}
    Wt = {}
    for sf in sorted(f for f in os.listdir(FL) if f.endswith(".safetensors")):
        with open(FL + sf, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            for k, v in hdr.items():
                if k in need:
                    s, e = v["data_offsets"]
                    f.seek(8 + n + s)
                    dt = {"BF16": np.uint16, "F32": np.float32}[v["dtype"]]
                    Wt[k] = np.frombuffer(f.read(e - s), dt).reshape(v["shape"])

    def bf2f(a):
        return (a.astype(np.uint32) << 16).view(np.float32)

    def f2b(a):
        u = np.asarray(a, np.float32).view(np.uint32)
        return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).view(np.float32)

    tin_w = Wt["time_embedder.proj_in.weight"].astype(np.float64)
    tin_b = Wt["time_embedder.proj_in.bias"].astype(np.float64)
    tout_w = Wt["time_embedder.proj_out.weight"].astype(np.float64)
    tout_b = Wt["time_embedder.proj_out.bias"].astype(np.float64)
    fin_w = bf2f(Wt["final_layer.adaln_proj.linear.weight"]).astype(np.float64)
    fin_b = bf2f(Wt["final_layer.adaln_proj.linear.bias"]).astype(np.float64)
    feats = np.concatenate([np.ones(128, np.float32), np.zeros(128, np.float32)]).astype(np.float64)
    h = np.asarray(feats @ tin_w.T + tin_b, np.float32)
    h = np.asarray(h / (1.0 + np.exp(-h.astype(np.float64))), np.float32)
    o = np.asarray(h.astype(np.float64) @ tout_w.T + tout_b, np.float32)
    ob = np.asarray(f2b(o) / (1.0 + np.exp(-f2b(o).astype(np.float64))), np.float32)
    tab = f2b(np.asarray(f2b(ob).astype(np.float64) @ fin_w.T + fin_b, np.float32)).astype(np.float64)
    return tab[:HID], tab[HID:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b49", required=True, help="b49 block_out: npy or raw (see --b49-raw-kind)")
    ap.add_argument("--b49-raw-kind", default=None, choices=["bf16", "f32"])
    ap.add_argument("--out-npy", default=None, help="save predicted velocity latent (24,12,16,16) f32")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--no-mod", action="store_true",
                    help="skip final adaLN modulation (legacy pre-v5 behavior, cos ~0.978)")
    a = ap.parse_args()

    def f2b(a):
        u = np.asarray(a, np.float32).view(np.uint32)
        return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16).view(np.float32)

    hid = load_b49(a.b49, a.b49_raw_kind).reshape(-1, HID)
    x = hid[VSTART:VSTART + VROWS]
    nw = np.fromfile(W8 + "final_layer_norm_weight.f32.raw", dtype=np.float32)
    W = np.fromfile(W8 + "final_layer_video_out_weight.f32.raw", dtype=np.float32).reshape(VP, HID)
    b = np.fromfile(W8 + "final_layer_video_out_bias.f32.raw", dtype=np.float32)
    # engine strided 256-lane + halving-tree RMS (matches metal kernel exactly)
    acc = np.zeros((VROWS, 256), np.float32)
    xs = hid[VSTART:VSTART + VROWS]
    for base in range(0, HID, 256):
        c = xs[:, base:base + 256]
        acc = acc + c * c
    off = 128
    while off:
        acc[:, :off] = acc[:, :off] + acc[:, off:off * 2]
        off //= 2
    inv = 1.0 / np.sqrt(acc[:, 0] / np.float32(HID) + 1e-5)
    xn = (xs.astype(np.float32) * np.asarray(inv, np.float32)[:, None]) * nw[None, :]
    if not a.no_mod:
        sh, sc = v5_time_table_row0()
        # fused kernel: single bf16 round at normed*(1+scale)+shift (shift_slot0, scale_slot1)
        xn = f2b(xn * (1.0 + np.float32(sc))[None, :] + np.float32(sh)[None, :]).astype(np.float32)
    out = (xn @ W.T).astype(np.float64) + b.astype(np.float64)
    vel_lat = -unpatchify_video(out.ravel())   # pred = -model_raw
    pred24 = vel_lat.reshape(NDIM, T, HH, WW)

    res = {"modulation": "v5-fused (shift+scale, single bf16 round)" if not a.no_mod else "none"}
    try:
        mr = np.fromfile(AD + "s0_model_raw_f32_73728x1_f32.raw", dtype=np.float32)
        res["cos_pred_vs_s0_model_raw"] = cos(vel_lat, mr)  # expect -0.998 (pred=-raw)
        res["normratio_vs_s0_model_raw"] = float(np.linalg.norm(vel_lat) / np.linalg.norm(mr))
    except FileNotFoundError:
        pass
    try:
        ora = np.fromfile(ORA + "step1_velocity_pred_16_16_12_26_1_f32.raw", dtype=np.float32)
        ov = ora[:N].reshape(NDIM, T, HH, WW)
        res["cos_pred_vs_oracle_v1"] = cos(pred24, ov)
        res["norm_ratio_vs_oracle"] = float(np.linalg.norm(pred24) / np.linalg.norm(ov))
        perch = [cos(pred24[c], ov[c]) for c in range(NDIM)]
        res["per_channel_cos_vs_oracle"] = [round(v, 4) for v in perch]
    except FileNotFoundError:
        pass
    res["b49_source"] = a.b49
    print(json.dumps(res, indent=1))
    if a.out_npy:
        np.save(a.out_npy, pred24)
        print("saved", a.out_npy)
    if a.out_json:
        with open(a.out_json, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
