#!/usr/bin/env python3
"""R08b final-head emulation (CPU-only), validated semantics.

FACTS (probe-validated vs engine AC step0 taps, 2026-12-02/03):
- engine head input = b49 block_out video rows h[152:920] (bf16-stored;
  h3_dit.c:3616 final GEMM over video rows; AC tap
  b49_s0_block_out_920x5376_bf16.raw).
- unmodded final head reproduces the engine s0_model_raw tap at cos=0.9777:
  inv = rsqrt(mean(x^2)+1e-5) (f32 row RMS), xn = x*inv*nw,
  out[patch-row-major] = xn @ W.T + b  with W = GGUF-dump
  final_layer_video_out_weight.f32.raw reshaped (96,5376) used as-is,
  bias f32, f32 GEMM. adaLN modulation at the final head is NOT applied
  in the engine CPU path (fold candidates all degrade cos: sc_first 0.09,
  sh_first 0.97@4.5x-norm; GGUF inventory has no final MLP weights).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b49", required=True, help="b49 block_out: npy or raw (see --b49-raw-kind)")
    ap.add_argument("--b49-raw-kind", default=None, choices=["bf16", "f32"])
    ap.add_argument("--out-npy", default=None, help="save predicted velocity latent (24,12,16,16) f32")
    ap.add_argument("--out-json", default=None)
    a = ap.parse_args()

    hid = load_b49(a.b49, a.b49_raw_kind).reshape(-1, HID)
    x = hid[VSTART:VSTART + VROWS]
    nw = np.fromfile(W8 + "final_layer_norm_weight.f32.raw", dtype=np.float32)
    W = np.fromfile(W8 + "final_layer_video_out_weight.f32.raw", dtype=np.float32).reshape(VP, HID)
    b = np.fromfile(W8 + "final_layer_video_out_bias.f32.raw", dtype=np.float32)
    inv = 1.0 / np.sqrt((x * x).mean(1, keepdims=True) + 1e-5)
    xn = x * inv * nw
    out = xn @ W.T + b
    vel_lat = -unpatchify_video(out.ravel())   # pred = -model_raw
    pred24 = vel_lat.reshape(NDIM, T, HH, WW)

    res = {}
    try:
        mr = np.fromfile(AD + "s0_model_raw_f32_73728x1_f32.raw", dtype=np.float32)
        res["cos_vs_s0_model_raw"] = cos(-vel_lat, -mr)  # sign-invariant full-dot
        res["cos_pred_vs_model_raw"] = cos(vel_lat, mr)  # -1 if pred=-raw matches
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
