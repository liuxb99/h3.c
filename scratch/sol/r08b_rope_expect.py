#!/usr/bin/env python3
"""R08b RoPE 期待值產生器/鑒別器（CPU-light，2026-12-04）.

從 dump 目錄讀 b0_layout_positions(f64, N×3 t,h,w) 與 b0_rope_cos/sin_table(f32)，
從 FL2VA safetensors 直接 seek 讀 rope.inv_freq（16×f32，64 bytes，不動 GPU），
按引擎 prepare_rope 公式（angle=row*48+axis*16+f = axis_val*scale * inv[f]，
scale 僅乘 h/w）重算 cos/sin，對每个候選 scale 給 bitwise/ulp 比對，
判別該 dump 實際使用的 spatial_rope_scale。

用法: r08b_rope_expect.py --dump DIR [--rows N(自動)] [--scales 0.5,1.0] [--out v.json]
"""
import argparse, glob, json, os, struct, sys
import numpy as np

INV_PATH = "/Volumes/SSD2T/models/MiniMax-H3-comfy-int8/FL2VA/transformer/model-00001-of-00013.safetensors"


def find(dump, tag):
    h = sorted(glob.glob(os.path.join(dump, tag + "_*.raw")))
    return h[0] if h else None


def load_f(dump, tag, dtype):
    p = find(dump, tag)
    if not p:
        return None
    return np.frombuffer(open(p, "rb").read(), dtype=dtype).copy()


def inv_freq_from_safetensors(path=INV_PATH):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        off = hdr["rope.inv_freq"]["data_offsets"][0]
        f.seek(8 + n + off)
        return np.frombuffer(f.read(64), dtype="<f4").copy()


def expect_tables(pos, inv, scale):
    axes = np.stack([pos[:, 0].astype(np.float32),
                     (pos[:, 1] * scale).astype(np.float32),
                     (pos[:, 2] * scale).astype(np.float32)], axis=1)
    ang = (axes.reshape(-1, 3, 1).astype(np.float32) * inv.reshape(1, 1, 16)).reshape(-1, 48)
    return np.cos(ang), np.sin(ang)


def ulp_hits(engine, eager):
    ulp = np.ldexp(np.ones_like(engine),
                   (np.floor(np.log2(np.maximum(np.abs(engine), 1e-30))) - 7).astype(np.int32))
    steps = np.abs(engine - eager) / ulp
    steps = np.where(engine == 0.0, 0.0, steps)
    return int((steps > 0.5).sum()), float(steps.max()), float(np.abs(engine - eager).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--scales", default="0.5,1.0")
    ap.add_argument("--inv", default=INV_PATH)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    pos = load_f(args.dump, "b0_layout_positions", "<f8")
    cos_t = load_f(args.dump, "b0_rope_cos_table", "<f4")
    sin_t = load_f(args.dump, "b0_rope_sin_table", "<f4")
    if pos is None or cos_t is None or sin_t is None:
        print("missing taps (positions/cos/sin)", file=sys.stderr)
        sys.exit(2)
    rows = args.rows or (cos_t.size // 48)
    pos = pos.reshape(-1, 3)[:rows]
    cos_t = cos_t.reshape(rows, 48)
    sin_t = sin_t.reshape(rows, 48)
    inv = inv_freq_from_safetensors(args.inv)
    verdict = {"dump": args.dump, "rows": rows, "candidates": {}, "scale": None}
    for s in [float(x) for x in args.scales.split(",")]:
        c, sn = expect_tables(pos, inv, s)
        ch, cm, ca = ulp_hits(cos_t, c)
        sh, sm, sa = ulp_hits(sin_t, sn)
        bit = bool(np.array_equal(c.astype(np.float32), cos_t) and np.array_equal(sn.astype(np.float32), sin_t))
        verdict["candidates"][str(s)] = {
            "cos_ulp_hits": ch, "cos_ulp_max": round(cm, 3), "cos_absmax": round(ca, 6),
            "sin_ulp_hits": sh, "sin_ulp_max": round(sm, 3), "sin_absmax": round(sa, 6),
            "bitwise": bit}
        if ch == 0 and sh == 0:
            verdict["scale"] = s
    verdict["pass"] = verdict["scale"] is not None
    text = json.dumps(verdict, indent=1)
    if args.out:
        open(args.out, "w").write(text)
    print(text)
    sys.exit(0 if verdict["pass"] else 1)


if __name__ == "__main__":
    main()
