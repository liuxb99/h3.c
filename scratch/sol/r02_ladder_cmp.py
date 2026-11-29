#!/usr/bin/env python3
"""R02 2x2 ladder comparison vs oracle2 (CPU sampler taps, unpatched
c-major layout == oracle channel-major order for the first 24 channels).

Segments per cell per step:
  1 model_raw   : h3 raw DiT output vs oracle s{n}_eps (raw model output)
  2 pred        : h3 prediction after mode conversion vs oracle s{n}_eps
  3 update      : (latent_after - latent_before) vs oracle (x_{n+1} - x_n)
  4 latent_after: h3 latent after Euler vs oracle x_{n+1}
plus final latent vs oracle denoised_output.

usage: r02_ladder_cmp.py <cell A|B|C|D> [<cell> ...]
"""
import csv
import json
import math
import os
import sys

import numpy as np

D = "/Volumes/SSD2T/tmp/h3_r02_dumps"
CELLS = sys.argv[1:] or ["A", "B", "C", "D"]


def read_f32(path):
    a = np.fromfile(path, dtype=np.float32)
    if not np.all(np.isfinite(a)):
        return a, int(np.isnan(a).sum())
    return a, 0


def stats(h3, orc):
    if h3.shape != orc.shape:
        return {"shape_h3": list(h3.shape), "shape_oracle": list(orc.shape),
                "error": "shape mismatch"}
    a = h3.astype(np.float64)
    b = orc.astype(np.float64)
    na, nb = np.isnan(a).sum(), np.isnan(b).sum()
    if na or nb:
        return {"nan_h3": int(na), "nan_oracle": int(nb)}
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    cos = float(np.dot(a, b) / denom) if denom > 0 else None
    return {
        "cos": cos,
        "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
        "mean_h3": float(a.mean()), "mean_oracle": float(b.mean()),
        "std_h3": float(a.std()), "std_oracle": float(b.std()),
        "min_h3": float(a.min()), "max_h3": float(a.max()),
        "min_oracle": float(b.min()), "max_oracle": float(b.max()),
        "n": int(a.size),
    }


def load_oracle(cell_dir_maps):
    odir = f"{D}/taps_oracle2"
    rows = {}
    with open(f"{odir}/manifest.csv") as f:
        for r in csv.DictReader(f):
            if r["dtype"] != "f16":
                continue
            rows[r["name"]] = r
    out = {}
    for name, r in rows.items():
        shape = tuple(int(x) for x in r["shape"].split("x"))
        arr = np.frombuffer(open(f"{odir}/{name}", "rb").read(),
                            dtype=np.float16).reshape(shape)
        out[name] = arr
    return out


def main():
    orc = load_oracle(None)
    # oracle per-step quantities (26ch -> first 24, c-major, flatten)
    def oc(name):
        a = orc[name].astype(np.float32)
        c = min(24, a.shape[1])
        return np.ascontiguousarray(a[:, :c]).ravel()

    sig = [1.0, 0.0118694, 0.0]  # oracle discrete sequence (timesteps=2)
    x0 = oc("s0_model_input")  # == shared inject (verified earlier)
    eps0 = oc("s0_eps")
    eps1 = oc("s1_eps")
    x1 = x0 + (sig[1] - sig[0]) * eps0
    x2 = x1 + (sig[2] - sig[1]) * eps1
    oracle_steps = [
        {"latent_before": x0, "model_raw": eps0, "latent_after": x1},
        {"latent_before": x1, "model_raw": eps1, "latent_after": x2},
    ]
    final_oracle = np.ascontiguousarray(
        orc["denoised_output"].astype(np.float32)[:, :24]).ravel()

    report = {}
    selfcheck = stats(x2.astype(np.float32), final_oracle)
    report["_oracle_ladder_selfcheck"] = selfcheck
    for cell in CELLS:
        cdir = f"{D}/taps_cell_{cell}_cpu"
        if not os.path.isdir(cdir):
            report[cell] = {"error": f"missing {cdir}"}
            continue
        seg = {}
        for n in (0, 1):
            def tap(name):
                p = f"{cdir}/{name}"
                if not os.path.exists(p):
                    return None
                a, nan = read_f32(p)
                return a
            raw = tap(f"s{n}_model_raw_f32")
            pred = tap(f"s{n}_pred_f32")
            lat_a = tap(f"s{n}_latent_after_euler_f32")
            lat_b = x0 if n == 0 else tap("s0_latent_after_euler_f32")
            os_ = oracle_steps[n]
            entries = {}
            if raw is not None:
                entries["model_raw_vs_oracle_eps"] = stats(raw, os_["model_raw"])
            if pred is not None:
                entries["pred_vs_oracle_eps"] = stats(pred, os_["model_raw"])
            if lat_a is not None and lat_b is not None:
                upd_h3 = lat_a.astype(np.float64) - lat_b.astype(np.float64)
                upd_orc = (os_["latent_after"] - os_["latent_before"]
                           ).astype(np.float64)
                entries["euler_update_vs_oracle"] = stats(
                    upd_h3.astype(np.float32), upd_orc.astype(np.float32))
                entries["latent_after_vs_oracle"] = stats(
                    lat_a, os_["latent_after"])
            seg[f"step{n}"] = entries
        fin = tap("video_latent_final_f32")
        seg["final"] = ({"latent_vs_oracle_denoised": stats(fin, final_oracle)}
                        if fin is not None else {"error": "no final tap"})
        meta = {}
        mp = f"{cdir}/meta.txt"
        if os.path.exists(mp):
            meta = dict(l.split(" ", 1) for l in open(mp).read().splitlines()
                        if " " in l)
        seg["meta"] = meta
        report[cell] = seg
    out_path = "docs/evidence/h3_r02_20261129/tapcmp_2x2.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=1, ensure_ascii=False)
    print(f"wrote {out_path}")
    for cell, seg in report.items():
        if cell.startswith("_"):
            if "cos" in seg:
                print(f"oracle selfcheck: x2 vs denoised cos={seg['cos']:.4f}"
                      f" rmse={seg['rmse']:.4g}")
            continue
        if "error" in seg:
            print(cell, seg)
            continue
        line = [cell]
        for n in ("step0", "step1"):
            e = seg.get(n, {})
            for k in ("model_raw_vs_oracle_eps", "pred_vs_oracle_eps",
                      "euler_update_vs_oracle", "latent_after_vs_oracle"):
                v = e.get(k)
                if v and "cos" in v:
                    line.append(f"{n[-1]}:{k.split('_vs_')[0]}"
                                f"cos={v['cos']:.3f},rmse={v['rmse']:.2f}")
        fin = seg["final"].get("latent_vs_oracle_denoised")
        if fin and "cos" in fin:
            line.append(f"FINAL cos={fin['cos']:.3f} rmse={fin['rmse']:.2f}")
        print(" | ".join(line))


if __name__ == "__main__":
    main()
