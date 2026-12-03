#!/usr/bin/env python3
"""R08b 分塊對拍工具（CPU-light，2026-12-04）.

用途：引擎/emu dump 落盤後，逐 tap 對比 ref vs cand 張量，
輸出每鍵 MAE / maxabs / rel，並给 PASS(<=tol) / FAIL 判定。
只吃 numpy，單 tap 串流讀取（單一時刻記憶體 ≈ 最大單 tap），
不對整個 dump 做 load，避免高記憶體。

用法:
  python3 compare_taps.py --ref DIR_A --cand DIR_B [--glob '*_taps*.npz']
         [--tol-mae 0.02] [--tol-max 0.15] [--out verdict.json]
支援 .npz（每 key 一檔）或 .npy 目錄（檔名=key）。
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np


def keys_of(d: Path, pattern: str):
    if d.is_file():
        files = [d]
    else:
        files = sorted(d.rglob(pattern))
    return files


def load_one(f: Path, key=None):
    if f.suffix == ".npz":
        z = np.load(f, allow_pickle=False)
        if key is None:
            ks = list(z.keys())
            return {k: z[k] for k in ks}, ks
        return {key: z[key]}, [key]
    return {"": np.load(f, allow_pickle=False)}, [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--glob", default="*_taps*.npz")
    ap.add_argument("--tol-mae", type=float, default=0.02)
    ap.add_argument("--tol-max", type=float, default=0.15)
    ap.add_argument("--out", default="")
    ap.add_argument("--max-keys", type=int, default=0)
    args = ap.parse_args()

    ref_dir, cand_dir = Path(args.ref), Path(args.cand)
    ref_files = keys_of(ref_dir, args.glob)
    verdict = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "ref": str(ref_dir),
               "cand": str(cand_dir), "keys": [], "pass": None}
    n_done = fails = 0
    for rf in ref_files:
        rel = rf.relative_to(ref_dir) if ref_dir.is_dir() else Path(rf.name)
        cf = cand_dir / rel if cand_dir.is_dir() else cand_dir
        if not cf.exists():
            verdict["keys"].append({"key": str(rel), "err": "missing_cand"})
            fails += 1
            continue
        rk = None if rf.suffix != ".npz" else None
        rdata, rks = load_one(rf)
        cdata, cks = load_one(cf)
        for k in rks:
            if k not in cdata:
                verdict["keys"].append({"key": f"{rel}:{k}", "err": "missing_cand_key"})
                fails += 1
                continue
            a, b = rdata[k].astype(np.float32), cdata[k].astype(np.float32)
            if a.shape != b.shape:
                verdict["keys"].append({"key": f"{rel}:{k}", "err": f"shape {a.shape} vs {b.shape}"})
                fails += 1
                continue
            d = np.abs(a - b)
            mae, mx = float(d.mean()), float(d.max())
            denom = max(float(np.abs(a).mean()), 1e-9)
            rel_err = mae / denom
            ok = mae <= args.tol_mae and mx <= args.tol_max
            if not ok:
                fails += 1
            verdict["keys"].append({"key": f"{rel}:{k}", "shape": list(a.shape),
                                    "mae": round(mae, 6), "maxabs": round(mx, 6),
                                    "rel": round(rel_err, 6), "ok": ok})
            n_done += 1
        del rdata, cdata
        if args.max_keys and n_done >= args.max_keys:
            verdict["truncated_at_max_keys"] = True
            break
    verdict["n_compared"] = n_done
    verdict["fail_count"] = fails
    verdict["pass"] = (n_done > 0 and fails == 0)
    text = json.dumps(verdict, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text)
    print(text[:6000])
    sys.exit(0 if verdict["pass"] else 1)


if __name__ == "__main__":
    main()
