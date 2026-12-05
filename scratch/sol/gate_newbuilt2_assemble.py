#!/usr/bin/env python3
"""gate_newbuilt2_assemble.py — assemble p4e_pair_gate_newbuilt2.json from:
  - both new arm dirs under EV (p4f_newbuilt2 engine, p4g_newbuilt2 candidate)
  - baseline dir p4f_nativepost640 (old engine arm) + golden p4b_eager640_taps
  - tap_compare2 outputs (scratch/sol/newbuilt2_tapcmp_{engine,cand,enginepostfix}.txt if present)
  - runner DONE lines in scratch/sol/newbuilt_gate_round.log
Metrics per arm: tap NaN/Inf rate (float taps vs own manifest), first NaN tap, mp4 black-frame
ratio (ffmpeg signalstats: flat YAVG<=16), mp4 sha, tap-divergence vs golden summary.
Writes scratch/sol/p4e_pair_gate_newbuilt2.json. Stdlib+numpy via uv.
"""
import csv, glob, json, os, subprocess, sys, time
import numpy as np

R = "/Users/cyliu99/AI/h3c_mac_20261125/h3c"
S = os.path.join(R, "scratch/sol")
EV = "/Volumes/SSD2T/h3c_evidence_20261126"
GOLDEN = os.path.join(EV, "p4b_eager640_taps")

def retry_read(fn, tries=5):
    for i in range(tries):
        try:
            return fn()
        except InterruptedError:
            time.sleep(0.5 * (i + 1))
    raise RuntimeError("retry exhausted")

def load_arr(path, dtype):
    raw = retry_read(lambda: open(path, "rb").read())
    if dtype == "f32": return np.frombuffer(raw, dtype=np.float32)
    if dtype == "f64": return np.frombuffer(raw, dtype=np.float64)
    if dtype in ("i32", "u32", "i64"): return None
    u = np.frombuffer(raw, dtype=np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32)  # bf16/f16

def load_index(d):
    idx = {}
    def rd():
        with open(os.path.join(d, "manifest.tsv")) as f:
            return list(f)
    for line in retry_read(rd):
        p = line.rstrip("\n").split("\t")
        if len(p) < 5: continue
        tap, dtype = p[0], p[3]
        g = glob.glob(os.path.join(d, f"{tap}_*_{dtype}.raw")) or glob.glob(os.path.join(d, f"{tap}.raw"))
        if g: idx[tap] = (g[0], dtype)
    return idx

def nan_scan(d):
    idx = load_index(d)
    tot = bad = 0
    first = None
    per = {}
    for tap, (path, dtype) in idx.items():
        a = load_arr(path, dtype)
        if a is None: continue
        n = int(np.isnan(a).sum() + np.isinf(a).sum())
        tot += a.size; bad += n
        if n: per[tap] = n
        if n and first is None: first = tap
    return {"float_elements": tot, "nan_inf_count": bad,
            "nan_inf_rate": (bad / tot) if tot else None,
            "first_nan_tap": first, "taps_with_nan": len(per), "nan_per_tap_top": dict(sorted(per.items(), key=lambda kv: -kv[1])[:10])}

def black(mp4):
    if not os.path.exists(mp4) or os.path.getsize(mp4) == 0:
        return {"error": "missing or empty mp4"}
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", mp4, "-vf",
                        "signalstats,metadata=print:file=-", "-f", "null", "-"],
                       capture_output=True, text=True)
    out = subprocess.run(["awk",
        '/lavfi.signalstats.YAVG=/ {v=$0; sub(/.*=/,"",v); n++; s+=v; if(v+0<=16)b++} '
        '/lavfi.signalstats.YMIN=/ {v=$0; sub(/.*=/,"",v); mn=v} '
        '/lavfi.signalstats.YMAX=/ {v=$0; sub(/.*=/,"",v); if(mn!="" && mn==v) flat++; mn=""} '
        'END {if(!n){printf "NO_FRAMES"; exit} printf "%d %d %d %.1f", n, b, flat+0, s/n}',
        ], input=r.stdout, capture_output=True, text=True)
    p = out.stdout.split()
    if len(p) < 4: return {"error": "no frames", "raw": out.stdout}
    n, b, flat, mean = int(p[0]), int(p[1]), int(p[2]), float(p[3])
    return {"frames": n, "black_frames": b, "black_ratio": b / n, "flat_constant_frames": flat, "mean_yavg": mean}

def sha(path):
    if not os.path.exists(path): return None
    def rd():
        h = __import__("hashlib").sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""): h.update(chunk)
        return h.hexdigest()
    try: return retry_read(rd)
    except Exception as e: return f"ERR {e}"

def tapcmp_summary(path):
    if not os.path.exists(path): return None
    txt = retry_read(lambda: open(path).read())
    res = {}
    for line in txt.splitlines():
        if line.startswith("common taps="): res["common_taps"] = line.split()[0].split("=")[1]
        if line.startswith("FIRST-NAN"): res["first_nan"] = line
        if line.startswith("DIFF tap="): res.setdefault("diff_taps_seen", []).append(line.split("=", 1)[1].split(" ")[0])
        if line.startswith("SUMMARY"): res["summary"] = line.split("SUMMARY")[1].strip()
        if line.startswith("NAN_FIRST"): res["nan_first_tuple"] = line.split("NAN_FIRST")[1].strip()
    return res

def main():
    log = open(os.path.join(S, "newbuilt_gate_round.log")).read() if os.path.exists(os.path.join(S, "newbuilt_gate_round.log")) else ""
    done = {}
    for line in log.splitlines():
        if line.startswith("ARM_DONE tag="):
            parts = dict(kv.split("=", 1) for kv in line.split()[1:])
            done[parts["tag"]] = parts
    out = {"round": "newbuilt2",
           "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "runner": "scratch/sol/run_p4e_pair_newbuilt2.sh (run_gate_pair.py did not exist in repo; role implemented per chain_p4f.sh/run_chain.py conventions)",
           "contract": "640x352x25f steps20 seed1 golden-cat prompt; taps H3_DUMP_STEPS=0,1,10,19 H3_DUMP_TAPS=b0_s*,b49_s*,e*,step0_*",
           "model_native_v2_binary_sha": "32469a49dc259f327aa47ca37bb2eb02e10665ae652f7e168591996237daaa3e",
           "candidate_asset": {"path": "/Volumes/SSD2T/models/MiniMax-H3-h3c-built/minimax_h3_ref2va_int8_convrot_h3c.safetensors",
                               "sha256": "0a52549c0893f6c90c892bf6e806fcd96dc16e7411ea62c1c807b39d43d95653",
                               "size_bytes": 34038912128, "verified": True},
           "golden_dir": GOLDEN, "arms": {}, "baseline_old_engine_arm": {}, "tapcmp": {}}
    for tag, name in (("p4f_newbuilt2", "engine"), ("p4g_newbuilt2", "candidate")):
        d = os.path.join(EV, tag)
        if not os.path.isdir(d) or not os.path.exists(os.path.join(d, "manifest.tsv")):
            out["arms"][name] = {"dir": d, "error": "arm dir/manifest missing", "runner_done": done.get(tag)}
            continue
        mp4 = os.path.join(d, "out.mp4")
        out["arms"][name] = {"dir": d, "model": ("model_native_v2" if name == "engine" else "h3c-built(newbuilt)"),
                             "runner_done": done.get(tag), "mp4_sha": sha(mp4),
                             "video": black(mp4), "taps": nan_scan(d)}
        tc = os.path.join(S, f"newbuilt2_tapcmp_{name}.txt")
        out["tapcmp"][name] = tapcmp_summary(tc)
    bd = os.path.join(EV, "p4f_nativepost640")
    out["baseline_old_engine_arm"] = {"dir": bd,
        "claimed_result": "prior round claimed black 100% + NaN in generation chain (scratch/sol/2026-11-28_autonomous_research_log.md; the file p4e_pair_gate_enginefixed2.json named by the parent task does not exist in repo/evidence/git)",
        "measured_video": black(os.path.join(bd, "out.mp4")),
        "measured_taps": nan_scan(bd)}
    out["tapcmp"]["enginepostfix_baseline"] = tapcmp_summary(os.path.join(S, "newbuilt2_tapcmp_enginepostfix.txt"))
    out["golden_video_reference"] = black(os.path.join(GOLDEN, "out.mp4"))
    # verdict
    eng, cand = out["arms"].get("engine", {}), out["arms"].get("candidate", {})
    def is_black(arm): 
        v = arm.get("video") or {}
        return v.get("black_ratio") == 1.0 if "black_ratio" in v else None
    oldb = ((out["baseline_old_engine_arm"].get("measured_video") or {}).get("black_ratio"))
    cb = (cand.get("video") or {}).get("black_ratio")
    out["verdict"] = {"old_engine_black_ratio_measured": oldb,
                      "candidate_black_ratio": cb,
                      "black_screen_lifted_on_candidate": (cb is not None and cb < 0.5),
                      "note": "black_ratio = frames with YAVG<=16 (8-bit video black) / frames"}
    path = os.path.join(S, "p4e_pair_gate_newbuilt2.json")
    with open(path, "w") as f: json.dump(out, f, indent=2, ensure_ascii=False)
    print(json.dumps(out["verdict"], indent=1))
    print("WROTE", path)

main()
