#!/usr/bin/env python3
"""Merge per-case evidence JSONs + oracle meta + mem/sha/git stamps into
metrics.json for the R4 Metal IQ1_S acceptance run."""
import json, glob, os, re, subprocess, sys

EV = sys.argv[1] if len(sys.argv) > 1 else "docs/evidence/r4_metal_iq1s_20261128"
REPO = os.path.dirname(os.path.dirname(os.path.dirname(EV)))

def jload(p):
    try:
        return json.load(open(p))
    except Exception:
        return None

def stages():
    d = {}
    try:
        for line in open(os.path.join(EV, "stage_rc.txt")):
            m = re.match(r"(\w+) rc=(-?\d+)", line.strip())
            if m:
                d[m.group(1)] = int(m.group(2))
    except FileNotFoundError:
        pass
    return d

def swap_mb(p):
    try:
        t = open(p).read()
        m = re.search(r"used = ([0-9.]+)M", t)
        return float(m.group(1)) if m else None
    except FileNotFoundError:
        return None

cases = []

r = jload(os.path.join(EV, "registry.json"))
if r is not None:
    cases.append({"case": "registry", "rc": 0 if r.get("pass") else 1,
                  "pass": r.get("pass"),
                  "detail": f"{r.get('checked_total')} types checked, "
                            f"{r.get('mismatches')} mismatches"})

s = jload(os.path.join(EV, "scan.json"))
if s is not None:
    cases.append({"case": "scan_532_tensor_shapes", "rc": 0 if s.get("pass") else 1,
                  "pass": s.get("pass"),
                  "detail": f"{s.get('bound_ok')}/{s.get('tensors_total')} bound, "
                            f"{s.get('geometry_violations')} geom viol, "
                            f"iq1_s {s.get('iq1s_tensors')} "
                            f"({s.get('weight_bytes_iq1s',0)/1e6:.1f} MB), "
                            f"footprint delta {s.get('phys_footprint_delta',0)/1e6:.1f} MB"})

t3 = jload(os.path.join(EV, "3way.json"))
n3way_pass = 0
worst_mine_cpu = 0.0
worst_mine_oracle = 0.0
nan_total = 0
if t3 is not None:
    for e in t3.get("tensors", []):
        ok = bool(e.get("pass"))
        n3way_pass += ok
        nan_total += int(e.get("nan_mine", 0))
        def rel_of(key):
            v = e.get(key) or {}
            return v.get("rel")
        rc_, rm, ro = rel_of("mine_vs_cpuref"), rel_of("mine_vs_sdcpp_metal"), rel_of("mine_vs_sdcpp_cpu")
        if rc_ is not None: worst_mine_cpu = max(worst_mine_cpu, rc_)
        for v in (rm, ro):
            if v is not None: worst_mine_oracle = max(worst_mine_oracle, v)
        cases.append({"case": f"3way:{e['tensor']}", "rc": 0 if ok else 1,
                      "pass": ok,
                      "oracle_metal_present": e.get("oracle_metal_present"),
                      "oracle_cpu_present": e.get("oracle_cpu_present"),
                      "mine_vs_cpuref": e.get("mine_vs_cpuref"),
                      "mine_vs_sdcpp_metal": e.get("mine_vs_sdcpp_metal"),
                      "mine_vs_sdcpp_cpu": e.get("mine_vs_sdcpp_cpu"),
                      "nan_mine": e.get("nan_mine")})

neg = jload(os.path.join(EV, "negatives.json"))
if neg is not None:
    for c in neg.get("checks", []):
        cases.append({"case": f"negatives:{c['check']}",
                      "rc": 0 if c.get("pass") else 1, "pass": c.get("pass"),
                      "detail": c.get("note") or c.get("message") or ""})

bm = jload(os.path.join(EV, "bench_mine.json"))
bench = []
if bm is not None:
    oracle_med = {}
    try:
        for line in open(os.path.join(EV, "oracle_meta.jsonl")):
            o = json.loads(line)
            oracle_med[(o["mode"], o["name"])] = o["median_ms"]
    except FileNotFoundError:
        pass
    for e in bm.get("tensors", []):
        nm = e.get("tensor") or e.get("name")
        mine = e["median_ms"]
        om = oracle_med.get(("metal", nm))
        oc = oracle_med.get(("cpu", nm))
        bench.append({"tensor": nm, "tokens": bm.get("tokens"),
                      "mine_median_ms": mine,
                      "sdcpp_metal_median_ms": om, "sdcpp_cpu_median_ms": oc,
                      "speedup_vs_sdcpp_metal": round(om / mine, 2) if om and mine else None,
                      "speedup_vs_sdcpp_cpu": round(oc / mine, 2) if oc and mine else None})
        cases.append({"case": f"bench:{nm}", "rc": 0 if mine > 0 else 1,
                      "pass": mine > 0,
                      "mine_median_ms": mine,
                      "sdcpp_metal_median_ms": om, "sdcpp_cpu_median_ms": oc})

bf16_rc = stages().get("bf16")
if bf16_rc is not None:
    log = ""
    try:
        log = open(os.path.join(EV, "bf16_regression.log")).read()
    except FileNotFoundError:
        pass
    cases.append({"case": "bf16_regression", "rc": bf16_rc, "pass": bf16_rc == 0,
                  "detail": log.strip().splitlines()[-1] if log.strip() else ""})

sha = git = ""
try:
    sha = open(os.path.join(EV, "model_sha256.txt")).read().split()[0]
except Exception:
    pass
try:
    lines = open(os.path.join(EV, "git_stamp.txt")).read().splitlines()
    git = lines[0]
except Exception:
    pass

st = stages()
overall = all(c.get("pass") for c in cases) and len(cases) >= 20 and \
        st.get("test", 1) == 0 and st.get("oracle_metal", 1) == 0 and \
        st.get("oracle_cpu", 1) == 0 and st.get("bf16", 1) == 0

metrics = {
    "run": "R4 Metal IQ1_S fused kernel — 3-way + scan + negatives + bench x2 + bf16",
    "repo_head_gitstamp": git,
    "model_sha256": sha,
    "stage_rcs": st,
    "swap_used_mb_before": swap_mb(os.path.join(EV, "mem_before.txt")),
    "swap_used_mb_after": swap_mb(os.path.join(EV, "mem_after.txt")),
    "cases": cases,
    "bench_vs_sdcpp_oracle": bench,
    "summary": {
        "cases_total": len(cases),
        "cases_pass": sum(1 for c in cases if c.get("pass")),
        "3way_tensors_pass": n3way_pass,
        "3way_worst_mine_vs_cpu_ref": worst_mine_cpu,
        "3way_worst_mine_vs_sdcpp": worst_mine_oracle,
        "nan_total": nan_total,
        "overall_pass": overall,
    },
}
out = os.path.join(EV, "metrics.json")
json.dump(metrics, open(out, "w"), indent=2)
print(json.dumps(metrics["summary"], indent=2))
print(f"wrote {out}")
sys.exit(0 if overall else 1)
