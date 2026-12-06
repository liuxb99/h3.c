#!/usr/bin/env python3
"""MI-04 R22 guarded probe: 2-step dry run, footprint @10s, watchdog @20s.
Watchdog aborts (SIGTERM, rc=99) if the run threatens Strata/system:
swap_used > base+9.5GB | wired > 52.5% | compressed > 10GB | thrash | Strata TTFT > max(3s, 2x base).
Env H3_METAL_PURGE=off runs the A/B leg; default purge ON.
"""
import subprocess, time, os, sys, re, json, hashlib, urllib.request

REPO = "/Users/cyliu99/AI/wt-h3c-mi03"
STEPS = sys.argv[1] if len(sys.argv) > 1 else "2"
TAG = sys.argv[2] if len(sys.argv) > 2 else ("purgeON" if os.environ.get("H3_METAL_PURGE") != "off" else "purgeOFF")
D = f"/Users/cyliu99/AI/evidence/mi04_r22"
os.makedirs(D, exist_ok=True)
PAGE = 4096

def sysmem():
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)M", sw)
    mg = re.search(r"used\s*=\s*([\d.]+)G", sw)
    swap_g = float(m.group(1)) / 1024 if m else (float(mg.group(1)) if mg else -1)
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    def pages(pat):
        mm = re.search(pat + r"\s*:\s*([\d,]+)", vm)
        return int(mm.group(1).replace(",", "")) * PAGE / 2**30 if mm else 0.0
    wired = pages(r"Pages wired down"); comp = pages(r"Pages occupied by compressor")
    free = pages(r"Pages free"); inactive = pages(r"Pages inactive")
    return dict(swap=swap_g, wired_gb=wired, wired_frac=wired / 128.0, comp=comp,
                free=free, inactive=inactive)

def strata():
    try:
        raw = subprocess.run(["curl", "-s", "--max-time", "8", "http://127.0.0.1:8080/v1/models"],
                             capture_output=True, text=True, timeout=12).stdout
        sha = hashlib.sha256(raw.encode()).hexdigest()[:12]
        mid = json.loads(raw)["data"][0]["id"]
        body = json.dumps({"model": mid, "prompt": "hi", "max_tokens": 8, "temperature": 0})
        t0 = time.time()
        r = subprocess.run(["curl", "-s", "--max-time", "60", "-X", "POST", "http://127.0.0.1:8080/v1/completions",
                            "-H", "Content-Type: application/json", "--data-binary", body],
                           capture_output=True, text=True, timeout=70).stdout
        el = time.time() - t0
        j = json.loads(r)
        ch = j.get("choices", [{}])[0]
        n = len(ch.get("text") or "") or 1
        return dict(sha=sha, ttft=round(el, 2), rate=round(n / max(el, 0.01), 1))
    except Exception as e:
        return dict(sha="ERR", ttft=999.0, err=str(e))

def maxfootprint(text):
    best = 0
    for m in re.finditer(r"(?:Footprint|phys_footprint(?:_peak)?):\s*([\d.,]+)\s*(KB|MB|GB)", text, re.I):
        v = float(m.group(1).replace(",", "")) * {"KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}[m.group(2).upper()]
        best = max(best, v)
    return int(best)  # MB

base = sysmem(); sbase = strata()
TTFT_LIMIT = max(3.0, 2 * sbase["ttft"])
summary = dict(steps=STEPS, tag=TAG, base=base, strata_base=sbase, ttft_limit=TTFT_LIMIT)
log = open(f"{D}/probe_{STEPS}s_{TAG}.log", "w", buffering=1)
log.write(f"[base] {json.dumps(base)}\n[base] strata {json.dumps(sbase)}\n")

env = dict(os.environ, TMPDIR="/Volumes/SSD2T/tmp", H3_MEM_LOG="1",
           H3_R17_IDENTITY="off", H3_RUNS="1", H3_VAE_LOW_MEM="1", H3_STREAM_RGB="1")
cmd = ["./h3", "-d", "/Volumes/SSD2T/models/MiniMax-H3-h3c-built",
       "-p", "小橋流水人家",
       "--gguf", "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf",
       "--cond-file", "docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond",
       "--width", os.environ.get("H3_PROBE_W", "384"), "--height", os.environ.get("H3_PROBE_H", "224"), "--frames", "22",
       "--steps", STEPS, "--seed", os.environ.get("H3_PROBE_SEED", "7"),
       "-o", f"{D}/dry_{STEPS}s_{TAG}.mp4"]
p = subprocess.Popen(cmd, cwd=REPO, env=env,
                     stdout=open(f"{D}/rund_{STEPS}s_{TAG}.log", "wb"),
                     stderr=open(f"{D}/errd_{STEPS}s_{TAG}.log", "wb"))
t0 = time.time(); last_watch = 0; peak_mb = 0; peak_rss_mb = 0; abort = ""
prev_swap = base["swap"]
while p.poll() is None:
    t = round(time.time() - t0)
    try:
        out = subprocess.run(["footprint", "-p", str(p.pid)], capture_output=True, text=True, timeout=40).stdout
        log.write(f"===== t={t}s =====\n{out}\n")
        mb = maxfootprint(out); peak_mb = max(peak_mb, mb)
        log.write(f"[footprint-mb] t={t}s mb={mb} peak={peak_mb}\n")
    except Exception as e:
        log.write(f"===== t={t}s footprint ERR {e}\n")
    try:
        rss = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True, timeout=10).stdout.strip()
        if rss.isdigit(): peak_rss_mb = max(peak_rss_mb, int(rss) // 1024)
    except Exception:
        pass
    if t - last_watch >= 20:
        s = sysmem(); st = strata()
        log.write(f"[watch t={t}s] {json.dumps(s)} strata {json.dumps(st)}\n")
        if s["swap"] > base["swap"] + 9.5: abort = f"swap+{s['swap']-base['swap']:.1f}GB"
        elif s["wired_frac"] > 0.525: abort = f"wired {s['wired_frac']*100:.1f}%"
        elif s["comp"] > 10.0: abort = f"compressed {s['comp']:.1f}GB"
        elif s["free"] < 0.8 and s["swap"] > prev_swap + 0.8: abort = "thrash"
        elif st["ttft"] > TTFT_LIMIT: abort = f"strata ttft {st['ttft']}s sha {st['sha']}"
        prev_swap = s["swap"]
        if abort:
            log.write(f"[ABORT t={t}s] {abort} -> SIGTERM h3\n")
            p.terminate(); time.sleep(5)
            if p.poll() is None: p.kill()
            break
    time.sleep(10)
rc = p.wait()
wall = round(time.time() - t0)
s2 = sysmem(); st2 = strata()
log.write(f"DONE rc={rc} wall={wall}s peak_footprint_mb={peak_mb} peak_rss_mb={peak_rss_mb} abort={abort or 'none'}\n")
log.write(f"[post] {json.dumps(s2)} strata {json.dumps(st2)}\n")
summary.update(dict(rc=rc, wall=wall, peak_footprint_mb=peak_mb, peak_rss_mb=peak_rss_mb,
                    abort=abort, post=s2, strata_post=st2))
json.dump(summary, open(f"{D}/summary_{STEPS}s_{TAG}.json", "w"), indent=1)
print(json.dumps(summary))
