#!/usr/bin/env python3
"""MI-04 R21 probe: 2-step dry run with scratch purge ON (default),
footprint-region sampling @10s, swap/wired @30s, Strata TTFT @60s."""
import subprocess, time, os, sys, hashlib, json, urllib.request

REPO = "/Users/cyliu99/AI/wt-h3c-mi03"
D = "/Users/cyliu99/AI/evidence/mi04_r21"
STEPS = sys.argv[1] if len(sys.argv) > 1 else "2"
PURGE = os.environ.get("H3_METAL_PURGE", "(default on)")

def snap(f, tag):
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    wired = ""
    for line in vm.splitlines():
        if "wired" in line.lower():
            wired = line.strip(); break
    f.write(f"[{tag}] swap: {sw}\n[{tag}] {wired}\n")

def strata_ttft():
    try:
        models = json.loads(urllib.request.urlopen("http://127.0.0.1:8080/v1/models", timeout=8).read())
        mid = models["data"][0]["id"]
        body = json.dumps({"model": mid, "prompt": "hi", "max_tokens": 8, "temperature": 0}).encode()
        t0 = time.time()
        req = urllib.request.Request("http://127.0.0.1:8080/v1/completions", body, {"Content-Type": "application/json"})
        r = json.loads(urllib.request.urlopen(req, timeout=60).read())
        el = time.time() - t0
        n = len(r.get("choices", [{}])[0].get("token_ids", r.get("choices", [{}])[0].get("text", "") or ""))
        return f"sha {hashlib.sha256(json.dumps(models).encode()).hexdigest()[:10]} ttft_total {el:.2f}s tok~{n} rate {n/max(el,0.01):.1f}/s"
    except Exception as e:
        return f"ERR {e}"

env = dict(os.environ, TMPDIR="/Volumes/SSD2T/tmp", H3_MEM_LOG="1",
           H3_R17_IDENTITY="off", H3_RUNS="1", H3_VAE_LOW_MEM="1",
           H3_STREAM_RGB="1")
if STEPS == "probe":   # placeholder guard, not used
    sys.exit(1)

cmd = ["./h3", "-d", "/Volumes/SSD2T/models/MiniMax-H3-h3c-built",
       "-p", "小橋流水人家",
       "--gguf", "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf",
       "--cond-file", "docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond",
       "--width", "384", "--height", "224", "--frames", "22",
       "--steps", STEPS, "--seed", "7",
       "-o", f"{D}/dry_r21_{STEPS}s.mp4"]

log = open(f"{D}/probe_{STEPS}s_{('purgeON' if PURGE.startswith('(') else 'purgeOFF')}.log", "w", buffering=1)
snap(log, "pre"); log.write(f"[pre] strata: {strata_ttft()}\n")

p = subprocess.Popen(cmd, cwd=REPO, env=env,
                     stdout=open(f"{D}/rund_r21_{STEPS}s.log", "wb"),
                     stderr=open(f"{D}/errd_r21_{STEPS}s.log", "wb"))
t0 = time.time(); last_snap = 0; last_ttft = 0; peak_mb = 0
while p.poll() is None:
    t = round(time.time() - t0)
    try:
        out = subprocess.run(["footprint", "-p", str(p.pid)], capture_output=True, text=True, timeout=40).stdout
        log.write(f"===== t={t}s =====\n{out}\n")
        import re as _re
        m = _re.search(r"Footprint:\s*([\d,]+)\s*KB", out)
        if m:
            mb = int(m.group(1).replace(",", "")) // 1024
            peak_mb = max(peak_mb, mb)
            log.write(f"[footprint-mb] t={t}s mb={mb}\n")
    except Exception as e:
        log.write(f"===== t={t}s ERR {e}\n")
    if t - last_snap >= 30:
        snap(log, f"run t={t}s"); last_snap = t
    if t - last_ttft >= 60:
        log.write(f"[mid t={t}s] strata: {strata_ttft()}\n"); last_ttft = t
    time.sleep(10)
log.write(f"DONE rc={p.returncode} wall={round(time.time()-t0)}s peak_footprint_mb={peak_mb}\n")
snap(log, "post"); log.write(f"[post] strata: {strata_ttft()}\n")
print(f"rc={p.returncode} wall={round(time.time()-t0)}s peak_footprint_mb={peak_mb}")
