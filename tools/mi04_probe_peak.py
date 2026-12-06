#!/usr/bin/env python3
# MI-04 peak attribution: launch engine, sample own-pid footprint every 5s,
# log engine dispatch trace tail. Honest measurement for small-class admit.
import subprocess, time, os, sys, threading

D = "/Users/cyliu99/AI/evidence/mi04_dry"
env = dict(os.environ, TMPDIR="/Volumes/SSD2T/tmp", H3_MEM_LOG="1",
           H3_R17_IDENTITY="off", H3_RUNS="1", H3_VAE_LOW_MEM="1",
           H3_STREAM_RGB="1", H3_DISPATCH_TRACE="1")
cmd = ["./h3", "-d", "/Volumes/SSD2T/models/MiniMax-H3-h3c-built",
       "-p", "小橋流水人家",
       "--gguf", "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf",
       "--cond-file", "docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond",
       "--width", "384", "--height", "224", "--frames", "22",
       "--steps", sys.argv[1] if len(sys.argv) > 1 else "2", "--seed", "7",
       "-o", f"{D}/dry_c.mp4"]
p = subprocess.Popen(cmd, env=env, stdout=open(f"{D}/runc.log", "wb"),
                     stderr=open(f"{D}/errc.log", "wb"))
peak = 0
rows = []
t0 = time.time()
while p.poll() is None:
    try:
        out = subprocess.run(["footprint", "-p", str(p.pid)],
                             capture_output=True, text=True, timeout=30).stdout
        import re
        m = re.search(r"phys_footprint:\s*(\d+)", out)
        fp = int(m.group(1)) if m else -1
        # largest named regions (metal stacks etc.)
        regions = re.findall(r"^(.*?)\s+([\d.]+)\s*(MB|GB)\s", out, re.M)
        big = sorted(((int(float(v) * (1024 if u == "GB" else 1)), n.strip())
                      for n, v, u in regions), reverse=True)[:3]
        peak = max(peak, fp)
        rows.append((round(time.time()-t0), fp // (1<<20),
                     " | ".join(f"{n}={v}" for v, n in big)))
    except Exception as e:
        rows.append((round(time.time()-t0), -1, f"samperr {e}"))
    time.sleep(5)
rc = p.returncode
with open(f"{D}/footc.log", "w") as f:
    for r in rows:
        f.write(f"t={r[0]}s phys={r[1]}MiB top: {r[2]}\n")
    f.write(f"RC={rc} peak_phys={peak//(1<<20)}MiB wall={round(time.time()-t0)}s\n")
