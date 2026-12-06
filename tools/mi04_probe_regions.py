#!/usr/bin/env python3
# MI-04 peak attribution v2: full footprint region dump at 10s cadence.
import subprocess, time, os, sys, re

D = "/Users/cyliu99/AI/evidence/mi04_dry"
env = dict(os.environ, TMPDIR="/Volumes/SSD2T/tmp", H3_MEM_LOG="1",
           H3_R17_IDENTITY="off", H3_RUNS="1", H3_VAE_LOW_MEM="1",
           H3_STREAM_RGB="1")
cmd = ["./h3", "-d", "/Volumes/SSD2T/models/MiniMax-H3-h3c-built",
       "-p", "小橋流水人家",
       "--gguf", "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf",
       "--cond-file", "docs/evidence/h3_r06_te_gguf/r06_te_q5_k_m_full64.cond",
       "--width", "384", "--height", "224", "--frames", "22",
       "--steps", sys.argv[1] if len(sys.argv) > 1 else "2", "--seed", "7",
       "-o", f"{D}/dry_d.mp4"]
p = subprocess.Popen(cmd, env=env, stdout=open(f"{D}/rund.log", "wb"),
                     stderr=open(f"{D}/errd.log", "wb"))
t0 = time.time()
with open(f"{D}/regions.log", "w") as f:
    while p.poll() is None:
        try:
            out = subprocess.run(["footprint", "-p", str(p.pid)],
                                 capture_output=True, text=True,
                                 timeout=40).stdout
            t = round(time.time() - t0)
            f.write(f"===== t={t}s =====\n{out}\n")
        except Exception as e:
            f.write(f"===== t={round(time.time()-t0)}s ERR {e}\n")
        time.sleep(10)
    f.write(f"DONE rc={p.returncode} wall={round(time.time()-t0)}s\n")
