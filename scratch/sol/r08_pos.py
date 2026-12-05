#!/usr/bin/env python3
# R08e: positional check with chunk-group mapping.
# dump row r -> chunk group g; my fold chunk (g*6 + b) vs dump block b.
import sys, os
from array import array
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r08_foldcheck as ref

DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
raw = open(DUMP, "rb").read()
RS = 2 * 32256
rows = [raw[i*RS:(i+1)*RS] for i in range(len(raw)//RS)]

TS = (0.0, 0.999, 1.0, 0.0118694, 0.9881306)
fold16 = {}
for t in TS:
    mod = ref.fold_row_exact(t, False, True)
    a = array('H'); a.frombytes(mod); fold16[t] = a

# also silu variant for reference
fold16s = {}
for t in TS:
    mod = ref.fold_row_exact(t, True, True)
    a = array('H'); a.frombytes(mod); fold16s[t] = a

for ri, r in enumerate(rows):
    h = array('H'); h.frombytes(r)
    out = []
    for g in range(3):
        for t in TS:
            F = fold16[t]
            same = viol = tot = 0
            for b in range(6):
                ci = g * 6 + b
                d = h[b*5376:(b+1)*5376]
                m = F[ci*5376:(ci+1)*5376]
                for x, y in zip(d, m):
                    tot += 1
                    if x == y: same += 1
                    elif abs(int(x) - int(y)) > 1: viol += 1
            out.append((same, viol, g, t, tot))
    out.sort(reverse=True)
    s1 = []
    for g in range(3):
        cand = [o for o in out if o[2] == g][0]
        s1.append("g%d:%s t=%.4f viol=%d (%d/%d)" % (g, ("PASS" if cand[0] >= 0.995*cand[4] else
                 ("WARN" if cand[0] >= 0.90*cand[4] else "FAIL")), cand[3], cand[1], cand[0], cand[4]))
    print("row%d | %s" % (ri, " | ".join(s1)))
