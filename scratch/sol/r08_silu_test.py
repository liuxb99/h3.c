#!/usr/bin/env python3
# R08d: with CORRECT dump layout (9 rows x [6 slots][5376]), test both
# te-semantics: te = table (no silu) vs te = silu(bf16(table)) (engine MLP path).
import sys, os, struct
from array import array
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r08_foldcheck as ref

DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
raw = open(DUMP, "rb").read()
RS = 2 * 32256
rows = [raw[i*RS:(i+1)*RS] for i in range(len(raw)//RS)]

TS = (0.0, 0.999, 1.0, 0.0118694, 0.9881306)

def folds(silu):
    out = {}
    for t in TS:
        mod = ref.fold_row_exact(t, silu, True)
        a = array('H'); a.frombytes(mod)
        out[t] = [Counter(a[i*5376:(i+1)*5376]) for i in range(18)]
    return out

for silu in (False, True):
    F = folds(silu)
    tot = 0; det = []
    for ri, r in enumerate(rows):
        h = array('H'); h.frombytes(r)
        row_best = 0
        for bi in range(6):
            dc = Counter(h[bi*5376:(bi+1)*5376])
            b = max((sum(min(v, F[t][ci].get(k, 0)) for k, v in dc.items()), t, ci)
                    for t in TS for ci in range(18))
            row_best += b[0]
            det.append((ri, bi, b[1], b[2], b[0]))
        tot += row_best
    print("SILU=%s total-overlap=%d / %d  (%.1f%%)" %
          (silu, tot, len(rows)*32256, 100.0*tot/(len(rows)*32256)))
    if silu:
        for d in det: print("  row%d blk%d best t=%.4f chunk%d ov%d/5376" % d)
