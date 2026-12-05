#!/usr/bin/env python3
# R08c: engine modulation dump = [timestep_rows][6 slots][5376] bf16.
# Reference fold = GGUF adaln table lerp -> te -> W(96768x8) @ te + bias.
# Find (dump_row, my_chunk, t) assignment maximizing multiset overlap.
import sys, os, struct
from array import array
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r08_foldcheck as ref

DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
raw = open(DUMP, "rb").read()
RS = 2 * 32256
rows = [raw[i*RS:(i+1)*RS] for i in range(len(raw)//RS)]
print("dump rows:", len(rows))

TS = (0.0, 0.999, 1.0, 0.0118694, 0.9881306)
folds = {}
for t in TS:
    mod = ref.fold_row_exact(t, False, True)
    a = array('H'); a.frombytes(mod)
    folds[t] = [Counter(a[i*5376:(i+1)*5376]) for i in range(18)]

for ri, r in enumerate(rows):
    h = array('H'); h.frombytes(r)
    dblk = [Counter(h[i*5376:(i+1)*5376]) for i in range(6)]
    best = []
    for bi in range(6):
        cands = []
        for t in TS:
            for ci in range(18):
                ov = sum(min(v, folds[t][ci].get(k, 0)) for k, v in dblk[bi].items())
                cands.append((ov, t, ci))
        cands.sort(reverse=True)
        best.append(cands[:3])
    # top-1 assignment compact
    print("row%d:" % ri, [(b[0][1], b[0][2], b[0][0]) for b in best])
