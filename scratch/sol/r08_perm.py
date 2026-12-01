#!/usr/bin/env python3
# R08b: is the engine mod-table row a BLOCK PERMUTATION of my reference fold?
# mine = fold(t) from GGUF; dump rows = engine. Search 18x18 block overlaps.
import sys, os, struct
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r08_foldcheck as ref  # reuses loaders/fold (runs its own driver too; fine)
from array import array
from collections import Counter

DUMP = "/Volumes/SSD2T/tmp/h3_r02_dumps/algn_full_AC_cpu/b0_s0_adaln_mod_table_0x32256_bf16.raw"
raw = open(DUMP, "rb").read()
rs = 2 * 96768
rows = [raw[i*rs:(i+1)*rs] for i in range(len(raw)//rs)]

def blocks(a16, B=5376):
    n = len(a16)//B
    return [Counter(a16[i*B:(i+1)*B]) for i in range(n)]

def fold16(t):
    mod = ref.fold_row_exact(t, False, True)
    a = array('H'); a.frombytes(mod); return a

for t, rowi in ((0.0, 0), (0.0118694, 0), (0.999, 2)):
    mine = fold16(t)
    h = array('H'); h.frombytes(rows[rowi])
    mb, db = blocks(mine), blocks(h)
    M = [[sum(min(mc.get(k, 0), dc.get(k, 0)) for k, v in mc.items()) for dc in db] for mc in mb]
    # report best partner per mine-block
    pairs = []
    for i in range(len(mb)):
        j = max(range(len(db)), key=lambda j: M[i][j])
        pairs.append((i, j, M[i][j]))
    print("t=%.4f row%d block-overlap best-per-row (mineblk,dumpblk,cnt /5376):" % (t, rowi))
    print(pairs)
