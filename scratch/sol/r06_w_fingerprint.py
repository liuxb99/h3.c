#!/usr/bin/env python3
# R06 判定 9（2026-11-30）: 用 numpy 全量 GGUF 還原本 (Wq) 直接指紋三臂 qkv 輸入矩陣每列 -> GGUF 段
#   預期: pre 臂 = 恆等 (loader identity). post 臂 = ? (若 =恆等 則 R06 gather 未生效; 若 = map 則生效)
import numpy as np, os, re, json
from gguf import GGUFReader
exec(open(os.path.join('/Users/cyliu99/AI/h3c_mac_20261125/h3c','scratch/sol','r06_vcol_seg.py')).read().split("def bf16_raw")[0])
# now have Wq [21504,5376]
def bf16_raw(p,shape):
    bb=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return ((bb.astype(np.uint32)<<16).view(np.float32).reshape(shape)).astype(np.float32)
Wu=Wq/(np.linalg.norm(Wq,axis=1,keepdims=True)+1e-30)
Wq64=Wq.astype(np.float64); Wu64=Wu.astype(np.float64)
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
def mapf(e):
    r=e//128; s=e%128
    return ((r%3)*56+(r//3))*128+s
for arm,dirn in sets.items():
    p=os.path.join(dirn,'b0_s0_qkv_w_21504x5376_bf16.raw')
    if not os.path.exists(p): print(arm,'no w tap'); continue
    Wm=bf16_raw(p,(21504,5376))
    # Gram: cos(M_col c, Wq seg r): cols of M rows=5376; M.T @ Wu.T -> [21504cols? ] shape [5376? ] -> compute (Wu @ M)/norms = [21504, 21504]?? 21504^2=4.6e8 floats=1.8GB too big
    # per-col argmax: C = Mcols.T(=5376x21504) @ Wu.T(5376x21504) = same. do in col batches of 1024:
    ident=0; mp=0; other=[]; rows=[]
    Mn=Wm/ (np.linalg.norm(Wm,axis=1,keepdims=True)+1e-30)
    for b0 in range(0,21504,1024):
        batch=Mn[:,b0:b0+1024]           # [5376, bc]
        S=Wu64.T.astype(np.float32)@batch   # [21504 seg, bc] cos
        best=np.argmax(np.abs(S),axis=0); bs=np.take_along_axis(np.abs(S),best[None,:],0)[0]
        for j in range(batch.shape[1]):
            e=b0+j; g=int(best[j]); sc=float(bs[j])
            if sc<0.6: other.append((e,g,round(sc,3))); continue
            if g==e: ident+=1
            elif g==mapf(e): mp+=1
            else: other.append((e,g,round(sc,3)))
        rows.append((b0,int(np.median(bs))))
        del S
    print(arm,'identity',ident,'mapf',mp,'other',len(other),'median_conf',rows,flush=True)
    print('  other sample',other[:15],flush=True)
