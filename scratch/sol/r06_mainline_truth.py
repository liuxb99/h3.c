#!/usr/bin/env python3
# R06 判定 10（2026-11-30）: mainline v_after_qkv 列 -> engine 列 (候選引擎佈局 x {交錯,分組})
#   輸入 x = mainline taps 的 qkv 輸入 tap; W 內容 = GGUF 還原本 (canonical grouped)
import numpy as np, os, re, json
exec(open(os.path.join('/Users/cyliu99/AI/h3c_mac_20261125/h3c','scratch/sol','r06_vcol_seg.py')).read().split("def bf16_raw")[0])
def bf16_raw(p,shape):
    bb=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return ((bb.astype(np.uint32)<<16).view(np.float32).reshape(shape)).astype(np.float32)
D='/Volumes/SSD2T/tmp/h3_r02_dumps/taps_mainline'
tags=[f for f in os.listdir(D) if 'qkv' in f or 'v_after' in f or 'adaln' in f]
print('available:',tags,flush=True)
# pick x tap: prefer qkv_pre / adaLN modulated input
xname=None
for cand in ('b0_s0_qkv_pre_norm_920x5376_bf16.raw','b0_s0_attn_adaln_out_920x5376_bf16.raw'):
    if os.path.exists(os.path.join(D,cand)): xname=cand;break
assert xname, 'no x tap'
x=bf16_raw(os.path.join(D,xname),(920,5376)); x-=x.mean(axis=0,keepdims=True)
x/=(np.linalg.norm(x,axis=0,keepdims=True)+1e-30)
v=bf16_raw(os.path.join(D,'b0_s0_v_after_qkv_920x7168_bf16.raw'),(920,7168))
v-=v.mean(axis=0,keepdims=True); v/=(np.linalg.norm(v,axis=0,keepdims=True)+1e-30)
Wu=Wu.astype(np.float32)
layouts={}
# grouped engine: engine col e = GGUF row e
layouts['grouped']=np.arange(21504)
# interleaved engine content: engine pos e (head eh=e//128, slot s) content = GGUF grouped head 56*(eh%3)+eh//3
lay=np.empty(21504,dtype=np.int64)
for eh in range(168):
    lay[eh*128:(eh+1)*128]=(56*(eh%3)+eh//3)*128+np.arange(128)
layouts['interleaved']=lay
res={}
for name,lay in layouts.items():
    WuL=Wu[lay]  # WuL[:,e]?? we need engine col e content = GGUF row lay[e]
    O=x@WuL.T/norm if False else None
    S=np.zeros((7168,21504),dtype=np.float32) if False else None
    out=[]
    # O[:,e] = x @ WuL[e] : WuL is [21504,5376] rows by engine col index?? engine col e row-content = GGUF row lay[e] => W_e = Wq[lay[e]]
    We=Wu[lay]  # [21504 engine-cols, 5376]
    O=x@We.T   # [920 tokens, 21504] corr dir per engine col
    O/=(np.linalg.norm(O,axis=0,keepdims=True)+1e-30)
    for h in (0,1,27,55):
        for dd in (0,64,127):
            c=h*128+dd
            s=O.T@v[:,c]; o=np.argsort(-s)
            out.append((f'h{h}d{dd}',int(o[0]),round(float(s[o[0]]),3),int(o[1]),round(float(s[o[1]]),3)))
    res[name]=out
    print('layout',name,flush=True)
    for line in out: print('  ',line,flush=True)
json.dump({'x':xname,'res':res},open('/Volumes/SSD2T/tmp/h3_r02_dumps/mainline_consumer_layout.json','w'))
