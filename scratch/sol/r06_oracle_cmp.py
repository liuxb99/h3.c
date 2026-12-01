#!/usr/bin/env python3
# R06 判定實驗（2026-11-30）: 用 CPU oracle 判定三臂 v_after_qkv 的真實行序語義
# oracle_A = 正確 v 行 (file grouped 的 v 區: row=(112+h)*128+d)
# oracle_B = file grouped 行序 + grouped=1 錯切 (row=h*384+256+d)
import numpy as np, os
def bf16_raw(p, shape):
    b=np.fromfile(p,dtype='<u2')
    return (b.astype(np.uint32)<<16).view(np.float32).reshape(shape).astype(np.float64)
def f32_raw(p, shape):
    return np.fromfile(p,dtype='<f4').reshape(shape).astype(np.float64)
FL='/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer'
import json,struct
def load_header(d):
    idx={}
    for f in sorted(os.listdir(d)):
        if not f.endswith('.safetensors'): continue
        p=os.path.join(d,f)
        with open(p,'rb') as fh:
            n=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(n))
        base=8+n
        for k,v in hdr.items():
            if k=='__metadata__': continue
            idx[k]=(p,v['dtype'],v['shape'],v['data_offsets'][0]+base,v['data_offsets'][1]+base)
    return idx
hi=load_header(FL); p,dt,sh,o0,o1=hi['blocks.0.attn.qkv_proj.weight']
with open(p,'rb') as fh:
    fh.seek(o0); raw=np.frombuffer(fh.read(o1-o0),dtype='<u2').reshape(21504,5376)
W=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
del raw
h=np.arange(56)[:,None]; d=np.arange(128)[None,:]
ROWS_A=(112+h)*128+d   # correct v rows (grouped file v-zone), consumer order head h slot d
ROWS_B=h*384+256+d     # pre-patch: engine=file grouped, grouped=1 錯切
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
def cos(a,b): return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
for arm,dirn in sets.items():
    xp=os.path.join(dirn,'b0_s0_hidden_in_920x5376_bf16.raw')
    vp=os.path.join(dirn,'b0_s0_v_after_qkv_920x7168_bf16.raw')
    if not (os.path.exists(xp) and os.path.exists(vp)):
        print(arm,'MISSING'); continue
    x=bf16_raw(xp,(920,5376))
    v=bf16_raw(vp,(920,7168))
    WA=W[ROWS_A.ravel()].reshape(7168,5376)  # order: head-major slot d
    WB=W[ROWS_B.ravel()].reshape(7168,5376)
    oa=x@WA.T; ob=x@WB.T
    print(f'{arm}: vs oracleA(correct)={cos(v,oa):.4f}  vs oracleB(fileorder+misslice)={cos(v,ob):.4f}')
