#!/usr/bin/env python3
# R06 判定 4: 正確輸入 attn_adaln_out 下的 v-plane oracle 判定
import numpy as np, os, json, struct
def bf16_raw(p, shape):
    b=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return (b.astype(np.uint32)<<16).view(np.float32).reshape(shape).astype(np.float64)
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
hi=load_header('/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer')
p,dt,sh,o0,o1=hi['blocks.0.attn.qkv_proj.weight']
with open(p,'rb') as fh:
    fh.seek(o0); raw=np.frombuffer(fh.read(o1-o0),dtype='<u2').reshape(21504,5376)
W=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64); del raw
h=np.arange(56)[:,None]; d=np.arange(128)[None,:]
A=(112+h)*128+d; B=h*384+256+d
WA=W[A.ravel()].reshape(7168,5376); WB=W[B.ravel()].reshape(7168,5376)
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
def cos(a,b): return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
for arm,dirn in sets.items():
    xp=os.path.join(dirn,'b0_s0_attn_adaln_out_920x5376_bf16.raw')
    vp=os.path.join(dirn,'b0_s0_v_after_qkv_920x7168_bf16.raw')
    if not (os.path.exists(xp) and os.path.exists(vp)): print(arm,'MISSING'); continue
    x=bf16_raw(xp,(920,5376)); x-=x.mean(axis=0,keepdims=True)
    v=bf16_raw(vp,(920,7168)); v-=v.mean(axis=0,keepdims=True)
    print(f'{arm}: v vs oracleA(correct)={cos(v,x@WA.T):.4f}  oracleB={cos(v,x@WB.T):.4f}')
