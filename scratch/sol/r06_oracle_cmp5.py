#!/usr/bin/env python3
# R06 判定 5: 用 REF2VA(基準 grouped) + FL2VA 兩套權重、A/B 兩種行序判別三臂語義
import numpy as np, os, json, struct
def bf16_raw(p, shape):
    b=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return (b.astype(np.uint32)<<16).view(np.float32).reshape(shape).astype(np.float64)
def load_qkv(d):
    for f in sorted(os.listdir(d)):
        if not f.endswith('.safetensors'): continue
        p=os.path.join(d,f)
        with open(p,'rb') as fh:
            n=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(n))
        base=8+n
        for k,v in hdr.items():
            if k=='__metadata__': continue
            if 'qkv_proj.weight' in k:
                with open(p,'rb') as fh2:
                    fh2.seek(v['data_offsets'][0]+base)
                    raw=np.frombuffer(fh2.read(v['data_offsets'][1]-v['data_offsets'][0]),dtype='<u2').reshape(21504,5376)
                return (raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    raise SystemExit('no qkv '+d)
REF=load_qkv('/Volumes/SSD2T/models/AI-h3-metal-MiniMax-H3/FL2VA/REF2VA_R01/transformer')
FL=load_qkv('/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer')
# 先實測: REF 與 FL 的真實行對應 —— 取 REF 前 8 個 v 區行 (112+h)*128, 在 FL 全 21504 行找最近行
probe=[]
FLu=FL/(np.linalg.norm(FL,axis=1,keepdims=True)+1e-30)
for h in range(8):
    r=(112+h)*128
    s=REF[r]/ (np.linalg.norm(REF[r])+1e-30)
    c=FLu@s; o=np.argsort(-np.abs(c))
    probe.append((r,int(o[0]),round(float(c[o[0]]),4)))
print('REF v-zone row -> best FL row:',probe)
h=np.arange(56)[:,None]; d=np.arange(128)[None,:]
A=(112+h)*128+d; B=h*384+256+d
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
def cos(a,b): return float(np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30))
for Wn,W in [('REF',REF),('FL',FL)]:
    WA=W[A.ravel()].reshape(7168,5376); WB=W[B.ravel()].reshape(7168,5376)
    for arm,dirn in sets.items():
        xp=os.path.join(dirn,'b0_s0_attn_adaln_out_920x5376_bf16.raw')
        vp=os.path.join(dirn,'b0_s0_v_after_qkv_920x7168_bf16.raw')
        if not (os.path.exists(xp) and os.path.exists(vp)): continue
        x=bf16_raw(xp,(920,5376)); x-=x.mean(axis=0,keepdims=True)
        v=bf16_raw(vp,(920,7168)); v-=v.mean(axis=0,keepdims=True)
        print(f'{Wn} {arm}: A={cos(v,x@WA.T):.4f} B={cos(v,x@WB.T):.4f}')
    del WA,WB
