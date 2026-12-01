#!/usr/bin/env python3
# R06 判定 6: (1) HF 原始權重 vs R01(safetensors) 真實行對應 (2) 三臂 v_after_qkv 每列 argmax 找真實 FL 行
import numpy as np, os, json, struct
def scan(d):
    out={}
    for f in sorted(os.listdir(d)):
        if not f.endswith('.safetensors'): continue
        p=os.path.join(d,f)
        with open(p,'rb') as fh:
            n=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(n))
        base=8+n
        for k,v in hdr.items():
            if k=='__metadata__' or 'qkv_proj.weight' not in k: continue
            if 'blocks.0.' not in k: continue
            with open(p,'rb') as fh2:
                fh2.seek(v['data_offsets'][0]+base)
                raw=np.frombuffer(fh2.read(v['data_offsets'][1]-v['data_offsets'][0]),dtype='<u2').reshape(21504,5376)
            out[k]=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    return out
HFd='/Volumes/SSD2T/models/AI-h3-metal-MiniMax-H3/FL2VA/transformer'
R01d='/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer'
HF=scan(HFd); R01=scan(R01d)
k=list(HF)[0]; print('key:',k)
A=HF[k]; B=R01[k]
Au=A/(np.linalg.norm(A,axis=1,keepdims=True)+1e-30)
# probe: R01 v-zone rows (112+h) best HF row; and R01 scatter (3h+2)*128 rows best HF row
Bu=B/(np.linalg.norm(B,axis=1,keepdims=True)+1e-30)
def probe(r):
    s=Bu[r]@Au.T; o=np.argsort(-np.abs(s)); return (r,int(o[0]),round(float(s[o[0]]),4),int(o[1]),round(float(s[o[1]]),4))
print('R01->HF v-zone:',[probe((112+h)*128) for h in range(6)])
print('R01->HF scatter:',[probe((3*h+2)*128) for h in range(6)])
def bf16_raw(p, shape):
    bb=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return (bb.astype(np.uint32)<<16).view(np.float32).reshape(shape).astype(np.float64)
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
W=B; Wl=W/(np.linalg.norm(W,axis=1,keepdims=True)+1e-30)
for arm,dirn in sets.items():
    xp=os.path.join(dirn,'b0_s0_attn_adaln_out_920x5376_bf16.raw')
    vp=os.path.join(dirn,'b0_s0_v_after_qkv_920x7168_bf16.raw')
    if not (os.path.exists(xp) and os.path.exists(vp)): print(arm,'MISSING'); continue
    x=bf16_raw(xp,(920,5376)); x-=x.mean(axis=0,keepdims=True)
    v=bf16_raw(vp,(920,7168)); v-=v.mean(axis=0,keepdims=True)
    v/= np.linalg.norm(v,axis=0,keepdims=True)+1e-30
    O=x@Wl.T   # cos of v col vs x@unitWrow needs normalization of O cols:
    O/= np.linalg.norm(O,axis=0,keepdims=True)+1e-30
    res=[]
    for h in (0,1,27,55):
        for dd in (0,64,127):
            c=h*128+dd
            s=O.T@v[:,c]; o=np.argsort(-np.abs(s))
            res.append((f'h{h}d{dd}',int(o[0]),round(float(s[o[0]]),3),int(o[1])))
    print(arm,'v-col -> R01 row:',res)
