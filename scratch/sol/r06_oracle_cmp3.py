#!/usr/bin/env python3
# R06 判定 3（2026-11-30）: 去 bias 公模 + pre↔post 置換指纹直接測量 patch 實際效果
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
W/= (np.linalg.norm(W,axis=1,keepdims=True)+1e-30)
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
arms={'pre':D+'/taps_cell_A_cpu','post':D+'/taps_r06_cell_A_cpu'}
MAPH=lambda e: ((((e//128)%3)*56+(e//128)//3)*128 + e%128)
COLS=[0,1,32,63,127,128,129,383,384,400,511,640,1071,2147,7168,7296,14336,14464,21503]
data={}
for arm,dn in arms.items():
    M=bf16_raw(os.path.join(dn,'b0_s0_qkv_pre_norm_920x21504_bf16.raw'),(920,21504))
    M-= M.mean(axis=0,keepdims=True)   # kill bias common-mode per column
    M/= np.linalg.norm(M,axis=0,keepdims=True)+1e-30
    data[arm]=M
Wt=W  # unit rows; O_r = x_c W_r
for xname in ['b0_s0_hidden_in_920x5376_bf16.raw','b0_s0_attn_adaln_out_920x5376_bf16.raw']:
    print('== x =',xname)
    for arm,M in data.items():
        xp=os.path.join(arms[arm],xname)
        if not os.path.exists(xp): continue
        x=bf16_raw(xp,(920,5376)); x-=x.mean(axis=0,keepdims=True)
        O=x@W.T; O/= (np.linalg.norm(O,axis=0,keepdims=True)+1e-30)
        out=[]
        for c in COLS:
            s=O.T@M[:,c]
            o=np.argsort(-np.abs(s))
            out.append((c,int(o[0]),round(float(s[o[0]]),3)))
        print(arm,out[:8])
        del O
    # pre<->post permutation fingerprint (no W): for sampled cols, argmax over post cols matching pre col
    if 'pre' in data and 'post' in data:
        P=data['pre']; Q=data['post']
        P/= (np.linalg.norm(P,axis=0,keepdims=True)+1e-30); Q/= (np.linalg.norm(Q,axis=0,keepdims=True)+1e-30)
        rows=[]
        for c in COLS:
            s=P[:,c]@Q   # 21504 cos values vs post columns
            o=np.argsort(-np.abs(s))
            f=c//128; pred=MAPH(c); inv=(3*(f%56)+f//56)*128 + c%128
            inv=inv if inv<21504 else -1
            rows.append((c,int(o[0]),round(float(s[o[0]]),3),f'map={pred}',round(float(s[pred]),3),f'inv={inv}',round(float(s[inv]) if inv>=0 else 0,3)))
print('pre->post argmax:',rows)
