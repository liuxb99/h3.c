#!/usr/bin/env python3
# R06 判定 7b（2026-11-30）: numpy IQ1_S 還原 GGUF 段（delta 兩變體）→ 找每段真實 R01 行
import numpy as np, os, re, struct, json
from gguf import GGUFReader
G='/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf'
repo='/Users/cyliu99/AI/h3c_mac_20261125/h3c'
txt=open(os.path.join(repo,'scripts/iq1s_grid_ref.h')).read()
hexs=re.findall(r'0x([0-9a-fA-F]{16})U',txt)
grid8=np.array([[int(h[(7-j)*2:(8-j)*2],16) for j in range(8)] for h in hexs],dtype=np.uint8).view(np.int8)
gridf=grid8.astype(np.float32)
print('grid entries',grid8.shape[0], flush=True)
r=GGUFReader(G)
t=next(f for f in r.tensors if f.name=='model.diffusion_model.blocks.0.attn.qkv_proj.weight')
d=np.frombuffer(bytes(t.data),dtype=np.uint8)
shp=[int(x) for x in t.shape]; ncols=shp[0]; nrows=shp[1]
nblk=ncols//256
def dequant_segments(segs):
    A=np.zeros((len(segs),ncols),dtype=np.float32); Bm=np.zeros_like(A)
    l=np.arange(4,dtype=np.uint16)
    for si,row in enumerate(segs):
        base=row*nblk*50
        blk=np.frombuffer(d[base:base+nblk*50],dtype=np.uint8).reshape(nblk,50)
        dsc=blk[:,0:2].view(np.float16).astype(np.float32).reshape(nblk)
        qs=blk[:,2:34].reshape(nblk,8,4).astype(np.uint16)
        qh=blk[:,34:50].view(np.uint16)
        dl=(dsc[:,None]*(2*((qh>>12)&7)+1)).astype(np.float32)
        delta=np.where((qh&0x8000)!=0,-0.125,0.125).astype(np.float32)
        idx=qs | (((qh[:,:,None]>>(l[None,None,:]*3))&7)<<8)
        g=gridf[idx]                                   # [nblk,8,4,8]
        A[si]=(dl[:,:,None,None]*g+delta[:,:,None,None]).reshape(-1)          # delta 直接加
        Bm[si]=(dl[:,:,None,None]*(g+delta[:,:,None,None]/dl[:,:,None,None])).reshape(-1)  # delta/dl
    return A,Bm
FL='/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer'
idx={}
for f in sorted(os.listdir(FL)):
    if not f.endswith('.safetensors'): continue
    p=os.path.join(FL,f)
    with open(p,'rb') as fh:
        n=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(n))
    base=8+n
    for k,v in hdr.items():
        if k=='__metadata__': continue
        idx[k]=(p,v['shape'],v['data_offsets'][0]+base,v['data_offsets'][1]+base)
p,sh,o0,o1=idx['blocks.0.attn.qkv_proj.weight']
with open(p,'rb') as fh:
    fh.seek(o0); raw=np.frombuffer(fh.read(o1-o0),dtype='<u2').reshape(21504,5376)
W=((raw.astype(np.uint32)<<16).view(np.float32)).astype(np.float32); del raw
Sgn=np.sign(W).astype(np.float32); Sgn[Sgn==0]=1.0; del W
segs=list(range(0,64))+[128,129,383,384,385,895,1152,1168,1279,1920,3119,6243]+[7168,7296,7424,14336,14464,21503]
A,Bm=dequant_segments(segs)
def score(M):
    Qs=np.sign(M).astype(np.float32); Qs[Qs==0]=1.0; del Qs
    return None
resA=None
for variant,M in (('A_delta_add',A),('B_delta_div',Bm)):
    Qs=np.sign(M); Qs[Qs==0]=1.0
    C=(Sgn@Qs.T)/5376.0
    out=[]
    for j,sg in enumerate(segs):
        col=C[:,j]; o=np.argsort(-col)
        out.append((sg,int(o[0]),round(float(col[o[0]]),3),int(o[1]),round(float(col[o[1]]),3)))
    top1=[r[2] for r in out]; med=float(np.median(top1))
    print(variant,'median top1 agreement',round(med,4), flush=True)
    if resA is None or med>resA[0]: resA=(med,variant,out)
    for line in out[:24]: print(' ',line)
med,variant,out=resA
selfish=sum(1 for sg,b,_,_,_ in out if b==sg)
scramble=sum(1 for sg,b,_,_,_ in out if b==(3*(sg//128 if False else 0)))
json.dump({'variant':variant,'median':med,'segs':out},open('/Volumes/SSD2T/tmp/h3_r02_dumps/iq1s_rowmap.json','w'))
print('WINNER',variant,'median',med,'self-matches',selfish,'of',len(out))
