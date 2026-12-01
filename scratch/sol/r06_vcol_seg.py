#!/usr/bin/env python3
# R06 判定 8（2026-11-30）: 全量 GGUF 段還原; 三臂 v_after_qkv 每列 -> 實際 GGUF 段 (消費者讀序)
import numpy as np, os, re, struct, json
from gguf import GGUFReader
G='/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf'
repo='/Users/cyliu99/AI/h3c_mac_20261125/h3c'
txt=open(os.path.join(repo,'scripts/iq1s_grid_ref.h')).read()
hexs=re.findall(r'0x([0-9a-fA-F]{16})U',txt)
grid8=np.array([[int(h[(7-j)*2:(8-j)*2],16) for j in range(8)] for h in hexs],dtype=np.uint8).view(np.int8)
gridf=grid8.astype(np.float32)
r=GGUFReader(G)
t=next(f for f in r.tensors if f.name=='model.diffusion_model.blocks.0.attn.qkv_proj.weight')
d=np.frombuffer(bytes(t.data),dtype=np.uint8)
ncols,nrows=5376,21504; nblk=ncols//256
blk=np.frombuffer(d,dtype=np.uint8).reshape(nrows,nblk,50)
dsc=blk[:,:,0:2].view(np.float16).astype(np.float32).reshape(nrows,nblk)
qs=blk[:,:,2:34].reshape(nrows,nblk,8,4).astype(np.uint16)
qh=blk[:,:,34:50].reshape(nrows,nblk,16).copy().view(np.uint16).reshape(nrows,nblk,8)
l=np.arange(4,dtype=np.uint16)
dl=(dsc[:,:,None]*(2*((qh>>12)&7)+1)).astype(np.float32)
delta=np.where((qh&0x8000)!=0,-0.125,0.125).astype(np.float32)
idx=qs | (((qh[:,:,:,None]>>(l[None,None,None,:]*3))&7)<<8)     # [rows,nblk,8,4]
Wq=(dl[:,:,:,None,None]*gridf[idx]+delta[:,:,:,None,None]).reshape(nrows,nblk*256).astype(np.float32)
print('gguf dequant',Wq.shape, flush=True)
Wu=Wq/(np.linalg.norm(Wq,axis=1,keepdims=True)+1e-30)
def bf16_raw(p,shape):
    bb=np.frombuffer(open(p,'rb').read(),dtype='<u2')
    return ((bb.astype(np.uint32)<<16).view(np.float32).reshape(shape)).astype(np.float32)
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
sets={'mainline':D+'/taps_mainline','gguf_pre':D+'/taps_cell_A_cpu','gguf_post':D+'/taps_r06_cell_A_cpu'}
res={}
for arm,dirn in sets.items():
    xp=os.path.join(dirn,'b0_s0_attn_adaln_out_920x5376_bf16.raw')
    vp=os.path.join(dirn,'b0_s0_v_after_qkv_920x7168_bf16.raw')
    if not (os.path.exists(xp) and os.path.exists(vp)): print(arm,'MISSING',flush=True); continue
    x=bf16_raw(xp,(920,5376)); x-=x.mean(axis=0,keepdims=True)
    v=bf16_raw(vp,(920,7168)); v-=v.mean(axis=0,keepdims=True)
    v/=(np.linalg.norm(v,axis=0,keepdims=True)+1e-30)
    O=x@Wu.T; O/=(np.linalg.norm(O,axis=0,keepdims=True)+1e-30)   # O[:,seg] = cos dir
    out=[]
    for h in (0,1,27,55):
        for dd in (0,64,127):
            c=h*128+dd
            s=O.T@v[:,c]; o=np.argsort(-s)
            out.append((f'h{h}d{dd}',int(o[0]),round(float(s[o[0]]),3),int(o[1]),round(float(s[o[1]]),3)))
    res[arm]=out
    print(arm,flush=True)
    for line in out: print('  ',line,flush=True)
json.dump(res,open('/Volumes/SSD2T/tmp/h3_r02_dumps/vcol_ggufseg_map.json','w'))
