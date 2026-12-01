import numpy as np, os, struct, json, sys
from gguf import GGUFReader
G='/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf'
r=GGUFReader(G)
name='model.diffusion_model.blocks.0.attn.qkv_proj.weight'
t=next(f for f in r.tensors if f.name==name)
fielddata=np.frombuffer(bytes(t.data),dtype=np.uint8)
d=fielddata
shp=list(map(int,t.shape)); cols=shp[-1]
print('shape',shp,'bytes',len(d),'expected',shp[0]*shp[1]*34//256)
# ---- source rows signs ----
FL='/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer'
def load_header(dd):
    idx={}
    for f in sorted(os.listdir(dd)):
        if not f.endswith('.safetensors'): continue
        p=os.path.join(dd,f)
        with open(p,'rb') as fh:
            n=struct.unpack('<Q',fh.read(8))[0]; hdr=json.loads(fh.read(n))
        base=8+n
        for k,v in hdr.items():
            if k=='__metadata__': continue
            idx[k]=(p,v['dtype'],v['shape'],v['data_offsets'][0]+base,v['data_offsets'][1]+base)
    return idx
hi=load_header(FL)
K='blocks.0.attn.qkv_proj.weight'
p,dt,sh,o0,o1=hi[K]
NROWS=1024
chunk=(o1-o0)//NROWS
with open(p,'rb') as fh:
    fh.seek(o0); b=fh.read(NROWS*chunk)
raw=np.frombuffer(b,dtype='<u2').reshape(NROWS,cols)
src=(raw.astype(np.uint32)<<16).view(np.float32)
signs=np.sign(src.astype(np.float32)); signs[signs==0]=1  # (NROWS, 5376)
# ---- gguf row bit extraction with variant orders ----
RBS=5376//256  # 21 blocks per row
def rowbits(rowidx, order):
    base=rowidx*RBS*34
    blk=np.frombuffer(d[base:base+RBS*34],dtype=np.uint8)
    bits=np.zeros((RBS,256),dtype=np.int8)
    for b0 in range(RBS):
        m=blk[b0*34:b0*34+32]
        # unpack lsb-first: bits[i*8+j] = (m[i]>>j)&1
        bb=np.unpackbits(np.flipud(m.reshape(32,1)).T.astype(np.uint8).reshape(1,32),axis=1,bitorder='little') if False else None
        arr=np.zeros((32,8),dtype=np.uint8)
        for j in range(8): arr[:,j]=(m>>j)&1
        flat=arr.reshape(-1)  # lsb-first sequential
        if order=='lsb': bits[b0]=flat[:256]
        elif order=='msb':
            arr2=np.zeros((32,8),dtype=np.uint8)
            for j in range(8): arr2[:,j]=(m>>(7-j))&1
            bits[b0]=arr2.reshape(-1)[:256]
        elif order=='chunkflip':
            f1=arr[:16].reshape(-1); f2=arr[16:].reshape(-1)
            bits[b0]=np.concatenate([f1,f2])
    return (bits.reshape(-1)*2-1)
CAND=[0,1,2,3,63,127,128,252,380,503,1071,2147]
MAPH=lambda r: (( (r//128)%3 )*56 + (r//128)//3 )*128 + r%128
for order in ['lsb','msb','chunkflip']:
    print('== order',order)
    for gr in CAND:
        v=rowbits(gr,order).astype(np.float64)
        dots=(signs.astype(np.float64)@v)/5376.0
        best=int(np.argmax(dots)); second=int(np.argsort(-dots)[1])
        print(f'GGUFrow {gr:4d} -> best src row {best:4d} cos={dots[best]:+.3f}  2nd {second} {dots[second]:+.3f}  (identity={gr}, map={MAPH(gr)})')
