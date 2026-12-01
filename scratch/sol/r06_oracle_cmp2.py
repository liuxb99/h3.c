#!/usr/bin/env python3
# R06 判定 2（2026-11-30）: qkv_pre_norm 全列指紋 → 主線/GGUF engine 列序 = 哪條 file row
import numpy as np, os, json, struct
def bf16_raw(p, shape):
    b=np.fromfile(p,dtype='<u2')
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
FL='/Volumes/SSD2T/models/MiniMax-H3-gguf/FL2VA_R01/transformer'
hi=load_header(FL); p,dt,sh,o0,o1=hi['blocks.0.attn.qkv_proj.weight']
with open(p,'rb') as fh:
    fh.seek(o0); raw=np.frombuffer(fh.read(o1-o0),dtype='<u2').reshape(21504,5376)
W=(raw.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
W=W/ (np.linalg.norm(W,axis=1,keepdims=True)+1e-30)
del raw
D='/Volumes/SSD2T/tmp/h3_r02_dumps'
arms={'main':D+'/taps_mainline','pre':D+'/taps_cell_A_cpu','post':D+'/taps_r06_cell_A_cpu'}
# sampled engine columns: heads region + spread
cols=list(range(0,128,32))+[127]+list(range(7168,7296,32))+[7295]+list(range(14336,14464,32))+[14463]+[21503]+[5376*2+1000]
cols=sorted(set(cols))
M={}
for arm,dn in arms.items():
    qp=os.path.join(dn,'b0_s0_qkv_pre_norm_920x21504_bf16.raw')
    if not os.path.exists(qp): print(arm,'no qkv_pre'); continue
    M[arm]=bf16_raw(qp,(920,21504))
    print(arm,'qkv_pre norms per col (first6):', np.linalg.norm(M[arm][:, :6],axis=0).round(2))
xin={}
for arm,dn in arms.items():
    if arm not in M: continue
    for name in ['b0_s0_hidden_in_920x5376_bf16.raw','b0_s0_attn_adaln_out_920x5376_bf16.raw']:
        fp=os.path.join(dn,name)
        if os.path.exists(fp): xin[(arm,name[:20])]=bf16_raw(fp,(920,5376))
for arm in M:
    for (a,nm),x in xin.items():
        if a!=arm: continue
        O=x@W.T   # [920, 21504] normalized-row oracles (unit-norm W rows)
        # NOTE: cos(col_c_of_M, W_row_r) via unit W: c[c,r] = M_c_unit · O_r
        Mu=M[arm]/ (np.linalg.norm(M[arm],axis=0,keepdims=True)+1e-30)
        best=[]
        for c in cols:
            s=O.T@Mu[:,c]   # length 21504 cos values (W unit-norm)
            o=np.argsort(-np.abs(s)); best.append((c,int(o[0]),round(float(s[o[0]]),3),int(o[1]),round(float(s[o[1]]),3)))
        print(f'{arm} x={nm}: per-col best file-row:', best[:8])
        del O
# cross-arm same-column cos
if 'main' in M:
    for c in cols[:10]:
        row=[]
        for arm in ['pre','post']:
            if arm in M:
                a=M['main'][:,c]; b=M[arm][:,c]
                row.append(f'{arm}:{float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-30)):+.3f}')
        print(f'col {c}: main-vs-{row}')
