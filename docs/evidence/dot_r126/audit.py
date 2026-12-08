#!/usr/bin/env python3
"""Reference BF16 norm and two-product RoPE on actual packed Q/K rows."""
import array,ctypes,json,math,struct,sys
from pathlib import Path
p=Path(sys.argv[1])/"taps"
D,H,R=128,56,48
INNER=D*H
def f32(x):return ctypes.c_float(x).value
def bf(x):
    u=struct.unpack("<I",struct.pack("<f",x))[0]
    return ((u+0x7fff+((u>>16)&1))>>16)&0xffff
def f(x):return struct.unpack("<f",struct.pack("<I",x<<16))[0]
def load(tag):
    files=list(p.glob("b0_s0_"+tag+"_*.raw"))
    if len(files)!=1:raise ValueError((tag,files))
    a=array.array("H",files[0].read_bytes())
    if sys.byteorder!="little":a.byteswap()
    return a
data=load("qkv_pre_norm")
cs,ss=load("rope_cos_bf16"),load("rope_sin_bf16")
seq=len(data)//(3*INNER)
assert seq==841 and len(cs)==len(ss)==seq*R
rows=(0,17,64,191,326,512,700,840)
heads=(0,3,27,55)
result={}
for mod,modal in enumerate(("q","k")):
    out=load(modal+"_post_qknorm_rope")
    w=[f(x) for x in load(modal+"_norm_w")]
    assert len(out)==seq*INNER and len(w)==D
    n=exact=different=0
    norm2=err2=worst=0.0
    for row in rows:
        for head in heads:
            idx=row*3*INNER+mod*INNER+head*D
            x=[f(k) for k in data[idx:idx+D]]
            inv=f32(1/math.sqrt(sum(z*z for z in x)/D+1e-5))
            normalized=[f32(f32(z*inv)*a) for z,a in zip(x,w)]
            for d in range(D):
                v=normalized[d]
                staged=fused=bf(v)
                if d<2*R:
                    i=d%R
                    k=normalized[(d+R)%(2*R)]
                    c,s=f(cs[row*R+i]),f(ss[row*R+i])
                    sign=1 if d>=R else -1
                    staged=bf(f(bf(f(bf(v))*c))+sign*f(bf(f(bf(k))*s)))
                    fused=bf(v*c+sign*k*s)
                actual=out[row*INNER+head*D+d]
                target=f(staged); delta=f(actual)-target
                n+=1;exact+=actual==staged;different+=fused!=staged
                err2+=delta*delta;norm2+=target*target;worst=max(worst,abs(delta))
    relative=math.sqrt(err2/norm2)
    if exact/n<.998 or relative>3e-4:raise ValueError(f"{modal}: {exact}/{n}, relative {relative}")
    result[modal]=dict(elements=n,exact=exact,staged_vs_fused_different=different,
                       relative_l2=relative,worst_abs=worst)
print(json.dumps(dict(rows=rows,heads=heads,results=result),indent=2))
