#!/usr/bin/env python3
"""Re-evaluate actual block 0 SwiGLU rows with explicit BF16 SiLU."""
import array,ctypes,json,math,struct,sys
from pathlib import Path
p=Path(sys.argv[1])/"taps"
W=14336
def bf(x):
    u=struct.unpack("<I",struct.pack("<f",x))[0]
    return ((u+0x7fff+((u>>16)&1))>>16)&0xffff
def f(x): return struct.unpack("<f",struct.pack("<I",x<<16))[0]
def f32(x): return ctypes.c_float(x).value
def load(tag):
    entries=list(p.glob(tag+"_*.raw"))
    assert len(entries)==1,entries
    r=array.array("H",entries[0].read_bytes())
    if sys.byteorder!="little":r.byteswap()
    return r
src=load("b0_s0_fc1_out")
dst=load("b0_s0_swiglu_out")
rows=len(dst)//W
assert rows == 841 and len(src) == 2*len(dst)
which=(0,1,64,128,232,421,600,740,840)
n=exact=changed=0
err2=ref2=worst=0.0
for row in which:
    for k in range(W):
        g=f(src[row*2*W+k])
        v=f(src[row*2*W+W+k])
        silu=f32(g/(1+math.exp(-g))) if g > -100 else 0
        staged=bf(f32(f(bf(silu))*v))
        fused=bf(f32(silu*v))
        got=dst[row*W+k]
        exact+=got==staged;changed+=fused!=staged;n+=1
        delta=f(got)-f(staged);err2+=delta**2;ref2+=f(staged)**2;worst=max(worst,abs(delta))
relative=math.sqrt(err2/ref2)
if exact/n < .999 or relative>3e-4: raise ValueError(f"{exact}/{n} relative {relative}")
print(json.dumps(dict(rows=which,elements=n,staged_exact=exact,staged_vs_fused_difference=changed,
                      staged_relative_l2=relative,worst_abs=worst),indent=2))
