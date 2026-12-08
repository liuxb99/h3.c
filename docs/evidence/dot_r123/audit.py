#!/usr/bin/env python3
"""Compare live AdaLN stage outputs with a separate BF16 operation oracle."""
import array,ctypes,json,math,struct,sys
from pathlib import Path
tap=Path(sys.argv[1])/"taps"
W=5376
def f32(x): return ctypes.c_float(x).value
def expand(x): return struct.unpack("<f",struct.pack("<I",x<<16))[0]
def bf(x):
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    return ((bits+0x7fff+((bits>>16)&1))>>16)&0xffff
def load(tag,code):
    entries=list(tap.glob(f"b0_s0_{tag}_*.raw"))
    if len(entries)!=1: raise ValueError((tag,entries))
    a=array.array(code,entries[0].read_bytes())
    if sys.byteorder!="little": a.byteswap()
    return a
mapping=load("row_map","I")
table=load("adaln_mod_table","H")
assert len(table) % (6*W) == 0
chosen=sorted(set([0,1,60,127,231,420,600,740,len(mapping)-1]))
def compare(name,xn,wn,yn,shift,scale):
    x=load(xn,"H"); weight=load(wn,"H"); actual=load(yn,"H")
    active=len(mapping)*W
    assert len(x)==active and len(weight)==W
    # The MLP stage aliases the larger QKV backing store; only the recorded
    # rows×width prefix is written by this operator.
    assert len(actual) in (active,4*active)
    actual=actual[:active]
    diff2=norm2=0.0; exact=diff_fused=total=0; worst=0.0
    for i in chosen:
        row=[expand(k) for k in x[i*W:(i+1)*W]]
        # Separate host summation, not a reuse of the Metal reduction.
        inv=f32(1.0/math.sqrt(sum(k*k for k in row)/W+1e-5))
        off=mapping[i]*6*W
        for k,z in enumerate(row):
            sh=expand(table[off+shift*W+k]); sc=expand(table[off+scale*W+k])
            n=f32(f32(z*inv)*expand(weight[k]))
            explicit=bf(f32(expand(bf(f32(expand(bf(n))*expand(bf(f32(1.0+sc))))))+sh))
            fused=bf(f32(n*f32(1.0+sc)+sh))
            real=actual[i*W+k]
            exact+=real==explicit;diff_fused+=explicit!=fused;total+=1
            target=expand(explicit);delta=expand(real)-target
            diff2+=delta*delta;norm2+=target*target;worst=max(worst,abs(delta))
    relative=math.sqrt(diff2/norm2)
    if relative > 3e-4 or exact/total < .998:
        raise ValueError(f"{name}: {exact}/{total} rel {relative:g}")
    return dict(elements=total,exact_staged=exact,staged_differs_from_fused=diff_fused,
                staged_relative_l2=relative,worst_abs_error=worst)
print(json.dumps(dict(rows=chosen,
    attention=compare("attention","hidden_in","norm1_w","attn_adaln_out",0,1),
    mlp=compare("mlp","post_attn_hidden","norm2_w","mlp_adaln_in",3,4)),indent=2))
