#!/usr/bin/env python3
from pathlib import Path
import math
import struct

d1=Path('.local-r90-slices-with')
d0=Path('.local-r90-slices-zero')
assert len(list(d1.glob('*.f32')))==len(list(d0.glob('*.f32')))==6

def metrics(a,b):
    na=sum(x*x for x in a)
    nb=sum(x*x for x in b)
    delta=sum((x-y)**2 for x,y in zip(a,b))
    return math.sqrt(delta/max(na,1e-22)),sum(x*y for x,y in zip(a,b))/math.sqrt(na*nb),sum(x!=y for x,y in zip(a,b))

for s in range(6):
    a=(d1/f'first-s{s}.f32').read_bytes()
    b=(d0/f'first-s{s}.f32').read_bytes()
    assert len(a)==len(b)==6144*3*4
    a=struct.unpack('<18432f',a)
    b=struct.unpack('<18432f',b)
    assert all(math.isfinite(v) for v in (*a,*b))
    if s==0:
        assert a[::3]==b[::3], 'failed to control initial latent'
    for label,i in [('input',0),('velocity',1),('clean_x0',2)]:
        e,c,n=metrics(a[i::3],b[i::3])
        print(f's{s} {label}: rel_l2={e:.9g} cosine={c:.9g} different={n}/6144')
