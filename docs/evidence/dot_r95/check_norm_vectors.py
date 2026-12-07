#!/usr/bin/env python3
"""Byte-check actual neighboring RMSNorm vectors without loading model weights."""
import json, runpy, sys
from collections import Counter
from pathlib import Path

f=Path(__file__).resolve().parents[1]/"dot_r85"/"compare_q4.py"
ref=runpy.run_path(str(f))
g=ref["Q4Rows"](Path(sys.argv[1]))
idx=Path(sys.argv[2])
mapping=json.loads(idx.read_text())["weight_map"]
shards, bad, count= {}, [], Counter()
for key,(shape,typ,off) in g.tensors.items():
    pre="model.diffusion_model."
    if not key.startswith(pre) or len(shape)!=1 or typ!=30 or "norm" not in key:
        continue
    name=key[len(pre):]
    path=idx.parent/mapping[name]
    if path not in shards: shards[path]=ref["ref"].Safetensor(path)
    source=shards[path]
    t=source.header[name]
    assert t["dtype"]=="BF16" and t["shape"]==list(shape)
    n=shape[0]*2
    assert 0<n<=2*5376
    source.f.seek(source.off+t["data_offsets"][0])
    a=source.f.read(n)
    g.file.seek(g.start+off)
    b=g.file.read(n)
    assert len(a)==len(b)==n
    count["bytes_each_side"]+=n
    count["vectors"]+=1
    count["bf16_values"]+=n//2
    if a!=b:
        count["mismatched_values"]+=sum(a[i:i+2]!=b[i:i+2] for i in range(0,n,2))
        bad.append(name)
assert count["vectors"]==210
print(json.dumps({"counts":dict(count),"mismatched_vectors":bad}))
