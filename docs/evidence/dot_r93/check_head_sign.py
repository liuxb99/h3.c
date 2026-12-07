#!/usr/bin/env python3
"""Verify the heads have not already pre-negated the official velocity."""
import importlib.util
import json
import struct
import sys
from pathlib import Path

p=Path(__file__).resolve().parent.parent/"dot_r85"/"compare_q4.py"
spec=importlib.util.spec_from_file_location("parser",p)
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
G=m.Q4Rows(Path(sys.argv[1]))
idx=Path(sys.argv[2])
source=json.loads(idx.read_text())["weight_map"]

for name in ("final_layer.video_out.weight","final_layer.audio_out.weight"):
    key="model.diffusion_model."+name
    shape,typ,off=G.tensors[key]
    assert typ==0 and len(shape)==2
    width,rows=shape
    s=m.ref.Safetensor(idx.parent/source[name])
    a,b=[],[]
    for r in sorted({i*(rows-1)//8 for i in range(9)}):
        G.file.seek(G.start+off+r*width*4)
        raw=G.file.read(width*4)
        G.bytes+=len(raw)
        a.extend(struct.unpack(f'<{width}f',raw))
        b.extend(s.row(name,r))
    q=m.ref.compare(a,b)
    assert q["cos"]>.9999 and q["rel_l2"]<.001
    print(name,json.dumps(q),f"original_sample_bytes={s.n}")
    s.f.close()
print(f'packed_registry_float32_head_bytes={G.bytes}')
G.file.close()
