#!/usr/bin/env python3
"""Compare three blocks' live packed projections to bounded original FL2VA rows."""
import argparse
import hashlib
import importlib.util
import json
import math
import struct
import subprocess
from pathlib import Path

p=Path(__file__).resolve().parents[1]/"dot_r74"/"compare_fc2.py"
spec=importlib.util.spec_from_file_location("reference",p)
ref=importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)
STAGES=("attn.qkv_proj","attn.out_proj","mlp.fc1","mlp.fc2")


def pack_rows(probe,gguf):
    raw=subprocess.check_output([probe.resolve(),gguf])
    assert 4<len(raw)<12<<20 and raw[:4]==b"H3P1"
    i=4
    result={}
    while i<len(raw):
        b,t,r,n=struct.unpack_from("<IIII",raw,i)
        i+=16
        result.setdefault((b,t),{})[r]=struct.unpack_from(f"<{n}f",raw,i)
        i+=n*4
    assert i==len(raw) and len(result)==12
    return result


def original_index(kind,row):
    if kind:
        return row
    head_kind, offset=divmod(row,56*128)
    return (offset//128*3+head_kind)*128+offset%128


def live_rows(file,ordered):
    raw=file.read_bytes()
    assert raw[:4]==b"H3A1" and len(raw)<600_000
    block,stage,tokens,n_in,n_out,groups,count=struct.unpack_from("<7I",raw,4)
    assert len(ordered)==16*groups and count==8
    assert ordered==[g*(n_out//groups)+j*(n_out//groups-1)//15
                    for g in range(groups) for j in range(16)]
    i=32
    samples=[]
    for _ in range(count):
        token,=struct.unpack_from("<I",raw,i)
        inp=struct.unpack_from(f"<{n_in}f",raw,i+4)
        i+=4+4*n_in
        pairs=[struct.unpack_from("<fH",raw,i+6*j) for j in range(len(ordered))]
        out=ref.buffer_b16(struct.pack(f"<{len(pairs)}H",*(b for _,b in pairs)))
        samples.append((token,inp,[v for v,_ in pairs],out))
        i+=6*len(ordered)
    assert i==len(raw) and all(t<tokens for t,*_ in samples)
    return samples,hashlib.sha256(raw).hexdigest()


def main():
    p=argparse.ArgumentParser()
    for k in ("directory","probe","gguf","dense_index","lora"):
        p.add_argument(k,type=Path)
    args=p.parse_args()
    weight_map=json.loads(args.dense_index.read_text())["weight_map"]
    a=ref.Safetensor(args.lora)
    taps=sorted(args.directory.glob("*.rows"))
    packed=pack_rows(args.probe,args.gguf)
    assert len(taps)==len(packed)
    result={}
    source_bytes=0
    for (block,kind), rows in sorted(packed.items()):
        ids=sorted(rows)
        samples,digest=live_rows(args.directory/f"b{block}_k{kind}.rows",ids)
        key=f"blocks.{block}.{STAGES[kind]}.weight"
        d=ref.Safetensor(args.dense_index.parent/weight_map[key])
        src=[d.row(key,original_index(kind,r)) for r in ids]
        source_bytes+=d.n
        d.f.close()
        ka,kb=[f"diffusion_model.{key[:-7]}.lora_{s}.weight" for s in ("A","B")]
        rank=a.header[ka]["shape"][0]
        assert 1<=rank<=512
        A=[a.row(ka,r) for r in range(rank)]
        B=[a.row(kb,r) for r in ids]
        live_b=[]; cpu_b=[]; dense_b=[]; live_l=[]; cpu_l=[]; dense_l=[]; dz=[]
        for token,inp,base,out in samples:
            p=[ref.dot(inp,rows[j]) for j in ids]
            q=[ref.dot(inp,src_) for src_ in src]
            low=[ref.dot(inp,r) for r in A]
            updates=[ref.dot(low,r) for r in B]
            live_b+=base; cpu_b+=p; dense_b+=q; live_l+=list(out); dz+=updates
            cpu_l.extend(ref.rounding(b+u) for b,u in zip(base,updates))
            dense_l.extend(ref.rounding(b+u) for b,u in zip(q,updates))
        result[key]={"packed_metal_vs_packed_cpu":ref.compare(live_b,cpu_b),
            "post_adapter_native_vs_packed_cpu":ref.compare(live_l,cpu_l),
            "base_packed_vs_original":ref.compare(live_b,dense_b),
            "post_adapter_packed_vs_original_same_adapter":ref.compare(live_l,dense_l),
            "adapter_delta_vs_original_base_rms":math.sqrt(ref.dot(dz,dz)/max(ref.dot(dense_b,dense_b),1e-25)),
            "f32_runtime_base_rms_by_token":[math.sqrt(ref.dot(base,base)/len(base)) for _,_,base,_ in samples],
            "token_rows":[t for t,*_ in samples],"tap_sha256":digest}
    a.f.close()
    print(json.dumps({"source_payload_bytes_read":source_bytes,"adapter_payload_bytes_read":a.n,
                      "samples":result},indent=2))


if __name__=="__main__":
    main()
