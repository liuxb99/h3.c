#!/usr/bin/env python3
"""Paired, bounded projection samples against the same FL2VA source, not Ref2VA."""
import argparse
import hashlib
import json
import struct
import subprocess
from collections import defaultdict
from pathlib import Path
import numpy as np
from verify_pilot_adaln import BoundedFL, stats

TARGETS=("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
def main():
    parser=argparse.ArgumentParser()
    for k in ("probe","gguf","fl-index","lora"):
        parser.add_argument("--"+k,type=Path,required=True)
    a=parser.parse_args()
    data=subprocess.check_output([a.probe.resolve(),a.gguf])
    assert data[:4]==b"H3P1" and len(data)<12<<20
    cursor=4
    pack=defaultdict(list)
    while cursor<len(data):
        bl,ti,row,ncols=struct.unpack_from("<IIII",data,cursor)
        cursor+=16
        wt=np.frombuffer(data,"<f4",ncols,cursor)
        cursor+=4*ncols
        pack[(bl,ti)].append((row,wt))
    assert cursor==len(data) and len(pack)==12
    source=BoundedFL(a.fl_index)
    lora=BoundedFL.__new__(BoundedFL)
    lora.path=a.lora
    lora.bytes=0
    lora.wmap={}
    groups={}
    lora_diag={}
    qkv_width=3*56*128
    def grouped_to_inter(r):
        kind,within=divmod(r,qkv_width//3)
        return (within//128*3+kind)*128+within%128
    def inter_to_grouped(r):
        return ((r//128%3)*56+r//384)*128+r%128
    def check_lora(prefix):
        key=f"diffusion_model.{prefix}.attn.qkv_proj.lora_B.weight"
        lora.wmap[key]=a.lora.name
        rows=np.array([j*(qkv_width-1)//127 for j in range(128)])
        b=lora.rows(key,rows)
        if b.shape[1] != 384:
            return {"rank":b.shape[1],"status":"no detectable rank-3 contract"}
        energy=(b.astype(np.float64)**2).reshape(128,3,128).sum(axis=-1)
        total=energy.sum(axis=1)
        live=total>0
        frac=energy[live]/total[live,None]
        return {"rank":384,"nonzero_rows":int(live.sum()),
                "row_energy_concentration_median":float(np.median(frac.max(axis=1))),
                "plain_thirds_alignment":float(frac[np.arange(live.sum()),rows[live]//(qkv_width//3)].mean()),
                "interleaved_alignment":float(frac[np.arange(live.sum()),rows[live]//128%3].mean())}
    nweights=0
    for (block,ti),pairs in pack.items():
        rows=[row for row,_ in pairs]
        A=np.stack([wt for _,wt in pairs])
        B=source.rows(f"blocks.{block}.{TARGETS[ti]}.weight",rows)
        assert B.shape==A.shape and A.shape[0]==(48 if ti==0 else 16)
        nweights+=A.size
        rng=np.random.default_rng(20261207)
        x=rng.choice(np.array([-1.,1.],dtype=np.float32),(32,A.shape[1]))/np.sqrt(np.float32(A.shape[1]))
        d={"sampled_rows":len(rows),"columns":A.shape[1],"weights":stats(A,B),
           "synthetic_rademacher_32":stats(x@A.T,x@B.T)}
        if ti==0:
            key=f"blocks.{block}.{TARGETS[ti]}.weight"
            d["unpermuted_FL2VA_file_rows"]=stats(A,B)
            inter=source.rows(key,[grouped_to_inter(r) for r in rows])
            alt=source.rows(key,[inter_to_grouped(r) for r in rows])
            d["grouped_packed_to_interleaved_FL2VA"]=stats(A,inter)
            d["opposite_map_control"]=stats(A,alt)
            d["weights"]=stats(A,inter)
            d["synthetic_rademacher_32"]=stats(x@A.T,x@inter.T)
            lora_diag[f"blocks.{block}"]=check_lora(f"blocks.{block}")
            d["plain_thirds"]= {label:stats(A[j*16:j*16+16],inter[j*16:j*16+16]) for j,label in enumerate("qkv")}
        groups[f"blocks.{block}.{TARGETS[ti]}"]=d
    for block in (0,1):
        prefix=f"token_refiner.blocks.{block}"
        lora_diag[prefix]=check_lora(prefix)
    print(json.dumps({"target":"original FL2VA pre-LoRA on both sides; numerical representational error, not full runtime or scene quality",
        "packed_decode":"exact existing C IQ1_S reference dequant, file rows, no row reordering",
        "lora_rank_support":lora_diag,"lora_payload_bytes_read":lora.bytes,
        "dense_sample_coefficients":nweights,"full_source_payload_bytes_read":source.bytes,
        "native_packed_sample_sha256":hashlib.sha256(data).hexdigest(),"samples":groups},indent=2))
if __name__=="__main__":main()
