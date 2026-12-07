#!/usr/bin/env python3
"""Exact failed-pilot schedule: C fold vs independent compact math and original FL2VA rows."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("adaln_contract", Path(__file__).with_name("verify_adaln_taps.py"))
api = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api)
BLOCKS = (0, 25, 49)
CHANNELS = 16
H = 5376
IDX = np.array([g*H+j*(H-1)//(CHANNELS-1) for g in range(18) for j in range(CHANNELS)])

def decode(buf, dtype):
    if dtype == "F32":
        return np.frombuffer(buf, dtype="<f4")
    if dtype == "F16":
        return np.frombuffer(buf, dtype="<f2").astype(np.float32)
    if dtype == "BF16":
        return (np.frombuffer(buf, dtype="<u2").astype(np.uint32)<<16).view(np.float32)
    raise ValueError(dtype)

class BoundedFL:
    def __init__(self, path):
        self.path = path
        self.wmap = json.loads(path.read_text())["weight_map"]
        self.bytes = 0
    def rows(self, name, rows=None):
        with (self.path.parent/self.wmap[name]).open("rb") as f:
            n,=struct.unpack("<Q", f.read(8))
            assert n < 16<<20
            e=json.loads(f.read(n))[name]
            a,b=e["data_offsets"]
            shape=e["shape"]
            dtype=e["dtype"]
            width={"BF16":2, "F16":2, "F32":4}[dtype]
            assert b-a==int(np.prod(shape))*width
            if rows is None:
                assert b-a<=64<<20
                f.seek(8+n+a)
                raw=f.read(b-a)
                assert len(raw)==b-a
                self.bytes+=len(raw)
                return decode(raw,dtype).reshape(shape)
            assert len(shape)==2 and len(rows)<=288
            stride=width*shape[1]
            data=[]
            for row in rows:
                assert 0<=row<shape[0]
                f.seek(8+n+a+int(row)*stride)
                raw=f.read(stride)
                assert len(raw)==stride
                self.bytes+=len(raw)
                data.append(decode(raw,dtype))
            return np.asarray(data,dtype=np.float32)
    load_f32=rows

def stats(a,b):
    x=a.astype(np.float64).ravel();y=b.astype(np.float64).ravel()
    return {"rel_l2":float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-15)),
            "abs_rmse":float(np.sqrt(np.mean((x-y)**2))),
            "cos":float(np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),1e-15)),
            "exact_fraction":float(np.mean(a==b))}

def main():
    start=time.monotonic()
    p=argparse.ArgumentParser()
    for k in ("probe","gguf","fl-index","pilot-log","raw-out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    log=a.pilot_log.read_text()
    records=re.findall(r"^h3:\s+sigma\[(\d+)\] video=([\deE.+-]+) audio=([\deE.+-]+)\s*$",log,re.M)
    assert [int(z[0]) for z in records]==list(range(7))
    tv,ta=(np.float32(1.)-np.asarray([float(row[i]) for row in records[:-1]],dtype=np.float32) for i in (1,2))
    times=np.concatenate([tv,ta,np.asarray([0.999,1.0],dtype=np.float32)])
    cmd=[a.probe.resolve(), a.gguf, *[format(float(t),".9g") for t in times]]
    txt=subprocess.check_output(cmd,text=True)
    a.raw_out.write_text(txt)
    fields=list(csv.DictReader(io.StringIO(txt)))
    assert len(fields)==len(BLOCKS)*len(times)*len(IDX)
    family=np.asarray([int(r["bf16_u16"]) for r in fields],dtype=np.uint32)
    cube=(family<<16).view(np.float32).reshape(len(BLOCKS),len(times),len(IDX))
    info=api.gguf_parse(a.gguf); tm=api.gguf_tensor_map(info); loc=max(info["data_start_candidates"])
    def gg(n):return api.load_tensor_f32(a.gguf,tm,loc,"model.diffusion_model."+n)
    coeff,*_=api.lerp_table(gg("adaln_t_table"),times)
    st=BoundedFL(a.fl_index)
    te=api.t_emb_2688(times,st)
    summary={}
    for j,b in enumerate(BLOCKS):
        key=f"blocks.{b}.adaln_proj.linear."
        w8=gg(key+"weight")[IDX]
        b8=gg(key+"bias")[IDX]
        manual=np.broadcast_to(b8,cube[j].shape).copy()
        for k in range(8):
            manual+=coeff[:,k:k+1]*w8[:,k]
        manual=api.bf16_round(manual)
        w=st.rows(key+"weight",IDX)
        bias=st.rows(key+"bias")[IDX]
        if w.shape!=(288,2688):
            raise ValueError(w.shape)
        orig=api.bf16_round(te@w.T+bias)
        groups={}
        for label,rr in [("video_active",slice(0,6)),("audio_active",slice(6,12)),("source_visual_probe",slice(12,13)),("audio_cond_unused_at_R64",slice(13,14))]:
            groups[label]=stats(cube[j,rr],orig[rr])
        summary[str(b)]={"native_vs_compact_math":stats(cube[j],manual),"native_vs_FL2VA":stats(cube[j],orig),"groups":groups,
                       "per_gate_rel_l2":[stats(cube[j,:,g*CHANNELS:(g+1)*CHANNELS],orig[:,g*CHANNELS:(g+1)*CHANNELS])["rel_l2"] for g in range(18)]}
    print(json.dumps({"pilot_sigma":records,"time_convention":"1-sigma, actual R64 log rows, plus visual=.999 and unused audio condition=1",
      "samples_per_step_per_block":len(IDX),"sample_blocks":summary,"full_source_payload_bytes_read":st.bytes,
      "native_csv_sha256":hashlib.sha256(txt.encode()).hexdigest(),"elapsed_s":time.monotonic()-start},indent=2))
if __name__=="__main__":main()
