#!/usr/bin/env python3
"""Paired Block-0 output: same actual native activation; bounded model rows."""
import argparse, json, math, struct, subprocess, time, os
from pathlib import Path
def buffer_b16(data):
    b=bytearray(len(data)*2); b[2::4]=data[::2];b[3::4]=data[1::2]
    return struct.unpack("<%df"%(len(data)//2),b)
def rounding(x):
    n=struct.unpack("<I",struct.pack("<f",x))[0]
    return struct.unpack("<f",struct.pack("<I",((n+0x7fff+((n>>16)&1))&0xffff0000)))[0]
def dot(a,b):return math.fsum(x*y for x,y in zip(a,b))
def compare(a,b):
    return {"n":len(a),"rel_l2":math.sqrt(math.fsum((x-y)**2 for x,y in zip(a,b))/max(dot(b,b),1e-30)),
      "cos":dot(a,b)/math.sqrt(max(dot(a,a)*dot(b,b),1e-60)),"rms_first":math.sqrt(dot(a,a)/len(a)),"rms_second":math.sqrt(dot(b,b)/len(b))}
class Safetensor:
    def __init__(self,p):
        self.f=p.open("rb");n=struct.unpack("<Q",self.f.read(8))[0]
        assert n<20<<20
        self.header=json.loads(self.f.read(n));self.off=8+n
        self.n=0
    def row(self,name,r):
        t=self.header[name];yy,xx=t["shape"];assert 0<=r<yy
        dtype=t["dtype"]; assert dtype in ("BF16","F32")
        width=xx*(2 if dtype=="BF16" else 4)
        self.f.seek(self.off+t["data_offsets"][0]+r*width); a=self.f.read(width)
        assert len(a)==width
        self.n+=len(a)
        return buffer_b16(a) if dtype=="BF16" else struct.unpack("<%df"%xx,a)
def native_row(f,n,i):
    f.seek(n*i*2); raw=f.read(n*2); assert len(raw)==n*2
    return buffer_b16(raw)
def main():
    start=time.monotonic()
    p=argparse.ArgumentParser()
    for k in ("tapdir","probe","gguf","dense_index","lora"):p.add_argument(k,type=Path)
    a=p.parse_args()
    raw=subprocess.check_output([a.probe.resolve(),a.gguf])
    assert raw[:4]==b"H3P1" and len(raw)<12<<20
    off=4; rows={}
    while off<len(raw):
        block,kind,r,w=struct.unpack_from("<IIII",raw,off);off+=16
        if block==0 and kind==3:
            assert w==14336
            rows[r]=struct.unpack_from("<%df"%w,raw,off)
        off+=w*4
    assert len(rows)==16 and off==len(raw)
    key="blocks.0.mlp.fc2.weight"
    db=Safetensor(a.dense_index.parent/json.loads(a.dense_index.read_text())["weight_map"][key])
    A=Safetensor(a.lora)
    names=[f"diffusion_model.blocks.0.mlp.fc2.lora_{x}.weight" for x in ("A","B")]
    rank=A.header[names[0]]["shape"][0]
    proj_a=[A.row(names[0],i) for i in range(rank)]
    proj_b={r:A.row(names[1],r) for r in rows}
    src={r:db.row(key,r) for r in rows}
    n,H,W=705,5376,14336
    F=(a.tapdir/"b0_s0_swiglu_out_705x14336_bf16.raw").open("rb")
    G=(a.tapdir/"b0_s0_fc2_out_705x5376_bf16.raw").open("rb")
    assert os.fstat(F.fileno()).st_size==n*W*2 and os.fstat(G.fileno()).st_size==n*H*2
    by={}
    for name,which in {"text":[0,62,118],"anchor":[119,153,182],"audio":[183,228,256],"target":[257,345,516,704]}.items():
        gg=[];dense=[];gpl=[];dpl=[];native=[];deltas=[];alt_lora=[]
        for i in which:
            f=native_row(F,W,i)
            out=native_row(G,H,i)
            # Both C Metal low-rank linears work with BF16 inputs; test the
            # rounded reference and the stronger full-precision control.
            z0=[dot(f,r) for r in proj_a]
            z=[rounding(y) for y in z0]
            for j in rows:
                u=dot(f,rows[j]);v=dot(f,src[j])
                y=dot(z,proj_b[j]);y0=dot(z0,proj_b[j])
                gg.append(u);dense.append(v)
                gpl.append(rounding(rounding(u)+rounding(y)))
                dpl.append(rounding(rounding(v)+rounding(y)))
                alt_lora.append(rounding(u+y0))
                native.append(out[j]);deltas.append(y)
        by[name]={"native_vs_reference_packed_plus_adapter":compare(native,gpl),
                  "native_vs_fused_f32_sum_control":compare(native,alt_lora),
                  "native_vs_dense_plus_same_adapter":compare(native,dpl),
                  "packed_base_vs_dense_same_activation":compare(gg,dense),
                  "adapter_delta_vs_dense_base":compare(deltas,dense)}
    print(json.dumps({"slices":by,"source_weight_bytes_read":db.n,
          "adapter_bytes_read":A.n,"out_channels_sampled":list(rows),"seconds":time.monotonic()-start},indent=2))
if __name__=="__main__":main()
