#!/usr/bin/env python3
"""Bounded, pinned Pika official FP32 versus local converted BF16 FC1 B."""
import argparse, concurrent.futures, json, math, re, struct, subprocess, time
from pathlib import Path
def metrics(a,b):
    aa,bb=sum(x*x for x in a),sum(x*x for x in b)
    ab=sum(x*y for x,y in zip(a,b))
    return {"cos":ab/math.sqrt(aa*bb),"local_to_official_rms":math.sqrt(aa/bb),"rel_l2":math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/bb)}
def local_header(path):
    f=path.open("rb"); n=struct.unpack("<Q",f.read(8))[0]
    with f: return json.loads(f.read(n)),8+n
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("local",type=Path); ap.add_argument("scratch",type=Path); a=ap.parse_args()
    rev="ca45d99f9b1d1859ffb9dc1cd6bfaaa994257f56"
    url=f"https://huggingface.co/Pika-Labs/Pika-H3-Flex/resolve/{rev}/fl2va/adapter.safetensors"
    a.scratch.mkdir(parents=True,exist_ok=True)
    def remote(label,start,size):
        assert 0<size<131072
        path=a.scratch/(label+".bin"); http=a.scratch/(label+".http")
        subprocess.run(["curl","-fsSL","--max-filesize","131072","--max-time","20","--retry","1","-r",f"{start}-{start+size-1}","-D",str(http),"-o",str(path),url],check=True)
        hdr=http.read_text()
        assert re.search(rf"^content-range: bytes {start}-{start+size-1}/2767274120$",hdr,re.M|re.I)
        data=path.read_bytes()
        assert len(data)==size
        http.unlink(); path.unlink()
        return data
    t=time.monotonic()
    n=struct.unpack("<Q",remote("length",0,8))[0]; rh=json.loads(remote("header",8,n))
    lh,lbase=local_header(a.local)
    def compare(pair):
        p,l=pair
        k=p+".ff.net.0.proj.lora_B.default.weight"; lk="diffusion_model."+l+".mlp.fc1.lora_B.weight"
        q,s=rh[k],lh[lk]; assert q["shape"]==s["shape"]==[28672,128] and q["dtype"]=="F32" and s["dtype"]=="BF16"
        def rr(row):
            j=8+n+q["data_offsets"][0]+row*128*4
            return struct.unpack("<1024f",remote(l+str(row),j,4096))
        def lr(row):
            with a.local.open("rb") as f:
                f.seek(lbase+s["data_offsets"][0]+row*128*2); b=f.read(2048)
            x=bytearray(4096);x[2::4]=b[::2];x[3::4]=b[1::2]
            return struct.unpack("<1024f",x)
        one,two=901,901+14336
        r=rr(one)+rr(two); local=lr(one)+lr(two); swap=local[1024:]+local[:1024]
        return {"key":lk,"first_sample_rows":[one,two],"rows_per_sample":8,"direct":metrics(local,r),"half_swapped":metrics(swap,r)}
    pairs=[(f"transformer_blocks.{b}",f"blocks.{b}") for b in [0,25,49]]+[("token_refiner.refiner_blocks.0","token_refiner.blocks.0")]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(compare,pairs))
    print(json.dumps({"official_revision":rev,"remote_bytes":8+n+len(pairs)*8192,"local_asset":a.local.name,"samples":results,"wall_seconds":time.monotonic()-t},indent=2))
    assert all(x["half_swapped"]["cos"]>0.9999 and x["half_swapped"]["rel_l2"]<0.005 and abs(x["direct"]["cos"])<0.2 for x in results)
if __name__=="__main__": main()
