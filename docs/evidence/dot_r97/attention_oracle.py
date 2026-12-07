#!/usr/bin/env python3
"""Independent full-key softmax oracle on selected packed Metal attention rows."""
import hashlib
import json
import math
import mmap
import re
import struct
import sys
from contextlib import ExitStack
from pathlib import Path

root = Path(sys.argv[1])
meta = dict(re.findall(r"^(latent_[thw]) (\d+)$", (root/"meta.txt").read_text(), re.M))
T,H,W = (int(meta[f"latent_{c}"]) for c in "thw")
assert H%2==W%2==0
frame_rows = (H//2)*(W//2)
video_rows = T*frame_rows
assert 0 < video_rows <= 512
audio_count = list(root.glob("step0_denoise_input_audio_*x1_f32.raw"))
source = list(root.glob("e1_text_source_*x5120_bf16.raw"))
assert len(audio_count)==len(source)==1
audio_bytes = audio_count[0].stat().st_size
assert audio_bytes%(32*4)==0
audio_rows = audio_bytes//(32*4)
text_rows = int(source[0].name.split("_")[-2].split("x")[0])
length = text_rows+frame_rows+audio_rows+video_rows
assert 0 < length <= 900
cuts = [0,text_rows,text_rows+frame_rows,text_rows+frame_rows+audio_rows,length]
groups = ["text_presentation","image_condition","audio_target","video_target"]
partitions = {g: [cuts[i],cuts[i+1]] for i,g in enumerate(groups)}
out = {"rows": length,"row_segments": partitions,
       "video_latent_shape_THW":[T,H,W],
       "notes":"Presentation includes Qwen image tokens. Excluding the image condition only renormalizes this layer at fixed QKV; it is not a full ablation.", "passes":[]}
# Reference clean packing definition: text clock, one anchored image,
# two channel-major soundtrack lanes, target rows in latent time order.
# This checks placement, not the unseen encoder values.
assert T>0 and audio_rows%2==0
fn=lambda dim: [(1-dim/math.sqrt(H*W))*16 + (32*dim/math.sqrt(H*W))*i/(dim//2)
                for i in range(dim//2)]
hs,ws=fn(H),fn(W)
grid=lambda t: [(t,y,x) for y in hs for x in ws]
pos=[(i,0.,0.) for i in range(text_rows)] + grid(text_rows)
for w in (ws[0],ws[-1]):
    pos += [(text_rows+i,0.,w) for i in range(audio_rows//2)]
t=text_rows
for i in range(T):
    pos += grid(t)
    t += (1,4,4,4,4)[i%5]*(5/3)
taps=list(root.glob("b0_layout_positions_*x3_f64.raw"))
assert len(taps)==1 and len(taps[0].read_bytes())==24*length
native=list(struct.iter_unpack("<3d",taps[0].read_bytes()))
axis_abs=[max(abs(a[i]-b[i]) for a,b in zip(native,pos)) for i in range(3)]
assert max(axis_abs)<1e-10
out["layout_max_abs_axis_error"]=axis_abs
heads=(0,7,15,23,31,39,47,55)
DIM=128; HEADS=56
def bf16(raw):
    b=bytearray(2*len(raw))
    b[2::4]=raw[::2];b[3::4]=raw[1::2]
    return struct.unpack("<128f",b)
def one(mm,head,row):
    j=(row*HEADS+head)*DIM*2
    return bf16(mm[j:j+DIM*2])
def norm(a):
    return math.sqrt(math.fsum(i*i for i in a))
def mean(a):
    return math.fsum(a)/len(a)
def compare(x,y):
    delta=norm([a-b for a,b in zip(x,y)])
    return delta/max(norm(x),1e-18)
def summary(samples):
    return {"n":len(samples),"mean":mean(samples),"min":min(samples),"max":max(samples)}
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def get(name):
    p=list(root.glob(name+"_*_bf16.raw"))
    assert len(p)==1, (name,p)
    return p[0]

queries = []
for g,(a,b) in partitions.items():
    rr = [a+(b-a-1)*i//3 for i in range(4)]
    queries.extend((g,i) for i in sorted(set(rr)))
def refiner_summary(tap,width,rows):
    p=list(root.glob(f"e1_{tap}_*x{width}_bf16.raw"))
    assert len(p)==1
    n=width*text_rows*2
    assert n<=p[0].stat().st_size<=2*n
    ans=[]
    with p[0].open("rb") as fh:
        for row in rows:
            fh.seek(row*width*2)
            raw=fh.read(width*2)
            f=bytearray(2*len(raw));f[2::4]=raw[::2];f[3::4]=raw[1::2]
            xyz=struct.unpack(f"<{width}f",f)
            assert all(math.isfinite(x) for x in xyz)
            ans.append(norm(xyz)/math.sqrt(width))
    return {"rms":summary(ans),"raw_sha256":sha(p[0])}

rids=[min(text_rows-1,i*(text_rows-1)//11) for i in range(12)]
out["text_refiner"]={tag:refiner_summary(tag,w,rids) for tag,w in [
    ("text_source",5120),("after_cond",5376),("after_refiner0",5376),
    ("after_refiner1",5376),("after_finalnorm",5376)]}
for step in (0,5):
    for block in (0,25,49):
        name=f"b{block}_s{step}"
        paths=[get(name+"_"+x) for x in
             ("q_post_qknorm_rope","k_post_qknorm_rope","v_after_qkv","attention_out")]
        # Some native backing buffers have larger capacity than the active
        # shape; compare only the first declared 705*56*128 values.
        minbytes=length*HEADS*DIM*2
        assert all(minbytes <= x.stat().st_size <= 3*minbytes for x in paths)
        metrics={g:{k:[] for k in groups+["metal_rel_l2","drop_image_condition_rel_l2"]}
                 for g in groups}
        with ExitStack() as st:
            q,k,v,m=[st.enter_context(mmap.mmap(st.enter_context(p.open("rb")).fileno(),0,access=mmap.ACCESS_READ)) for p in paths]
            for h in heads:
                K=[one(k,h,r) for r in range(length)]
                V=[one(v,h,r) for r in range(length)]
                vcols=list(zip(*V))
                i,j=partitions["image_condition"]
                for group,row in queries:
                    query=one(q,h,row)
                    logits=[math.fsum(a*b for a,b in zip(query,key))/math.sqrt(DIM) for key in K]
                    offset=max(logits)
                    weight=[math.exp(z-offset) for z in logits]
                    denom=math.fsum(weight)
                    prob=[x/denom for x in weight]
                    aweights=[*prob[:i],*([0.]*(j-i)),*prob[j:]]
                    other=math.fsum(aweights)
                    ref=[math.fsum(a*b for a,b in zip(prob,c)) for c in vcols]
                    no_anchor=[math.fsum(a*b for a,b in zip(aweights,c))/other for c in vcols]
                    native=one(m,h,row)
                    assert all(math.isfinite(n) for n in ref+no_anchor+list(native))
                    d=metrics[group]
                    for g,(l,r) in partitions.items():
                        d[g].append(math.fsum(prob[l:r]))
                    d["metal_rel_l2"].append(compare(ref,native))
                    d["drop_image_condition_rel_l2"].append(compare(ref,no_anchor))
        out["passes"].append({"step":step,"block":block,"heads":heads,
            "files":[{"name":p.name,"bytes":p.stat().st_size,
                      "sha256":sha(p)} for p in paths],
            "by_query":{g:{field:summary(vals) for field,vals in a.items()} for g,a in metrics.items()}})
print(json.dumps(out,indent=2))
