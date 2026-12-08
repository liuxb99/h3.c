#!/usr/bin/env python3
"""Small independent Qwen vision input/projection oracle and paired causal readout."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"dot_r74"))
from compare_fc2 import Safetensor, buffer_b16, compare, dot, rounding

H, P, M=1152, 16, 2
K=3*2*P*P

def byteshash(r):
    return hashlib.sha256(r).hexdigest()

def read(dir,name,n,kind):
    p=dir/(name+"_le_"+kind+".raw")
    a=p.read_bytes()
    shape={'f32':(4,'f'),'u32':(4,'I'),'bf16':(2,'H')}[kind]
    assert len(a)==n*shape[0],(p,len(a),n*shape[0])
    return buffer_b16(a) if kind=='bf16' else struct.unpack("<"+str(n)+shape[1],a)

def source_tensor(db,key,index=None):
    info=db.header[key]
    assert info["dtype"]=="BF16", (key,info["dtype"])
    sh=info["shape"]; first,last=info["data_offsets"]
    if index is not None:
        stride=math.prod(sh[1:])*2
        assert 0<=index<sh[0]
        first+=index*stride;last=first+stride
    db.f.seek(db.off+first)
    b=db.f.read(last-first)
    assert len(b)==last-first
    db.n+=len(b)
    return buffer_b16(b)

def encode_input(dir,index_path):
    frames, height,width=read(dir,'shape',3,'u32')
    assert frames==1 and height%32==0 and width%32==0
    gh,gw=height//P,width//P; rows=gh*gw
    pixels=read(dir,'pixels',3*height*width,'f32')
    native=read(dir,'patches',rows*K,'bf16')
    positions=read(dir,'position',rows*H,'bf16')
    patch_plus=read(dir,'patch_plus_pos',rows*H,'bf16')
    cos=read(dir,'rope_cos',rows*36,'bf16');sin=read(dir,'rope_sin',rows*36,'bf16')
    def coords(r):
        tile,within=divmod(r,4); y,x=divmod(tile,gw//2)
        return y*2+within//2,x*2+within%2
    def pix(i,r,c):
        return pixels[(i*height+r)*width+c]
    scan=[0,1,2,3,rows//4,rows//2,rows-5,rows-1]
    exact=0; flipped=[]
    for r in range(rows):
        yy,xx=coords(r)
        for k in range(K):
            ct,hw=divmod(k,P*P); c,_=divmod(ct,2);pr,pc=divmod(hw,P)
            x=rounding(2*pix(c,yy*P+pr,xx*P+pc)-1)
            exact+=native[r*K+k]==x
            if r in scan:
                iy,ix=divmod(r,gw)
                flipped.append((native[r*K+k],rounding(2*pix(c,iy*P+pr,ix*P+pc)-1)))
    index=json.loads(index_path.read_text())["weight_map"]
    posname="model.visual.pos_embed.weight"
    wname="model.visual.patch_embed.proj.weight"
    bname="model.visual.patch_embed.proj.bias"
    db,sources={}, {}
    def rt(key,j=None):
        file=index_path.parent/index[key]
        if file not in db: db[file]=Safetensor(file)
        return source_tensor(db[file],key,j)
    pb=rt(bname)
    cs=[i*(H-1)//47 for i in range(48)]
    W={c:rt(wname,c) for c in cs}
    wp={}
    for j in scan:
        h,w=coords(j)
        yy,xx=h*47/(gh-1),w*47/(gw-1)
        y0,x0=int(yy),int(xx);y1=min(47,y0+1);x1=min(47,x0+1)
        dy,dx=yy-y0,xx-x0
        corners=[(y0*48+x0,(1-dy)*(1-dx)),(y0*48+x1,(1-dy)*dx),
                 (y1*48+x0,dy*(1-dx)),(y1*48+x1,dy*dx)]
        for i,_ in corners:
            if i not in sources:sources[i]=rt(posname,i)
        wp[j]=corners
    cross,source_add,gemm,lattice=[],[],[],[]
    for j in scan:
        for c in cs:
            live=positions[j*H+c]
            terms=[rounding(sources[k][c]*rounding(f)) for k,f in wp[j]]
            rounds=0
            for t in terms:rounds=rounding(rounds+t)
            own=rounding(math.fsum(terms))
            cross.append((live,own));source_add.append((live,rounds))
            pred=rounding(dot(native[j*K:(j+1)*K],W[c])+pb[c])
            gemm.append((patch_plus[j*H+c],rounding(pred+live)))
    for r in range(rows):
        xy=coords(r)
        for f in range(36):
            a=xy[f//18] * 10000**(-2*(f%18)/36)
            lattice.extend(((cos[r*36+f],rounding(math.cos(a))),(sin[r*36+f],rounding(math.sin(a)))))
    def pairs(v): return compare(*map(list,zip(*v)))|{"exact":sum(a==b for a,b in v)}
    ret={"patch_layout_exact":exact,"patch_layout_total":len(native),
         "wrong_row_major_order_control":pairs(flipped),"position_native_math":pairs(cross),
         "position_hf_intermediate_add_rounding_comparison":pairs(source_add),
         "patch_dense_projection_plus_live_position":pairs(gemm),
         "vision_rope_bf16_table":pairs(lattice),"source_payload_bytes":sum(x.n for x in db.values()),
         "tap_sha256":{p.name:byteshash(p.read_bytes()) for p in sorted(dir.glob("*.raw"))}}
    for f in db.values():f.f.close()
    return ret

def bytecheck(x,y,pattern):
    a,=x.glob(pattern); b,=y.glob(pattern)
    sha=byteshash(a.read_bytes()); shb=byteshash(b.read_bytes())
    return {"equal":sha==shb,"normal_sha":sha,"neutral_sha":shb}

def paired(root):
    a,b=(root/f".local-r99-{s}-taps" for s in ("normal","neutral"))
    A,B=(root/f".local-r99-{s}-vision" for s in ("normal","neutral"))
    assert set(x.name for x in A.glob("*.raw"))==set(x.name for x in B.glob("*.raw"))
    trace={p.name:bytecheck(A,B,p.name) for p in sorted(A.glob("*.raw"))}
    def bf_rows(d,tag,D):
        p,=d.glob(tag+"_*bf16.raw"); z=p.read_bytes()
        match=re.search(r"_(\d+)x(\d+)_bf16\.raw$",p.name)
        assert match and int(match[2])==D and len(z)==int(match[1])*D*2
        return buffer_b16(z),int(match[1])
    aa,n=bf_rows(a,"e1_text_source",5120)
    bb,m=bf_rows(b,"e1_text_source",5120)
    assert n==m
    # Fixed first-image prefix in this exact pose/prompt can be measured from
    # packed lane 0 source, but use full tensor here (no invented per-span ids).
    h1,_=bf_rows(a,"e1_after_finalnorm",5376)
    h2,_=bf_rows(b,"e1_after_finalnorm",5376)
    raw1,_=bf_rows(a,"e0_hidden_packed",5376)
    raw2,_=bf_rows(b,"e0_hidden_packed",5376)
    lines={}
    for mode in ("normal","neutral"):
        p=root/f".local-r99-{mode}"/"engine.log"
        t=p.read_text(errors="replace")
        hits=re.findall(r"step=(\d+) sigma=[^\s]+ n=\d+ rms_ref=(\S+).*?cos_x0_first=(\S+) cos_x0_shifted_ref=(\S+)",t)
        lines[mode]=[dict(step=int(i),rms_ref=float(r),cos_aligned=float(q),cos_shifted=float(s)) for i,r,q,s in hits]
        assert len(hits)==6
    _,h,w=read(A,"shape",3,"u32")
    N=(h//(P*M))*(w//(P*M))*5376
    def video_bytes(clip):
        return subprocess.check_output(["ffmpeg","-v","error","-i",clip,
            "-vf","scale=64:64:flags=area","-pix_fmt","rgb24","-f","rawvideo","-"])
    av,bv=(video_bytes(root/f".local-r99-{mode}"/"matched.mp4")
           for mode in ("normal","neutral"))
    W=64*64*3
    def mean_delta(x,y):
        assert len(x)==len(y)==22*W
        return [sum(abs(j-m) for j,m in zip(x[k:k+W],y[k:k+W]))/W
                for k in range(0,len(x),W)]
    deltas=mean_delta(av,bv)
    historical=root/".local-r98-refiner-contract"/"matched.mp4"
    hist=mean_delta(av,video_bytes(historical)) if historical.is_file() else None
    return {"visual_tower_taps_before_neutralization":trace,
            "initial_video":bytecheck(a,b,"step0_denoise_input_latents_*.raw"),
            "initial_audio":bytecheck(a,b,"step0_denoise_input_audio_*.raw"),
            "pre_dit_text_layer50_normal_vs_neutral":compare(aa,bb),
            "refined_text_normal_vs_neutral":compare(h1,h2),
            "packed_anchor_rows":compare(raw1[n*5376:n*5376+N],raw2[n*5376:n*5376+N]),
            "packed_nontext_rows":compare(raw1[n*5376:],raw2[n*5376:]),
            "decoded_frame_mean_abs_rgb_delta_0_255":deltas,
            "historical_normal_r98_vs_current_normal_different_traces":hist,
            "anchor_metrics":lines}

def main():
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("index",type=Path)
    p.add_argument("--input-only",action="store_true");a=p.parse_args()
    ret={"vision_input":encode_input(a.root/".local-r99-normal-vision",a.index)}
    if not a.input_only:ret["paired"]=paired(a.root)
    print(json.dumps(ret,indent=2))

if __name__=="__main__":main()
