#!/usr/bin/env python3
"""Audit actual native FL2VA anchor, projection, packed ordering, and scale."""
import argparse,json,math,struct,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def floats(p):
    a=p.read_bytes()
    return struct.unpack("<%df"%(len(a)//4),a)
def bf16(x):
    p=struct.unpack("<I",struct.pack("<f",x))[0]
    return ((p + 0x7fff + ((p >> 16)&1)) >>16)&0xffff
def from_bits(y):return struct.unpack("<f",struct.pack("<I",y<<16))[0]
def errors(a,b):
    aa=math.fsum(i*i for i in a);bb=math.fsum(i*i for i in b)
    ab=math.fsum(i*j for i,j in zip(a,b))
    return {"n":len(a),"max_abs":max(abs(i-j) for i,j in zip(a,b)),
            "rel_l2":math.sqrt(math.fsum((i-j)**2 for i,j in zip(a,b))/max(bb,1e-30)),
            "cos":ab/math.sqrt(max(aa*bb,1e-60))}
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("taps",type=Path);ap.add_argument("anchor",type=Path)
    ap.add_argument("pilot_md5",type=Path);ap.add_argument("control_md5",type=Path);a=ap.parse_args()
    t=a.taps
    x=(t/"e0_video_input_0x96_f32.raw").read_bytes()
    anchor=a.anchor.read_bytes();assert len(anchor)==64*96*4
    p=t/"e0_hidden_packed_705x5376_bf16.raw";h=p.read_bytes()
    H=5376;text=119;vis=64;audio=74;video=448
    assert len(h)==(text+vis+audio+video)*H*2
    xf=struct.unpack("<%df"%(len(x)//4),x)
    pos=(t/"b0_layout_positions_705x3_f64.raw").read_bytes()
    P=list(struct.iter_unpack("<ddd",pos))
    assert set(z[0] for z in P[text:text+vis])=={119.}
    assert h[:text*H*2]==(t/"e0_refined_text_0x5376_bf16.raw").read_bytes()
    wv=floats(t/"e2_video_patch_w_0x96_f32.raw");bv=floats(t/"e2_video_patch_b_1x5376_f32.raw")
    wa=floats(t/"e2_audio_patch_w_0x32_f32.raw");ba=floats(t/"e2_audio_patch_b_1x5376_f32.raw")
    xa=floats(t/"e0_audio_input_0x32_f32.raw")
    def project(inp,weights,bias,dim,start,row_offset,count):
        refs=[];samples=[];bits=[]
        for r in sorted(set([0,1,count//4,count//2,count-2,count-1])):
            ra=(r+row_offset)*dim
            z=inp[ra:ra+dim]
            for c in range(0,H,29):
                v=math.fsum(x*y for x,y in zip(z,weights[c*dim:(c+1)*dim]))+bias[c]
                b=struct.unpack_from("<H",h,2*((start+r)*H+c))[0]
                refs.append(from_bits(bf16(v)));samples.append(from_bits(b));bits.append(b==bf16(v))
        result=errors(samples,refs);result["bf16_equal_fraction"]=sum(bits)/len(bits)
        return result
    q={
      "anchor_matches_augmented_roundtrip_bytes":x[:len(anchor)]==anchor,
      "anchor_errors":errors(xf[:len(anchor)//4],struct.unpack("<6144f",anchor)),
      "layout_rows":[119,64,74,448],
      "text_copy_exact":True,
      "anchor_projection":project(xf,wv,bv,96,text,0,vis),
      "audio_projection":project(xa,wa,ba,32,text+vis,0,audio),
      "target_projection":project(xf,wv,bv,96,text+vis+audio,vis,video),
      "seed":20261207,
      "trace_frame_hashes_equal_to_nondump":a.pilot_md5.read_bytes()==a.control_md5.read_bytes(),
      "anchor_sha256":sha(a.anchor)}
    rows={parts[0]:[float(x) for x in parts[-2:]] for line in (t/"manifest.tsv").read_text().splitlines() if len(parts:=line.split("\t"))==10}
    q["native_rms"]={k:v[1] for k,v in rows.items()}
    print(json.dumps(q,indent=2))
    assert q["anchor_errors"]["max_abs"]<2e-5
    assert max(q[n]["rel_l2"] for n in ("anchor_projection","audio_projection","target_projection"))<.005
if __name__=="__main__":main()
