#!/usr/bin/env python3
import hashlib,json,math,subprocess,sys
from pathlib import Path
p=Path(sys.argv[1]); W=H=256; N=W*H*3
ref=subprocess.check_output(["ffmpeg","-v","error","-i",str(p/"observed.mp4"),"-an",
   "-f","rawvideo","-pix_fmt","rgb24","-"])
assert len(ref)==22*N
ref=[ref[i*N:(i+1)*N] for i in range(22)]
idx=(0,11,21)
def load(which,n):
    val=(p/f"{which}-{n:02d}.ppm").read_bytes()
    assert val.startswith(b"P6\n256 256\n255\n")
    val=val.split(b"\n",3)[-1]
    assert len(val)==N
    return val
def psnr(x,y):
    e=sum((a-b)**2 for a,b in zip(x,y))/N
    return 10*math.log10(255**2/max(e,1e-9))
rows={"source":[ref[i] for i in idx],"tail":[load("noise",i) for i in idx],
      "head":[load("clean0",i) for i in idx],"still":[load("anchor",i) for i in idx]}
scores={}
for case in ("tail","head","still"):
    vals=rows[case]
    zero=[round(psnr(x,ref[i]),4) for x,i in zip(vals,idx)]
    peaks=[]
    for x,i in zip(vals,idx):
        neighborhood=range(max(0,i-5),min(i+6,22))
        score=[(psnr(x,ref[t]),t) for t in neighborhood]
        value,t=max(score)
        peaks.append(dict(source_frame=t,delta=t-i,psnr_db=round(value,4)))
    scores[case]=dict(same_frame_psnr_db=zero,best_nearby=peaks,mean_same_frame_db=sum(zero)/3)
with (p/"native-motion-sheet.ppm").open("xb") as f:
    f.write(f"P6\n{W*3} {H*len(rows)}\n255\n".encode())
    for vals in rows.values():
        for j in range(H):
            f.write(b"".join(x[j*W*3:(j+1)*W*3] for x in vals))
print(json.dumps(dict(sample_frames=idx, source_end_to_end_psnr_db=psnr(ref[0],ref[-1]),
  cases=scores,sha256={x:hashlib.sha256((p/x).read_bytes()).hexdigest()
    for x in ("observed.mp4","head-padded.f32","tail-padded.f32")}),indent=2))
