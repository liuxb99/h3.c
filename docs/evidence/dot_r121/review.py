#!/usr/bin/env python3
import json,math,subprocess,sys
from pathlib import Path
out, ref, mp4=map(Path,sys.argv[1:4])
dims=(256,256)
cases=("anchor","noise","clean0","clean2","terminal")
samples=(0,11,21)
def decode(extra):
    return subprocess.check_output(["ffmpeg","-v","error",*map(str,extra),"-f","rawvideo","-pix_fmt","rgb24","-"])
source=decode(["-i",ref,"-vf","format=rgb24,crop=896:896:0:128:exact=1,scale=256:256:flags=lanczos","-frames:v",1])
source_hash=__import__("hashlib").sha256(source).hexdigest()
video=decode(["-i",mp4,"-an","-vf","select=eq(n\\,0)+eq(n\\,11)+eq(n\\,21)","-fps_mode","passthrough"])
N=256*256*3
assert len(source)==N and len(video)==3*N
def load(case,sample):
    data=(out/f"{case}-{sample:02d}.ppm").read_bytes()
    header=b"P6\n256 256\n255\n"
    assert data.startswith(header) and len(data)==len(header)+N
    return data[len(header):]
panels={case:[load(case,s) for s in samples] for case in cases}
def psnr(a,b):
    e=sum((x-y)**2 for x,y in zip(a,b))/N
    return round(10*math.log10(255**2/e),3) if e else "exact"
w,h=256*3,256*(1+len(cases))
with (out/"diagnostic-sheet.ppm").open("xb") as f:
    f.write(f"P6\n{w} {h}\n255\n".encode())
    for row in ([source]*3,*panels.values()):
        for y in range(256):
            f.write(b"".join(x[y*768:(y+1)*768] for x in row))
print(json.dumps({"samples":samples,"row_order":["reference",*cases],
    "rgb_source_sha256":source_hash,"reference_psnr_db":{k:[psnr(u,source) for u in v] for k,v in panels.items()},
    "terminal_vs_actual_h264_psnr_db":[psnr(panels["terminal"][i],video[i*N:(i+1)*N]) for i in range(3)],
    "note":"Diagnostic pixel metrics; not identity or continuity scores."},indent=2))
