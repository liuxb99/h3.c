#!/usr/bin/env python3
"""Verify the produced H.264 timeline and compare native sample RGB to input."""
import argparse
from fractions import Fraction
import json
import math
from pathlib import Path
import re
import subprocess

p=argparse.ArgumentParser()
p.add_argument("run",type=Path)
p.add_argument("reference",type=Path)
a=p.parse_args()
movie=a.run/"matched.mp4"
samples=[0,31,62,93,123]
probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0",
    "-show_frames","-show_streams","-show_entries","frame=best_effort_timestamp:stream=time_base,width,height,codec_name",
    "-of","json",str(movie)]))
stream=probe["streams"][0]
pts=[int(z["best_effort_timestamp"]) for z in probe["frames"]]
assert len(pts)==124 and pts[0]==0,pts
assert all(Fraction(b-a)*Fraction(stream["time_base"])==Fraction(1,24)
           for a,b in zip(pts,pts[1:])),pts
assert (stream["width"],stream["height"],stream["codec_name"])==(1344,768,"h264")

def frames(*args):
    return subprocess.check_output(["ffmpeg","-v","error",*map(str,args),"-f","rawvideo","-pix_fmt","rgb24","-"])

crop=re.search(r"crop=(\d+)x(\d+)\+(\d+)\+(\d+) canvas=1344x768",(a.run/"engine.log").read_text())
assert crop
w,h,x,y=crop.groups()
ref=frames("-i",a.reference,"-vf",f"format=rgb24,crop={w}:{h}:{x}:{y}:exact=1,scale=1344:768:flags=lanczos","-frames:v",1)
select="select="+"+".join(f"eq(n\\,{n})" for n in samples)
rgb=frames("-i",movie,"-an","-map","0:v:0","-vf",select,"-fps_mode","passthrough")
assert len(ref)==1344*768*3 and len(rgb)==len(ref)*len(samples)
scores=[]
for i,n in enumerate(samples):
    z=rgb[i*len(ref):(i+1)*len(ref)]
    mse=sum((u-v)**2 for u,v in zip(z,ref))/len(ref)
    scores.append(round(10*math.log10(255**2/mse),3) if mse else "identical")
print(json.dumps(dict(stream=stream,frames=len(pts),pts_step="1/24",samples=samples,
                      rgb_psnr_db_to_input=scores,note="PSNR is not an identity assessment"),indent=2))
