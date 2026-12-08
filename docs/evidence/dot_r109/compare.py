#!/usr/bin/env python3
"""Compare the same real MP4 frames with the actual center-cropped pilot input."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess

p=argparse.ArgumentParser()
p.add_argument("first", type=Path)
p.add_argument("both", type=Path)
p.add_argument("reference", type=Path)
a=p.parse_args()
SAMPLES=(0,5,11,16,21)
RGB=256*256*3

def ff(*args):
    return subprocess.check_output(["ffmpeg","-v","error",*map(str,args),"-f","rawvideo","-pix_fmt","rgb24","-"])

logs=a.first.joinpath("engine.log").read_text()
crop_info=re.search(r'crop=(\d+)x(\d+)\+(\d+)\+(\d+) canvas=256x256',logs)
assert crop_info, "missing native crop evidence"
w,h,x,y=crop_info.groups()
ref=ff("-i",a.reference,"-vf",f"format=rgb24,crop={w}:{h}:{x}:{y}:exact=1,scale=256:256:flags=lanczos","-frames:v",1)
assert len(ref)==RGB

def get_frames(where):
    buf=ff("-i",where.joinpath("matched.mp4"),"-an","-map","0:v:0")
    assert len(buf)==22*RGB, (where,len(buf))
    return [buf[n*RGB:(n+1)*RGB] for n in SAMPLES]

def psnr(x,y):
    sq=sum((a-b)**2 for a,b in zip(x,y))/len(x)
    return round(10*math.log10(255**2/sq),3) if sq else "identical"

first=get_frames(a.first); both=get_frames(a.both)
print(json.dumps({
    "method": "RGB PSNR only, no identity score; same image at both endpoints",
    "frames": SAMPLES,
    "first_only_to_reference_db": [psnr(z,ref) for z in first],
    "both_to_reference_db": [psnr(z,ref) for z in both],
    "both_to_first_only_db": [psnr(z,w) for z,w in zip(first,both)]
},indent=2))
