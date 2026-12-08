#!/usr/bin/env python3
import json,math,subprocess,sys
from pathlib import Path
p=Path(sys.argv[1]);end=Path(".local-r130-motion/observed.mp4")
N=256*256*3; nums=(0,11,21)
dec=subprocess.check_output(["ffmpeg","-v","error","-i",str(end),"-an","-f","rawvideo","-pix_fmt","rgb24","-"])
assert len(dec)==22*N
rows={"source":[dec[n*N:(n+1)*N] for n in nums]}
for k,tag in (("unit4","noise"),("gain4","clean0"),("unit5","clean2"),("gain5","terminal")):
    rows[k]=[(p/f"{tag}-{n:02d}.ppm").read_bytes().split(b"\n",3)[-1] for n in nums]
    assert all(len(v)==N for v in rows[k])
with (p/"gain-compare.ppm").open("xb") as f:
    f.write(b"P6\n768 1280\n255\n")
    for vals in rows.values():
      for y in range(256):
        f.write(b"".join(v[y*768:(y+1)*768] for v in vals))
def psnr(a,b): return round(10*math.log10(255**2/max(sum((x-y)**2 for x,y in zip(a,b))/N,1e-9)),3)
print(json.dumps(dict(ordered_rows=list(rows),sample_frames=nums,rgb_psnr_db={
    k:[psnr(v,w) for v,w in zip(row,rows["source"])] for k,row in rows.items() if k!="source"},
    provenance="gain variants are offline proposals decoded by native VAE; not generation"),indent=2))
