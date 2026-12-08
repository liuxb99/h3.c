#!/usr/bin/env python3
import json,math,subprocess,sys
from pathlib import Path
p,a,b=map(Path,sys.argv[1:4])
N=256*256*3
idx=(0,11,21)
def mp4(f):
    r=subprocess.check_output(["ffmpeg","-v","error","-i",str(f),"-an","-f","rawvideo","-pix_fmt","rgb24","-"])
    assert len(r)==22*N
    return [r[i*N:(i+1)*N] for i in idx]
def copy(label,i):
    r=(p/f"{label}-{i:02d}.ppm").read_bytes()
    assert r.startswith(b"P6\n256 256\n255\n")
    r=r.split(b"\n",3)[-1];assert len(r)==N
    return r
def psnr(a,b):
    return round(10*math.log10(255**2/max(sum((x-y)**2 for x,y in zip(a,b))/N,1e-9)),3)
rows={"observed":mp4(a),"native_unnoised":[copy("clean2",i) for i in idx],
      "noised_before":[copy("clean0",i) for i in idx],"after":[copy("terminal",i) for i in idx],
      "actual_mp4":mp4(b)}
with (p/"motion-teacher-sheet.ppm").open("xb") as f:
    f.write(b"P6\n768 1280\n255\n")
    for row in rows.values():
        for y in range(256):
            f.write(b"".join(x[y*768:(y+1)*768] for x in row))
print(json.dumps(dict(samples=idx,ordered_rows=list(rows),
  observed_psnr={k:[psnr(x,y) for x,y in zip(v,rows["observed"])] for k,v in rows.items() if k!="observed"},
  known_latent_decode_psnr={k:[psnr(x,y) for x,y in zip(rows[k],rows["native_unnoised"])] for k in ("noised_before","after")},
  actual_mp4_vs_direct_decode=[psnr(x,y) for x,y in zip(rows["actual_mp4"],rows["after"])]),indent=2))
