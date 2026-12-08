#!/usr/bin/env python3
import json,math,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]); N=256*256*3; idx=(0,11,21)
def mp4(path):
    raw=subprocess.check_output(["ffmpeg","-v","error","-i",str(path),"-an","-f","rawvideo","-pix_fmt","rgb24","-"])
    assert len(raw)==22*N
    return [raw[i*N:(i+1)*N] for i in idx]
def samples(name):
    out=[]
    for i in idx:
        p=(root/f"{name}-{i:02d}.ppm").read_bytes()
        assert p.startswith(b"P6\n256 256\n255\n")
        out.append(p.split(b"\n",3)[-1])
        assert len(out[-1])==N
    return out
def score(a,b):
    return round(10*math.log10(255**2/max(sum((x-y)**2 for x,y in zip(a,b))/N,1e-9)),3)
ref=mp4(Path(".local-r127-motion/observed.mp4"))
rows={"observed":ref,"knot2_before":samples("noise"),"knot2_after":samples("clean0"),
      "knot4_before":samples("clean2"),"knot4_after":samples("terminal")}
with (root/"staged-motion-sheet.ppm").open("xb") as f:
    f.write(b"P6\n768 1280\n255\n")
    for row in rows.values():
        for j in range(256):
            f.write(b"".join(x[j*768:(j+1)*768] for x in row))
print(json.dumps(dict(samples=idx,rows=list(rows),
    observed_psnr_db={k:[score(a,b) for a,b in zip(v,ref)] for k,v in rows.items() if k!="observed"},
    actual_mp4_vs_direct_db={k:[score(a,b) for a,b in
        zip(rows[f"knot{k}_after"],mp4(Path(f".local-r129-smoke-locked-{k}/matched.mp4")))]
        for k in (2,4)}),indent=2))
