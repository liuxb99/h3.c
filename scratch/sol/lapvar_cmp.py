#!/usr/bin/env python3
# R06c 四臂清晰度對比 (2026-11-30): lapvar = 4-邻接 Laplacian 方差, ffmpeg 抽全部帧为 gray raw
import subprocess, sys
import numpy as np

def lapvar_gray(g):
    L = -4*g[1:-1,1:-1] + g[:-2,1:-1] + g[2:,1:-1] + g[1:-1,:-2] + g[1:-1,2:]
    return float(np.var(L))

def arm(path):
    dims = subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','csv=p=0',path],capture_output=True,text=True,check=True).stdout.strip().split(',')
    w,h=int(dims[0]),int(dims[1])
    p = subprocess.run(['ffmpeg','-v','error','-i',path,'-pix_fmt','gray','-f','rawvideo','-'],capture_output=True,check=True)
    n = len(p.stdout)//(w*h)
    frames = np.frombuffer(p.stdout[:n*w*h],dtype=np.uint8).reshape(n,h,w).astype(np.float64)
    vs=[lapvar_gray(f) for f in frames]
    return vs

if __name__=='__main__':
    for arg in sys.argv[1:]:
        name,path=arg.split('=',1)
        vs=arm(path)
        print(f"{name}: frames={len(vs)} min={min(vs):.1f} med={float(np.median(vs)):.1f} max={max(vs):.1f}",flush=True)
