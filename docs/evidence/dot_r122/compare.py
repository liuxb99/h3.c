#!/usr/bin/env python3
"""Compare controlled adapter-strength runs using native taps and actual RGB."""
import array,hashlib,json,math,subprocess,sys
from pathlib import Path
a,b,ref=map(Path,sys.argv[1:])
fixed=("e1_text_source_191x5120_bf16.raw","e0_video_input_0x96_f32.raw",
       "e0_audio_input_0x32_f32.raw","step0_denoise_input_latents_43008x1_f32.raw",
       "step0_denoise_input_audio_2368x1_f32.raw")
h={}
for k in fixed:
    x=(a/"taps"/k).read_bytes(); y=(b/"taps"/k).read_bytes()
    if x!=y: raise ValueError(f"uncontrolled input {k}")
    h[k]=hashlib.sha256(x).hexdigest()
def compare(name):
    x,y=[array.array("f",(r/"taps"/name).read_bytes()) for r in (a,b)]
    if len(x)!=len(y) or not x or not all(math.isfinite(k) for k in (*x,*y)):
        raise ValueError(name)
    rms=lambda z:math.sqrt(sum(k*k for k in z)/len(x))
    return dict(elements=len(x),rms_full=rms(x),rms_half=rms(y),
                relative_change=rms([u-v for u,v in zip(x,y)])/rms(x))
def raw(args):
    return subprocess.check_output(["ffmpeg","-v","error",*map(str,args),"-f","rawvideo","-pix_fmt","rgb24","-"])
reference=raw(["-i",ref,"-vf","format=rgb24,crop=896:896:0:128:exact=1,scale=256:256:flags=lanczos","-frames:v",1])
n=3*256*256
idx=(0,5,11,16,21)
def scores(d):
    seq=raw(["-i",d/"matched.mp4","-an","-vf","select="+"+".join(f"eq(n\\,{i})" for i in idx),"-fps_mode","passthrough"])
    assert len(seq)==len(idx)*n and len(reference)==n
    return [round(10*math.log10(255**2/(sum((x-y)**2 for x,y in zip(reference,seq[j*n:(j+1)*n]))/n)),3)
            for j in range(len(idx))]
print(json.dumps(dict(fixed_input_sha256=h,step0_head=compare("s0_model_raw_f32_43008x1_f32.raw"),
    terminal=compare("video_latent_final_f32_43008x1_f32.raw"),
    frames=idx,reference_rgb_psnr_db={"full":scores(a),"half":scores(b)},
    note="pixel error is not a visual pass"),indent=2))
