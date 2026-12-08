#!/usr/bin/env python3
"""Evaluate actual final-step teacher prediction against a known latent."""
import array,hashlib,json,math,sys
from pathlib import Path
root,run=map(Path,sys.argv[1:3])
def read(p,n):
    data=p.read_bytes(); values=array.array("f",data)
    if len(values)!=n or not all(map(math.isfinite,values)): raise ValueError(p)
    return values,hashlib.sha256(data).hexdigest()
n=43008
v,h=read(root/"teacher-video.f32",n)
x,xh=read(root/"observed-repeated.f32",n)
t=run/"taps"
vi,vih=read(t/"step0_denoise_input_latents_43008x1_f32.raw",n)
_,ah=read(root/"teacher-audio.f32",2368)
_,aih=read(t/"step0_denoise_input_audio_2368x1_f32.raw",2368)
if h!=vih or ah!=aih: raise ValueError("engine did not consume exact supplied latents")
p,ph=read(t/"video_latent_final_f32_43008x1_f32.raw",n)
meta=json.loads((root/"inputs.json").read_text())
step=meta.get("step",5)
raw,_=read(t/f"s{step}_model_raw_f32_43008x1_f32.raw",n)
sig=meta["sigma"]
rms=lambda a:math.sqrt(sum(x*x for x in a)/len(a))
delta=[z-(y+sig*u) for y,u,z in zip(v,raw,p)]
if max(map(abs,delta))>1e-6: raise ValueError("unexpected final transition")
def cos(a,b): return sum(x*y for x,y in zip(a,b))/(rms(a)*rms(b)*len(a))
before=rms([y-z for y,z in zip(v,x)])
after=rms([y-z for y,z in zip(p,x)])
reverse=rms([y-sig*u-z for y,u,z in zip(v,raw,x)])
ideal=[(u-w)/sig for u,w in zip(x,v)]
gain=sum(u*w for u,w in zip(raw,ideal))/sum(u*u for u in raw)
print(json.dumps(dict(elements=n,input_video_exact=True,input_audio_exact=True,
    sigma=sig,teacher_prediction_sha256=ph,reference_latent_sha256=xh,
    reference_rms=rms(x),input_error_rms=before,output_error_rms=after,
    improvement_percent=100*(1-after/before),offline_reversed_head_error_rms=reverse,
    best_unconstrained_linear_gain=gain,input_cosine=cos(v,x),
    output_cosine=cos(p,x),head_vs_ideal_correction_cosine=cos(raw,ideal),
    final_step_max_residual=max(map(abs,delta)),
    note="Known-image repeated latent diagnostic, not free generation"),indent=2))
