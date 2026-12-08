#!/usr/bin/env python3
from array import array
from pathlib import Path
import hashlib,json,struct,sys
out,base=map(Path,sys.argv[1:3])
clean=(out/"observed-repeated.f32").read_bytes()
noise=(base/"taps/step0_denoise_input_latents_43008x1_f32.raw").read_bytes()
audio=(base/"taps/s4_audio_after_renoise_f32_2368x1_f32.raw").read_bytes()
assert len(clean)==len(noise)==43008*4 and len(audio)==2368*4
a,b=array("f",clean),array("f",noise)
sigma=struct.unpack("<f",struct.pack("<f",1/3))[0]
out_v=array("f",((1-sigma)*x+sigma*n for x,n in zip(a,b))).tobytes()
for name,data in (("teacher-video.f32",out_v),("teacher-audio.f32",audio)):
    with (out/name).open("xb") as f:f.write(data)
print(json.dumps(dict(sigma=sigma, sha256={k:hashlib.sha256(x).hexdigest()
    for k,x in (("clean",clean),("noise",noise),("video",out_v),("audio",audio))}),indent=2))
