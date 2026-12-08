#!/usr/bin/env python3
import array,ctypes,hashlib,json,re,sys
from pathlib import Path
base=Path(".local-r126-smoke-locked-renoise")
stage=int(sys.argv[1])
if stage not in (2,4): raise ValueError("R129 uses knots 2 or 4")
out=Path(f".local-r129-input-{stage}")
out.mkdir()
src=Path(".local-r127-motion/tail-padded.f32").read_bytes()
noise=(base/"taps/step0_denoise_input_latents_43008x1_f32.raw").read_bytes()
audio=(base/f"taps/s{stage-1}_audio_after_renoise_f32_2368x1_f32.raw").read_bytes()
m=re.search(rf"sigma\[{stage}\] video=(\S+) audio=(\S+)",(base/"engine.log").read_text())
sigma=ctypes.c_float(float(m[1])).value
assert len(src)==len(noise)==43008*4 and len(audio)==2368*4
mix=array.array("f",((1-sigma)*x+sigma*y for x,y in zip(array.array("f",src),array.array("f",noise)))).tobytes()
assets={"observed-repeated.f32":src,"teacher-video.f32":mix,"teacher-audio.f32":audio}
for name,data in assets.items():
    with (out/name).open("xb") as f:f.write(data)
with (out/"inputs.json").open("x") as f:
    json.dump(dict(step=stage,sigma=sigma,audio_sigma=float(m[2]),
        hashes={k:hashlib.sha256(v).hexdigest() for k,v in assets.items()}),f,indent=2)
