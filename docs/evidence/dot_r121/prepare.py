#!/usr/bin/env python3
import array
import importlib.util
import json
from pathlib import Path
import sys
here=Path(__file__).resolve()
spec=importlib.util.spec_from_file_location("r117",here.parents[1]/"dot_r117/audit.py")
r=importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
run,out=map(Path,sys.argv[1:])
sigma=r.read_schedule((run/"engine.log").read_text())[0]
n=43008
init,_=r.load_tap(run,"step0_denoise_input_latents",n)
def save(name,v): (out/f"{name}.f32").write_bytes(array.array("f",v).tobytes())
save("noise",init)
for step in (0,2):
    cur=init if not step else r.load_tap(run,f"s{step-1}_latent_after_renoise_f32",n)[0]
    head,_=r.load_tap(run,f"s{step}_model_raw_f32",n)
    save(f"clean{step}",(r.f32(x+r.f32(sigma[step]*v)) for x,v in zip(cur,head)))
final,_=r.load_tap(run,"video_latent_final_f32",n)
save("terminal",final)
print(json.dumps(dict(elements=n,video_sigmas=sigma,source=str(run)),indent=2))
