#!/usr/bin/env python3
"""Out-of-sample test plan: distinct source frame interval and native noise seed."""
from pathlib import Path
import array,ctypes as c,hashlib,json,re,sys
stage=int(sys.argv[1])
assert stage in (2,4,5)
# Fixed R129/R128 gains before this held-out experiment.
gains={2:1.2230367271254619,4:0.4336267945568168,5:0.05021655332526226}
seed=20261228
class RNG(c.Structure):
    _fields_=[("state",c.c_uint64),("increment",c.c_uint64),
              ("spare",c.c_float),("has_spare",c.c_int)]
lib=c.CDLL(str(Path(".local-r117-bin/rng.dylib").resolve()))
rng=RNG()
lib.h3_rng_seed.argtypes=[c.POINTER(RNG),c.c_uint64]
lib.h3_rng_seed.restype=None
lib.h3_rng_fill_normal.argtypes=[c.POINTER(RNG),c.POINTER(c.c_float),c.c_size_t]
lib.h3_rng_fill_normal.restype=None
buf=(c.c_float*43008)()
lib.h3_rng_seed(c.byref(rng),seed)
lib.h3_rng_fill_normal(c.byref(rng),buf,len(buf))
base=Path(".local-r126-smoke-locked-renoise")
a=Path(".local-r130-motion/tail-padded.f32").read_bytes()
audio=(base/f"taps/s{stage-1}_audio_after_renoise_f32_2368x1_f32.raw").read_bytes()
m=re.search(rf"sigma\[{stage}\] video=(\S+) audio=(\S+)",(base/"engine.log").read_text())
sigma=c.c_float(float(m[1])).value
assert len(a)==43008*4 and len(audio)==2368*4
video=array.array("f",((1-sigma)*x+sigma*y for x,y in zip(array.array("f",a),buf))).tobytes()
out=Path(f".local-r130-input-{stage}");out.mkdir()
assets={"observed-repeated.f32":a,"teacher-video.f32":video,"teacher-audio.f32":audio}
for n,v in assets.items(): (out/n).write_bytes(v)
(out/"inputs.json").write_text(json.dumps(dict(step=stage,sigma=sigma,gain=gains[stage],noise_seed=seed,
   noise_sha256=hashlib.sha256(bytes(buf)).hexdigest(),asset_sha256={k:hashlib.sha256(v).hexdigest()
      for k,v in assets.items()}),indent=2))
