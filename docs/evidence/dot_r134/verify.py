#!/usr/bin/env python3
"""Check actual ABI-bound output view and compare exact sampler state and clip."""
import hashlib,json,re,sys
from pathlib import Path
a,b=map(Path,sys.argv[1:3])
for d in (a,b):
    if (d/"health.before.json").read_bytes()!=(d/"health.after.json").read_bytes():
        raise ValueError("Mac health changed")
    if (d/"swap.before.txt").read_bytes()!=(d/"swap.after.txt").read_bytes():
        raise ValueError("Mac swap changed")
    assert int((d/"engine.exit").read_text())==0
metric=re.search(r"\[h3-ggml-mm-output-view\] borrowed_calls=(\d+) internal_readback_bytes_elided=(\d+)",(a/"engine.log").read_text())
if not metric:raise ValueError("missing borrowed result summary")
calls,amount=map(int,metric.groups())
assert calls>0 and amount>0
# Verify all prediction/transition tensors, not just visually similar output.
samples={}
for q in sorted((b/"taps").glob("*.raw")):
    if not (re.match(r"s[0-5]_",q.name) or q.name.startswith(("step0_denoise_input", "video_latent_final"))):
        continue
    x=(a/"taps"/q.name).read_bytes();y=q.read_bytes()
    if x!=y:raise ValueError(q.name)
    samples[q.name]=hashlib.sha256(x).hexdigest()
if len(samples)!=27:
    raise ValueError(f"expected initial video/audio, 4x6 modality taps and final video: {len(samples)}")
x=(a/"matched.mp4").read_bytes()
assert x==(b/"matched.mp4").read_bytes()
assert (a/"packed-reference.framemd5").read_bytes()==(b/"packed-reference.framemd5").read_bytes()
def timing(p):
    s=(p/"engine.log").read_text()
    wall=re.findall(r"^\s*(\d+[.]\d+) real",s,re.M)
    rss=re.findall(r"^\s*(\d+)\s+maximum resident set size",s,re.M)
    phy=re.findall(r"^\s*(\d+)\s+peak memory footprint",s,re.M)
    dit=re.findall(r"Pika renoise denoise wall=\s*(\d+[.]\d+)s",s)
    return dict(wall=float(wall[-1]),rss=int(rss[-1]),footprint=int(phy[-1]),dit=float(dit[-1]))
print(json.dumps(dict(borrowed_calls=calls,internal_readback_bytes_elided=amount,
    mp4_sha256=hashlib.sha256(x).hexdigest(),factually_exact_taps=samples,view=timing(a),control=timing(b)),indent=2))
