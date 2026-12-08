#!/usr/bin/env python3
import json,re,subprocess,sys
from pathlib import Path
a,b=map(Path,sys.argv[1:3])
report=json.loads(subprocess.check_output(["python3","docs/evidence/dot_r134/verify.py",str(a),str(b)]))
m=re.search(r"\[h3-ggml-mm-input-view\] borrowed_calls=(\d+) upload_bytes_elided=(\d+) fallback_copy_bytes=(\d+) bounded_span=(\d+)",(a/"engine.log").read_text())
if not m:raise ValueError("missing input-view counters")
n,elided,copy,span=map(int,m.groups())
assert n>0 and elided>0 and span==64*1024*1024
assert "[h3-ggml-mm-input-view]" not in (b/"engine.log").read_text()
report.update(input_borrowed_calls=n,input_upload_bytes_elided=elided,
    input_fallback_copy_bytes=copy,input_bounded_span_bytes=span)
print(json.dumps(report,indent=2))
