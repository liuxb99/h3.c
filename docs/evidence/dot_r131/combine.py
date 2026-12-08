#!/usr/bin/env python3
"""Summarize controlled packed vs original projection pairs, no end-to-end claims."""
import hashlib,json,statistics
from pathlib import Path
result={}
for step in (2,5):
    r=Path(f".local-r131-smoke-locked-{step}")
    base=Path(f".local-r130-smoke-locked-{step}")
    aud=json.loads((r/"audit.json").read_text())
    groups={}
    keys=None
    for k,q in aud["samples"].items():
        category=k.split(".",2)[-1].removesuffix(".weight")
        vals=groups.setdefault(category,[])
        record=q["post_adapter_packed_vs_original_same_adapter"]
        if keys is None: keys=list(record)
        vals.append({"name":k,"source_difference":record,
                     "packed_cpu_difference":q["packed_metal_vs_packed_cpu"],
                     "adapter_delta_vs_original_base_rms":q["adapter_delta_vs_original_base_rms"]})
    p=(r/"matched.mp4").read_bytes(); other=(base/"matched.mp4").read_bytes()
    result[step]=dict(rows_files=len(list((r/"rows").glob("*.rows"))),sample_metric_names=keys,
        actual_mp4_sha256=hashlib.sha256(p).hexdigest(),same_as_untraced_R130=p==other,
        original_payload_bytes=aud["source_payload_bytes_read"],groups=groups)
print(json.dumps(result,indent=2))
