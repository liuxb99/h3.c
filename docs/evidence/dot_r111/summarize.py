#!/usr/bin/env python3
"""Summarize timings of actual packed block-0 projection tiles, no model data."""
import argparse
import collections
import json
from pathlib import Path
import re

p=argparse.ArgumentParser()
p.add_argument("directories",nargs="+",type=Path)
a=p.parse_args()
all_results={}
for path in a.directories:
    log=path.joinpath("engine.log").read_text()
    layout=re.search(r"\[h3-dit-row-admission\] packed=(\d+)",log)
    assert layout, path
    n=int(layout[1])
    proj=collections.defaultdict(list)
    for item in re.findall(r"\[h3-packed-stage-timing\] ([^\n\r]+)",log):
        name,*kv=item.split()
        row=dict(x.split("=") for x in kv)
        proj[name].append(row)
    assert sorted(x.split(".",2)[2] for x in proj)==[
        "attn.out_proj.weight","attn.qkv_proj.weight","mlp.fc1.weight","mlp.fc2.weight"], path
    keys=["drain","pack","mm","setup","wait","device","post"]
    out={}
    for name,tiles in sorted(proj.items()):
        expected=0
        for t in tiles:
            assert int(t["first"])==expected,(name,t)
            expected+=int(t["tokens"])
        assert expected==n,(name,n,expected)
        vals={k:round(sum(float(t[k]) for t in tiles),6) for k in keys}
        info={"calls":len(tiles),"rows":expected,"valid_device_queries":sum(int(t["valid"]) for t in tiles)}
        out[name]=info|vals
    all_results[path.name]={"rows":n,"units":"seconds, nested fields are not additive",
                            "projections":out,
                            "sum":{k:round(sum(r[k] for r in out.values()),6) for k in keys}}
print(json.dumps(all_results,indent=2))
