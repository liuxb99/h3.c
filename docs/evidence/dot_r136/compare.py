#!/usr/bin/env python3
"""Summarize completed target-size first-block component experiments only."""
import json,re,statistics
from pathlib import Path
out={}
for arm in ("pages","control"):
  rows=[]
  for n in (1,2,3):
    d=Path(f".local-r136-block-{arm}-{n}")
    assert "one real DiT block only; no video" in (d/"status").read_text()
    assert not (d/"matched.mp4").exists()
    for x in ("health", "swap"):
      ext="json" if x=="health" else "txt"
      assert (d/f"{x}.before.{ext}").read_bytes()==(d/f"{x}.after.{ext}").read_bytes()
    log=(d/"engine.log").read_text()
    size=re.findall(r"h3-dit-row-admission\] packed=(\d+)",log)
    assert size==["39781"],size
    dit=re.findall(r"Pika renoise denoise wall=\s*(\d+[.]\d+)s",log)
    rss=re.findall(r"^\s*(\d+)\s+maximum resident set size",log,re.M)
    phy=re.findall(r"^\s*(\d+)\s+peak memory footprint",log,re.M)
    wall=re.findall(r"^\s*(\d+[.]\d+) real",log,re.M)
    inp=re.search(r"upload_bytes_elided=(\d+) fallback_copy_bytes=(\d+)",log)
    y=re.search(r"internal_readback_bytes_elided=(\d+)",log)
    assert (inp is not None)==(y is not None)==(arm=="pages")
    f={k:v for k,v in re.findall(r"h3-packed-block-probe\] row=(\d+) rms=[0-9.eE+-]+ fnv64=([0-9a-f]+)",log)}
    assert len(f)==3
    rows.append(dict(dit_s=float(dit[-1]),wall_s=float(wall[-1]),rss_bytes=int(rss[-1]),footprint_bytes=int(phy[-1]),
                  packed_input_elided=int(inp[1]) if inp else 0,packed_input_fallback=int(inp[2]) if inp else 0,
                  packed_output_elided=int(y[1]) if y else 0,sample_fnv64=f))
  out[arm]=dict(n=3,median_dit_s=statistics.median(r["dit_s"] for r in rows),
    median_wall_s=statistics.median(r["wall_s"] for r in rows),runs=rows)
out["dit_change_percent"]=100*(out["pages"]["median_dit_s"]/out["control"]["median_dit_s"]-1)
out["note"]="Timing comparison, not end-to-end target synthesis and not a same-activation arithmetic control."
print(json.dumps(out,indent=2))
