#!/usr/bin/env python3
"""Held-out test of frozen scalar gains. Gain outputs are offline probes."""
from pathlib import Path
from array import array
import hashlib,json,math,subprocess
rows={}
def rms(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a))
def read(p):
    v=array("f",p.read_bytes())
    assert len(v)==43008
    return v
for k in (2,4,5):
    a=Path(f".local-r130-input-{k}"); d=Path(f".local-r130-smoke-locked-{k}")
    info=json.loads((a/"inputs.json").read_text())
    raw=json.loads(subprocess.check_output(["python3","docs/evidence/dot_r125/audit.py",str(a),str(d)]))
    sig,gain=info["sigma"],info["gain"]
    truth=read(a/"observed-repeated.f32")
    x=read(a/"teacher-video.f32")
    v=read(d/f"taps/s{k}_model_raw_f32_43008x1_f32.raw")
    proposal=array("f",(u+sig*gain*s for u,s in zip(x,v)))
    candidate=d/"frozen-gain-proposal.f32"
    assert not candidate.exists()
    candidate.write_bytes(proposal.tobytes())
    fixture_hash=hashlib.sha256(next((d/"taps").glob("e1_text_source_*x5120_bf16.raw")).read_bytes()).hexdigest()
    rows[k]=dict(sigma=sig,gain_fixed_prior=gain,heldout_optimal_gain_not_used=raw["best_unconstrained_linear_gain"],
        head_cosine=raw["head_vs_ideal_correction_cosine"],input_error=raw["input_error_rms"],
        actual_unit_gain_error=raw["output_error_rms"],offline_frozen_gain_error=rms(proposal,truth),
        fixture_hash=fixture_hash,source=raw["reference_latent_sha256"],
        proposal_sha256=hashlib.sha256(proposal.tobytes()).hexdigest())
assert len({v["fixture_hash"] for v in rows.values()})==1
assert len({v["source"] for v in rows.values()})==1
assert rows[2]["source"]!="01ab3f1e9ff3171c0472b4cbda78ed46b7d5dd2c2653fed8500928e75d24ebb1"
print(json.dumps(rows,indent=2))
