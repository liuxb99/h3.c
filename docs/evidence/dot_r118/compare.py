#!/usr/bin/env python3
"""Lane-wise paired A/B; no image scores are inferred from latent distances."""
import importlib.util
import json
from pathlib import Path
import sys

p = Path(__file__).resolve().parents[1] / "dot_r117/audit.py"
spec = importlib.util.spec_from_file_location("audit_r117", p)
r117 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r117)
a, b = map(Path, sys.argv[1:3])
log = (b / "engine.log").read_text()
if "[h3-pika-matched-euler]" not in log:
    raise ValueError("Euler control was not enabled")
assert r117.read_schedule((a/"engine.log").read_text()) == r117.read_schedule(log)
ladders = r117.read_schedule(log)
def geometry(path):
    d=json.loads((path/"ffprobe.json").read_text())
    return [(s.get("codec_name"),s.get("width"),s.get("height"),s.get("nb_read_frames"),s.get("avg_frame_rate")) for s in d["streams"]]
if geometry(a) != geometry(b):
    raise ValueError("decoded stream geometry differs")
out = {}
for i, (kind, init, raw, x) in enumerate([
        ("video", "step0_denoise_input_latents", "model_raw", "latent"),
        ("audio", "step0_denoise_input_audio", "audio_raw", "audio")]):
    old, h1 = r117.load_tap(a, init)
    latent, h2 = r117.load_tap(b, init, len(old))
    if h1 != h2:
        raise ValueError(f"{kind}: initial arrays differ")
    p0, _ = r117.load_tap(a, f"s0_{raw}_f32", len(old))
    steps = []
    for s in range(6):
        pred, _ = r117.load_tap(b, f"s{s}_{raw}_f32", len(old))
        updated, _ = r117.load_tap(b, f"s{s}_{x}_after_euler_f32", len(old))
        delta = r117.f32(ladders[i][s] - ladders[i][s+1])
        oracle = [r117.f32(y+r117.f32(delta*v)) for y,v in zip(latent,pred)]
        err = [w-z for w,z in zip(updated,oracle)]
        if max(map(abs,err)) > 2e-6 or r117.rms(err) > 3e-7:
            raise ValueError(f"{kind} step {s}: Euler arithmetic differs")
        steps.append({"checked_elements":len(err),"max_error":max(map(abs,err)),
                      "rms_error":r117.rms(err),"state_rms":r117.rms(updated)})
        if not s:
            first_rms = r117.rms([m-n for m,n in zip(p0,pred)])
            first_exact = sum(m == n for m,n in zip(p0,pred))
            head_relative = first_rms / r117.rms(p0)
        latent = updated
    final, _ = r117.load_tap(a, f"s5_{x}_after_renoise_f32", len(old))
    diff = r117.rms([y-z for y,z in zip(latent,final)])
    out[kind]={"initial_sha256":h1,"step0_head_identical_elements":first_exact,
               "step0_head_rms_difference":first_rms,"step0_head_relative_rms_difference":head_relative,
               "step0_control_gate_pass":first_rms <= 1e-6,"euler":steps,
               "final_rms_difference_between_solvers":diff}
src="e1_text_source_191x5120_bf16.raw"
out["pre_dit_text_exact"]=(a/"taps"/src).read_bytes() == (b/"taps"/src).read_bytes()
out["causal_sampler_comparison_pass"]=out["pre_dit_text_exact"] and all(out[k]["step0_control_gate_pass"] for k in ("video","audio"))
print(json.dumps(out,indent=2))
