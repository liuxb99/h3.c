#!/usr/bin/env python3
"""Independently re-evaluate each native transition, not the DiT itself."""
import argparse
import array
import ctypes as c
import hashlib
import json
import math
from pathlib import Path
import re
import sys

class NativeRng(c.Structure):
    _fields_ = [("state", c.c_uint64), ("increment", c.c_uint64),
                ("spare", c.c_float), ("has_spare", c.c_int)]

def f32(v):
    return c.c_float(v).value

def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("rng_library", type=Path)
    return parser.parse_args()

def load_tap(run, name, count=0):
    files = list((run / "taps").glob(f"{name}_*x1_f32.raw"))
    if len(files) != 1:
        raise ValueError(f"{name}: expected one tap, found {files}")
    raw = files[0].read_bytes()
    values = array.array("f", raw)
    if sys.byteorder != "little":
        values.byteswap()
    if not values or (count and len(values) != count):
        raise ValueError(f"{name}: wrong length {len(values)}, wanted {count}")
    if not all(map(math.isfinite, values)):
        raise ValueError(f"{name}: nonfinite native samples")
    return values, hashlib.sha256(raw).hexdigest()

def rms(x):
    return math.sqrt(sum(a*a for a in x) / len(x))

def read_schedule(log):
    rows = re.findall(r"sigma\[(\d+)\] video=(\S+) audio=(\S+)", log)
    if [int(r[0]) for r in rows] != list(range(7)):
        raise ValueError("expected six model evaluations plus terminal knot")
    ladders = [[f32(float(r[col])) for r in rows] for col in (1, 2)]
    q = (1, .75, .5, .25, .1, .04, 0)
    for ladder, shift in zip(ladders, (12, 3)):
        official = [f32(shift*v / (1 + (shift-1)*v)) for v in q]
        if any(abs(a-b) > 2e-7 for a,b in zip(ladder, official)):
            raise ValueError(f"schedule differs from selected recipe: {ladder} {official}")
    return ladders

def main():
    args = parse()
    log = (args.run / "engine.log").read_text()
    if "[h3-pika-clean-velocity]" not in log:
        raise ValueError("run is not marked as clean-minus-noise head")
    unique = re.findall(r"joint_seed=(\d+) renoise_seed=(\d+)", log)
    if len(unique) != 1:
        raise ValueError("expected exactly one logged joint and re-noise seed")
    initial_seed, step_seed = map(int, unique[0])
    if step_seed != initial_seed + 1:
        raise ValueError("unexpected re-noise seed")
    schedule = read_schedule(log)
    lib = c.CDLL(str(args.rng_library.resolve()))
    lib.h3_rng_seed.argtypes = [c.POINTER(NativeRng), c.c_uint64]
    lib.h3_rng_seed.restype = None
    lib.h3_rng_fill_normal.argtypes = [c.POINTER(NativeRng), c.POINTER(c.c_float), c.c_size_t]
    lib.h3_rng_fill_normal.restype = None
    rng = NativeRng()
    def normals(count):
        data = (c.c_float * count)()
        lib.h3_rng_fill_normal(c.byref(rng), data, count)
        return data
    hashes = {}
    def read(name, count=0):
        values, hashes[name] = load_tap(args.run, name, count)
        return values
    current = [read("step0_denoise_input_latents"), read("step0_denoise_input_audio")]
    lib.h3_rng_seed(c.byref(rng), initial_seed)
    for x in current:
        if any(a != b for a,b in zip(x, normals(len(x)))):
            raise ValueError("native initial seed/modality order mismatch")
    lib.h3_rng_seed(c.byref(rng), step_seed)
    out = []
    for i in range(6):
        row = {"step": i}
        for j, modality in enumerate(("video", "audio")):
            x = current[j]
            raw = read(f"s{i}_{'model' if not j else 'audio'}_raw_f32", len(x))
            actual = read(f"s{i}_{'latent' if not j else 'audio'}_after_renoise_f32", len(x))
            a, b = schedule[j][i:i+2]
            clean = [f32(s + f32(a*v)) for s,v in zip(x,raw)]
            if b:
                clean_scale = f32(1-b)
                sample = [f32(f32(clean_scale*k) + f32(b*n))
                          for k,n in zip(clean,normals(len(x)))]
            else:
                sample = clean
            diff = [y-p for y,p in zip(actual,sample)]
            # h3_host can legally contract multiply-adds; compare within FP32 rounding.
            err = rms(diff)
            if err > 3e-7 or max(map(abs,diff)) > 2e-6:
                raise ValueError(f"{i} {modality}: trajectory differs, RMS {err}")
            row[modality] = {"elements":len(x), "input_rms":rms(x), "head_rms":rms(raw),
                "clean_rms":rms(clean), "output_rms":rms(actual), "rms_error":err,
                "max_abs_error":max(map(abs,diff))}
            current[j] = actual
        out.append(row)
    if read("video_latent_final_f32",len(current[0])) != current[0]:
        raise ValueError("final video latent is not the terminal transition")
    print(json.dumps({"initial_noise_exact":True,"trajectory":out,"native_sigmas":schedule,
        "initial_seed":initial_seed,"step_seed":step_seed,"raw_tap_sha256":hashes,
        "scope":"native RNG, independent recurrence; no claim of Torch RNG or model parity"},indent=2))

if __name__ == "__main__":
    main()
