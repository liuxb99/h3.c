#!/usr/bin/env python3
"""Compare bounded, unrotated tensors in an existing packed and two base models."""
import argparse
import array
import csv
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

NAMES = (
    "audio_patch_proj.weight", "video_patch_proj.weight", "blocks.0.norm1.weight",
    "blocks.0.attn.q_norm.weight", "token_refiner.blocks.0.attn.q_norm.weight", "blocks.25.norm1.weight", "blocks.49.norm2.weight",
    "token_refiner.blocks.0.norm1.weight", "final_layer.norm.weight",
)
MAX_BYTES = 4 << 20

def header(f):
    n, = struct.unpack("<Q", f.read(8))
    if n > (16 << 20):
        raise ValueError("unexpected header size")
    return json.loads(f.read(n)), 8 + n

def tensor(path, name, shape):
    with path.open("rb") as f:
        h, base = header(f)
        t = h[name]
        if t["shape"] != shape:
            raise ValueError(f"shape mismatch {name}: {t['shape']} != {shape}")
        start, end = t["data_offsets"]
        dtype = t["dtype"]
        width = {"F32": 4, "F16": 2, "BF16": 2}[dtype]
        if end - start != math.prod(shape) * width or not 0 < end - start <= MAX_BYTES:
            raise ValueError(f"unsafe byte count: {name}")
        f.seek(base + start)
        raw = f.read(end - start)
        if len(raw) != end - start:
            raise ValueError("short tensor")
    if dtype == "F32":
        return array.array("f", raw)
    if dtype == "F16":
        return array.array("f", (row[0] for row in struct.iter_unpack("<e", raw)))
    widened = bytearray(len(raw) * 2)
    widened[2::4], widened[3::4] = raw[::2], raw[1::2]
    return array.array("f", widened)

def metrics(a, b):
    aa = math.fsum(x*x for x in a)
    bb = math.fsum(x*x for x in b)
    dot = math.fsum(x*y for x, y in zip(a,b))
    diff = math.fsum((x-y)**2 for x,y in zip(a,b))
    return {"cos": dot / math.sqrt(aa*bb), "rel_l2": math.sqrt(diff/bb),
            "exact_fraction": sum(x==y for x,y in zip(a,b))/len(a)}

def main():
    p = argparse.ArgumentParser()
    for name in ("dumper", "gguf", "fl-index", "ref"):
        p.add_argument("--"+name, type=Path, required=True)
    a = p.parse_args()
    if sys.byteorder != "little":
        raise RuntimeError("requires little-endian arrays")
    index = json.loads(a.fl_index.read_text())["weight_map"]
    inventory = subprocess.check_output([a.dumper.resolve(), a.gguf, "--list"], text=True)
    packed = {}
    for line in inventory.splitlines():
        if line.startswith("#"):
            continue
        name, dtype, dim, size = (x.strip() for x in line.split("\t"))
        packed[name.removeprefix("model.diffusion_model.")] = (dtype, dim[5:], int(size[6:]))
    selected = [n for n in packed if any(key in n for key in NAMES)]
    if set(selected) != set(NAMES) or sum(packed[n][2] for n in selected) > MAX_BYTES:
        raise RuntimeError("unexpected selected tensor names or total bytes")
    result = {}
    with tempfile.TemporaryDirectory(prefix="h3-lineage-") as tmp:
        subprocess.run([a.dumper.resolve(), a.gguf, "--dump", tmp, *NAMES], check=True,
                       stdout=sys.stderr)
        with (Path(tmp)/"manifest.tsv").open() as handle:
            for fn, full, typ, rows, cols, count in csv.reader(handle, delimiter="\t"):
                name = full.removeprefix("model.diffusion_model.")
                f = Path(tmp)/fn
                raw = f.read_bytes()
                if len(raw) != 4 * int(count) or len(raw) > MAX_BYTES:
                    raise ValueError(name)
                packed_arr = array.array("f", raw)
                shape = list(map(int, reversed(packed[name][1].split("x"))))
                fl = tensor(a.fl_index.parent / index[name], name, shape)
                ref = tensor(a.ref, name, shape)
                result[name] = {"shape": shape, "packed_type": packed[name][0],
                                "packed_f32_sha256": hashlib.sha256(raw).hexdigest(),
                                "packed_vs_fl": metrics(packed_arr, fl),
                                "packed_vs_ref": metrics(packed_arr, ref),
                                "fl_vs_ref": metrics(fl, ref)}
    if set(result) != set(NAMES):
        raise RuntimeError("incomplete sample")
    with a.ref.open("rb") as f:
        ref_header, _ = header(f)
    shape_notes = {}
    for name in ("blocks.0.adaln_proj.linear.weight", "blocks.25.adaln_proj.linear.weight",
                 "blocks.49.adaln_proj.linear.weight", "adaln_t_table"):
        ref = ref_header.get(name, {})
        shape_notes[name] = {"packed": packed.get(name), "ref_dtype": ref.get("dtype"),
                             "ref_shape": ref.get("shape")}
    print(json.dumps({"sample": result, "shape_inventory": shape_notes}, indent=2))
if __name__ == "__main__":
    main()
