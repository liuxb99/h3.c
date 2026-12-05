#!/usr/bin/env python3
"""R07c-2 verifier: check the oracle2 rerun.

1) Every step-level file present in the r07c oracle dump must be bit-identical
   (sha256) in the oracle2 dump -> proves the DiT mid-step tap instrumentation
   is non-perturbing.
2) List the new mid_step* tap files with sizes.
3) Emit manifest.txt in the oracle2 dir (same tag+xdims format as r07c dir).
Exit 0 iff all step-level hashes match AND all 8 expected mid taps exist.
"""
import hashlib
import json
import os
import struct
import sys

OLD = "/Volumes/SSD2T/tmp/h3_r07c_oracle"
NEW = "/Volumes/SSD2T/tmp/h3_r07c_oracle2"

EXPECTED_MID = [
    "patchify_video_rows", "video_embeds", "refined_text",
    "block0_attn_out", "block0_out", "block_last_out", "final_norm_out",
]

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    step_files = sorted(f for f in os.listdir(OLD) if f.endswith(".raw"))
    step_cmp = {}
    all_match = True
    for name in step_files:
        op, np_ = os.path.join(OLD, name), os.path.join(NEW, name)
        if not os.path.exists(np_):
            step_cmp[name] = {"old": sha(op)[:16], "new": "MISSING"}
            all_match = False
            continue
        a, b = sha(op), sha(np_)
        step_cmp[name] = {"old": a, "new": b, "match": a == b}
        if a != b:
            all_match = False

    mids = {}
    missing_mid = []
    for step in (1, 2):
        for tag in EXPECTED_MID:
            hits = [f for f in os.listdir(NEW)
                    if f.startswith(f"mid_step{step}_{tag}_") and f.endswith("_f32.raw")]
            if hits:
                for f in hits:
                    mids[f] = os.path.getsize(os.path.join(NEW, f))
            else:
                missing_mid.append(f"mid_step{step}_{tag}")

    # manifest: same format as r07c (tag + xdims per dim), step-level first (reuse old
    # manifest lines), then mid taps derived from filenames.
    man_lines = []
    old_man = os.path.join(OLD, "manifest.txt")
    if os.path.exists(old_man):
        for line in open(old_man):
            tag = line.split("x")[0].strip()
            if os.path.exists(os.path.join(NEW, next((f for f in os.listdir(NEW)
                    if f.startswith(tag + "_") and f.endswith("_f32.raw")), tag))):
                man_lines.append(line.rstrip("\n"))
    for f in sorted(mids):
        core = f[:-len("_f32.raw")]
        tag = core.rsplit("_", core.count("_") - core[:core.rfind("_")].count("_") - 1)  # not used
        parts = core.split("_")
        # dims are the trailing all-digit fields
        dims = []
        i = len(parts) - 1
        while i > 0 and parts[i].isdigit():
            dims.insert(0, parts[i]); i -= 1
        tag = "_".join(parts[:i + 1])
        man_lines.append(f"{tag}x" + "x".join(dims))
    with open(os.path.join(NEW, "manifest.txt"), "w") as f:
        f.write("\n".join(man_lines) + "\n")

    # scalars.csv sanity
    scalars = open(os.path.join(NEW, "scalars.csv")).read().strip().splitlines() if os.path.exists(os.path.join(NEW, "scalars.csv")) else []

    result = {
        "step_level_bit_identical": all_match,
        "step_level_compare": step_cmp,
        "mid_tap_files": mids,
        "missing_mid_taps": missing_mid,
        "scalars_lines": scalars,
    }
    print(json.dumps(result, indent=1))
    ok = all_match and not missing_mid
    sys.exit(0 if ok else 1)

main()
