#!/usr/bin/env python3
"""R51: fold a Pika H3 Flex LoRA into the pruned IQ1_S GGUF.

Pipeline per folded target (208 = 50 DiT blocks x 4 + token_refiner 2 x 4):
  1. dequant the base tensor with the repo's bit-exact C golden
     (tools/h3_gguf_dump --dump <dir> <exact-name>) -> f32 raw
  2. delta = B @ A  (LoRA bf16 safetensors, read via numpy-free struct path)
  3. folded = base + delta * strength; emit as F16 into the new GGUF
Untouched tensors: raw byte copy from the original file.
Output: a new GGUF v3 (n_kv preserved — the pruned file has n_kv=0),
mixed types (F16 for the 208 targets, original type for the rest).

Memory: one target at a time (peak ~1.5GB); disk: ~40GB output.
"""
import json, struct, subprocess, sys, os, shutil, tempfile

GGUF_IN  = "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S.gguf"
LORA     = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/SSD2T/models/Pika h3 flex加速模型/models/loar/pika_h3_flex_fl2va_v1_bf16.safetensors"
STRENGTH = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
GGUF_OUT = sys.argv[3] if len(sys.argv) > 3 else "/Volumes/SSD2T/models/MiniMax-H3-gguf/minimax_h3_fl2va_pruned-IQ1_S_pikaflex_f16.gguf"
DUMPER   = "/Users/cyliu99/AI/wt-h3c-lead/h3_gguf_dump"
import os as _os
TMPDIR   = _os.environ.get("FOLD_TMPDIR") or tempfile.mkdtemp(prefix="h3r51_fold_")

GGUF_MAGIC = b"GGUF"
GGUF_F16 = 1

def parse_gguf(path):
    f = open(path, "rb")
    magic = f.read(4)
    assert magic == GGUF_MAGIC
    (version,) = struct.unpack("<I", f.read(4))
    assert version == 3, version
    (n_tensors,) = struct.unpack("<Q", f.read(8))
    (n_kv,) = struct.unpack("<Q", f.read(8))
    kv_blob = b""
    # parse and re-emit kv entries verbatim
    kv_end_pos = f.tell()
    # We keep n_kv as-is (0 for the pruned file): skip parsing if zero
    assert n_kv == 0, f"unexpected KV count {n_kv}; handle metadata before proceeding"
    tensors = []
    for _ in range(n_tensors):
        (nl,) = struct.unpack("<Q", f.read(8))
        name = f.read(nl).decode()
        (nd,) = struct.unpack("<I", f.read(4))
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        (ttype,) = struct.unpack("<I", f.read(4))
        (off,) = struct.unpack("<Q", f.read(8))
        tensors.append({"name": name, "n_dims": nd, "dims": dims,
                        "type": ttype, "offset": off})
    data_start = f.tell()
    # R51 fix: the original file pads its data section to 32-byte
    #    alignment (verified: header ends 45482, data starts 45504).
    #    Without this the raw-copy reads shift 22 bytes and every
    #    untouched tensor lands on neighbor bytes = garbage (folded norm1
    #    vs base cos 0.0086 with the bug, 1.0000 after).
    data_start = (data_start + 31) & ~31
    for t in tensors:
        t["abs_offset"] = data_start + t["offset"]
    f.close()
    return tensors, data_start

def read_lora(path):
    f = open(path, "rb")
    (n,) = struct.unpack("<Q", f.read(8))
    hdr = json.loads(f.read(n))
    entries = {}
    for k, v in hdr.items():
        if k == "__metadata__":
            continue
        entries[k] = (v["dtype"], v["shape"], v["data_offsets"][0], v["data_offsets"][1])
    f.seek(8 + n)
    base = f.tell()
    data = {}
    for k, (dtype, shape, s, e) in entries.items():
        f.seek(base + s)
        raw = f.read(e - s)
        data[k] = (dtype, shape, raw)
    f.close()
    return data

def bf16_raw_to_f32(raw):
    u16 = struct.unpack(f"<{len(raw)//2}H", raw)
    out = []
    for h in u16:
        out.append(struct.unpack("<f", struct.pack("<I", h << 16))[0])
    return out

def f32_to_f16_bytes(vals):
    import array
    a = array.array("f", vals)
    return a.tobytes()  # f32; converted below

def main():
    tensors, data_start = parse_gguf(GGUF_IN)
    by_name = {t["name"]: t for t in tensors}
    lora = read_lora(LORA)

    # map LoRA target -> base GGUF tensor
    pairs = {}
    for k, (dtype, shape, raw) in lora.items():
        if not k.endswith(".lora_A.weight") and not k.endswith(".lora_B.weight"):
            continue
        tgt = k[: -len(".lora_A.weight")] if k.endswith(".lora_A.weight") else k[: -len(".lora_B.weight")]
        pairs.setdefault(tgt, {})["A" if k.endswith(".lora_A.weight") else "B"] = (shape, raw)

    print(f"LoRA targets: {len(pairs)}")
    # verify all targets exist in the GGUF under model.diffusion_model.<name>
    fold_targets = []
    for tgt in sorted(pairs):
        gname = "model." + tgt + ".weight"
        if gname not in by_name:
            print(f"  MISSING in GGUF: {gname}")
            continue
        fold_targets.append((tgt, gname))

    print(f"folding {len(fold_targets)} tensors with strength {STRENGTH}")

    out = open(GGUF_OUT, "wb")
    # header: magic, version 3, n_tensors, n_kv=0
    out.write(GGUF_MAGIC)
    out.write(struct.pack("<I", 3))
    out.write(struct.pack("<Q", len(tensors)))
    out.write(struct.pack("<Q", 0))

    # compute new offsets: stream data in the original tensor order
    ALIGN = 32
    data_cursor = 0
    new_infos = []
    for t in tensors:
        folded = t["name"] in {g for _, g in fold_targets}
        n_elems = 1
        for d in t["dims"]:
            n_elems *= d
        new_type = GGUF_F16 if folded else t["type"]
        nbytes = (n_elems * 2) if folded else gguf_type_size(t["type"], t["dims"])
        off = data_cursor
        new_infos.append((t, new_type, nbytes, off))
        data_cursor += (nbytes + ALIGN - 1) // ALIGN * ALIGN

    # emit tensor table
    for (t, new_type, nbytes, off) in new_infos:
        nb = t["name"].encode()
        out.write(struct.pack("<Q", len(nb) + 1))
        out.write(nb + b"\0")
        out.write(struct.pack("<I", t["n_dims"]))
        for d in t["dims"]:
            out.write(struct.pack("<Q", d))
        out.write(struct.pack("<I", new_type))
        out.write(struct.pack("<Q", off))

    # pad header end to alignment
    hdr_end = out.tell()
    pad = (ALIGN - hdr_end % ALIGN) % ALIGN
    out.write(b"\0" * pad)
    print(f"header done ({hdr_end}B + {pad} pad); data section follows")

    src = open(GGUF_IN, "rb")
    folded_set = {g for _, g in fold_targets}
    done = 0
    import numpy as np
    for (t, new_type, nbytes, off) in new_infos:
        cur = out.tell()
        target_pos = hdr_end + pad + off
        assert cur <= target_pos, (cur, target_pos)
        if cur < target_pos:
            out.write(b"\0" * (target_pos - cur))
        if t["name"] in folded_set:
            tgt = t["name"][len("model.diffusion_model."):]
            lora_key = "diffusion_model." + tgt[: -len(".weight")]
            # 1) dequant base via C golden
            stripped = t["name"][len("model.diffusion_model."):]
            subprocess.run([DUMPER, GGUF_IN, "--dump", TMPDIR, stripped],
                           check=True, capture_output=True)
            import os as _os2
            dump_path = f"{TMPDIR}/{stripped.replace('.', '_')}.f32.raw"
            base_f32 = np.fromfile(dump_path, dtype=np.float32)
            _os2.remove(dump_path)  # stream: free the f32 dump immediately
            A_shape, A_raw = pairs[lora_key]["A"]
            B_shape, B_raw = pairs[lora_key]["B"]
            A = bf16_np(A_raw).reshape(A_shape)
            B = bf16_np(B_raw).reshape(B_shape)
            delta = (B @ A) * STRENGTH
            # R51 convrot un-rotation, env-gated (FOLD_UNROTATE, default ON):
            # vendor LoRAs ship alongside convrot int8 checkpoints whose
            # stored weights are W_rot = W @ H_eff^T (H_eff = kron^4(h4)/16,
            # ComfyX walsh, per 256-column groups). For a GGUF dequantized
            # in the PLAIN basis, a convrot-space delta must be un-rotated:
            # delta_true = delta_stored @ H_eff. Set FOLD_UNROTATE=0 to fold
            # a LoRA that was trained in the plain basis.
            import os as _os
            if _os.environ.get("FOLD_UNROTATE", "1") != "0":
                delta = unrotate_convrot(delta)
            folded_vals = (base_f32.reshape(delta.shape) + delta).astype(np.float32)
            f16 = folded_vals.astype(np.float16)
            out.write(f16.tobytes())
            done += 1
            if done % 10 == 0:
                print(f"  folded {done}/{len(folded_set)}: {tgt}")
        else:
            # raw copy from original
            src.seek(t["abs_offset"])
            remaining = gguf_type_size(t["type"], t["dims"])
            while remaining > 0:
                chunk = src.read(min(1 << 24, remaining))
                out.write(chunk)
                remaining -= len(chunk)
    out.close()
    src.close()
    print(f"WROTE {GGUF_OUT} ({os.path.getsize(GGUF_OUT)/1e9:.1f}GB), folded {done}")

def h4_matrix():
    import numpy as np
    m = np.ones((4,4))
    for a in range(4):
        for b in range(4):
            if (a ^ b) == 3:
                m[a][b] = -1
    return m

_H_EFF = None
def hadamard_eff():
    global _H_EFF
    import numpy as np
    if _H_EFF is None:
        h = h4_matrix()
        H = h
        for _ in range(3):
            H = np.kron(H, h)
        _H_EFF = H / 16.0
    return _H_EFF

def unrotate_convrot(delta):
    """delta_stored [out, in] -> delta_true [out, in], per 256-col group."""
    import numpy as np
    out, inn = delta.shape
    assert inn % 256 == 0, inn
    H = hadamard_eff()
    d = delta.reshape(out, inn // 256, 256)
    # delta_stored = delta_true @ H^T  =>  delta_true = delta_stored @ H
    d2 = np.einsum("ogk,kl->ogl", d, H)
    return d2.reshape(out, inn)

def safe_name(name):
    return name.replace(".", "_")

def bf16_np(raw):
    import numpy as np
    u = np.frombuffer(raw, dtype=np.uint16)
    return (u.astype(np.uint32) << 16).view(np.float32).astype(np.float64)

def gguf_type_size(ttype, dims):
    # bytes of the STORED data for the original type
    n = 1
    for d in dims:
        n *= d
    if ttype == 0:  # F32
        return n * 4
    if ttype == 1:  # F16
        return n * 2
    if ttype == 2:  # Q4_0
        return n // 32 * 18
    if ttype == 3:  # Q4_1
        return n // 32 * 22
    if ttype == 6:  # Q5_0
        return n // 32 * 22
    if ttype == 7:  # Q5_1
        return n // 32 * 24
    if ttype == 8:  # Q8_0
        return n // 32 * 34
    if ttype == 14:  # BF16 in some forks; but v3 bf16 = 30?
        return n * 2
    if ttype == 30:  # BF16
        return n * 2
    if ttype == 19:  # IQ1_S
        return n // 256 * 34
    raise SystemExit(f"unsupported stored type {ttype} for raw copy")

if __name__ == "__main__":
    main()
