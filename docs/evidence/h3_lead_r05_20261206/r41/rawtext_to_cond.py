#!/usr/bin/env python3
"""R41: build an H3C1 v2 .cond from the oracle's raw_text tap (pre-refiner
TE context) so the engine replays the EXACT same conditioning the oracle
consumed. Stdlib only.

Layout (h3_cond_io.c writer):
  magic "H3C1" | ver u32=2 | n_meta u32
  meta: kl u32 (incl NUL) + key + vl u32 (incl NUL) + val
  n_tensors u32
  per tensor: nl u32 (incl NUL) + name | dtype u32 | n_dims u32 |
              dims u64×n | tl u32 (incl NUL) + tap | nbytes u64
  payloads (in tensor order) | tail 0x01 | sha256(payloads) 32B

cond_text_values: dtype 1 (bf16), dims [width=5120, tokens], payload
token-major (N × 5120 row-major) — matches the engine's
h3_gpu_tensor_read_bf16(hidden) order and the oracle's ggml element order.
"""
import hashlib
import struct
import sys

def le32(v): return struct.pack("<I", v)
def le64(v): return struct.pack("<Q", v)

def f32_to_bf16_rne(f):
    # round-to-nearest-even f32 -> bf16 bits
    b = struct.unpack("<I", struct.pack("<f", f))[0]
    lsb = (b >> 16) & 1
    rounded = (b + 0x7FFF + lsb) & 0xFFFF0000
    return rounded >> 16

def main(tapdir, template_cond, out_path, prompt):
    meta = open(f"{tapdir}/manifest.txt").read().splitlines()
    # find the raw_text entry: lines look like "raw_textx5120xN"
    raw_name = dims = None
    for line in meta:
        if line.startswith("mid_step1_raw_text"):
            parts = line.split("x")
            dims = [int(p) for p in parts[-2:]]  # name contains 'x' — dims are last two
            raw_name = line
            break
    if raw_name is None:
        sys.exit("raw_text tap not found in manifest")
    hidden, n_tok = dims[0], dims[1]
    tag = raw_name.rsplit("x", 2)[0]
    fname = f"{tag}_{hidden}_{n_tok}_f32.raw"
    raw = open(f"{tapdir}/{fname}", "rb").read()
    assert len(raw) == hidden * n_tok * 4, (len(raw), hidden, n_tok)
    vals = struct.unpack(f"<{hidden*n_tok}f", raw)
    bf = bytearray()
    for v in vals:
        bf += struct.pack("<H", f32_to_bf16_rne(v))
    print(f"raw_text: hidden={hidden} tokens={n_tok} -> bf16 {len(bf)}B")

    # Copy meta from an engine-dumped template (tokenizer identity etc.),
    # replacing the prompt and annotating the format note.
    src = open(template_cond, "rb").read()
    o = 4
    ver, n_meta = struct.unpack_from("<II", src, o); o += 8
    assert ver == 2
    meta_kv = []
    for _ in range(n_meta):
        (kl,) = struct.unpack_from("<I", src, o); o += 4
        k = src[o:o+kl-1].decode(); o += kl
        (vl,) = struct.unpack_from("<I", src, o); o += 4
        v = src[o:o+vl-1].decode("utf-8","replace"); o += vl
        meta_kv.append((k, v))
    (n_t,) = struct.unpack_from("<I", src, o); o += 4
    tensors = []
    for _ in range(n_t):
        (nl,) = struct.unpack_from("<I", src, o); o += 4
        name = src[o:o+nl-1].decode(); o += nl
        dtype, n_dims = struct.unpack_from("<II", src, o); o += 8
        dims_t = struct.unpack_from(f"<{n_dims}Q", src, o); o += 8*n_dims
        (tl,) = struct.unpack_from("<I", src, o); o += 4
        tap = src[o:o+tl-1].decode(); o += tl
        (nb,) = struct.unpack_from("<Q", src, o); o += 8
        tensors.append((name, dtype, n_dims, dims_t, tap, nb))
    # payload section starts right after the tensor table
    payload_off = o

    # new meta: same keys, prompt swapped, format_note annotated
    out = bytearray()
    out += b"H3C1" + le32(2) + le32(len(meta_kv))
    for k, v in meta_kv:
        if k == "prompt":
            v = prompt
        if k == "format_note":
            v = v + " | R41 exact-match replay: cond_text_values = oracle raw_text (pre-refiner), engine refiner runs once as designed"
        if k == "conditioned":
            v = "0"
        out += le32(len(k)+1) + k.encode() + b"\0"
        out += le32(len(v.encode("utf-8"))+1) + v.encode("utf-8") + b"\0"
    new_tensors = []
    for (name, dtype, n_dims, dims_t, tap, nb) in tensors:
        if name == "cond_text_values":
            new_tensors.append((name, 1, 2, (hidden, n_tok),
                                "oracle.raw_text pre-refiner replay", len(bf)))
        else:
            new_tensors.append((name, dtype, n_dims, dims_t, tap, nb))
    out += le32(len(new_tensors))
    for (name, dtype, n_dims, dims_t, tap, nb) in new_tensors:
        out += le32(len(name)+1) + name.encode() + b"\0"
        out += le32(dtype) + le32(n_dims)
        for d in dims_t: out += le64(d)
        out += le32(len(tap)+1) + tap.encode() + b"\0"
        out += le64(nb)
    # payloads in tensor order: take non-cond payloads from the template
    payload = bytearray()
    sha = hashlib.sha256()
    for (name, dtype, n_dims, dims_t, tap, nb) in new_tensors:
        data = bytes(bf) if name == "cond_text_values" else src[payload_off:payload_off+nb]
        if name != "cond_text_values":
            payload_off += nb
        payload += data
        sha.update(data)
    out += payload
    out += b"\x01" + sha.digest()
    open(out_path, "wb").write(bytes(out))
    print(f"wrote {out_path}: {len(out)}B, tensors={len(new_tensors)}, payload sha={sha.hexdigest()[:16]}…")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4])
