#!/usr/bin/env python3
"""R17 evidence tool: compare two H3C1 .cond files.

Stdlib only (struct + hashlib; no numpy).  Reports:
  * container integrity: payload SHA256 recomputed + trailer equality
  * identity fields: te_model_sha256 / tokenizer_sha256 / prompt equality
  * per matching tensor: cosine similarity + max abs error (bf16/f32)
Exit 0 iff all SHAs equal AND every tensor max-abs-err == 0 (bit-identical);
exit 3 for near-equal (cosine >= threshold); exit 4 otherwise; 2 on format
errors.  Usage: cond_diff.py A.cond B.cond [--cos-threshold 0.999]
"""
import hashlib
import math
import struct
import sys

MAGIC = b"H3C1"
DTYPES = {1: ("bf16", 2), 2: ("f32", 4), 3: ("u8", 1), 4: ("u32", 4)}


def load(path):
    b = open(path, "rb").read()
    if len(b) < 44 or b[:4] != MAGIC:
        raise ValueError(f"{path}: bad magic")
    o = 4
    ver, n_meta = struct.unpack_from("<II", b, o); o += 8
    if ver != 2:
        raise ValueError(f"{path}: unsupported version {ver}")
    meta = {}
    for _ in range(n_meta):
        (kl,) = struct.unpack_from("<I", b, o); o += 4
        k = b[o:o+kl-1]; o += kl
        (vl,) = struct.unpack_from("<I", b, o); o += 4
        v = b[o:o+vl-1]; o += vl
        meta[k.decode()] = v.decode("utf-8", "replace")
    (n_t,) = struct.unpack_from("<I", b, o); o += 4
    tensors = {}
    for _ in range(n_t):
        (nl,) = struct.unpack_from("<I", b, o); o += 4
        name = b[o:o+nl-1].decode(); o += nl
        dt, nd = struct.unpack_from("<II", b, o); o += 8
        dims = struct.unpack_from("<%dQ" % nd, b, o); o += 8*nd
        (tl,) = struct.unpack_from("<I", b, o); o += 4
        tap = b[o:o+tl-1].decode(); o += tl
        (nb,) = struct.unpack_from("<Q", b, o); o += 8
        tensors[name] = dict(dtype=dt, dims=dims, tap=tap, nb=nb)
    payload_start = o
    total_nb = sum(t["nb"] for t in tensors.values())
    payload = b[payload_start:payload_start+total_nb]
    tail = b[payload_start+total_nb:]
    if len(tail) != 33 or tail[0] != 1:
        raise ValueError(f"{path}: bad trailer")
    sha = hashlib.sha256(payload).hexdigest()
    stored = tail[1:].hex()
    cur = 0
    for t in tensors.values():
        t["bytes"] = payload[cur:cur+t["nb"]]
        cur += t["nb"]
    return dict(path=path, meta=meta, tensors=tensors, payload_sha=sha,
                trailer_sha=stored)


def elems(t):
    kind, esz = DTYPES[t["dtype"]]
    nb = t["nb"]
    if kind == "bf16":
        return [struct.unpack("<f", bytes((0, 0, b1, b2)))[0]
                for b2, b1 in ((u >> 8, u & 0xff) for (u,) in
                               struct.iter_unpack("<H", t["bytes"][:nb]))]
    if kind == "f32":
        return list(struct.unpack_from("<%df" % (nb // 4), t["bytes"], 0))
    return list(t["bytes"])


def compare(a, b, cos_thr):
    ok_bits = True
    rows = []
    names = sorted(set(a["tensors"]) | set(b["tensors"]))
    for n in names:
        if n not in a["tensors"] or n not in b["tensors"]:
            rows.append((n, "MISSING", float("nan"), float("nan")))
            ok_bits = False
            continue
        ta, tb = a["tensors"][n], b["tensors"][n]
        if ta["dtype"] != tb["dtype"] or ta["dims"] != tb["dims"]:
            rows.append((n, "SHAPE/DTYPE DIFF", float("nan"), float("nan")))
            ok_bits = False
            continue
        va, vb = elems(ta), elems(tb)
        dot = sum(x*y for x, y in zip(va, vb))
        na = math.sqrt(sum(x*x for x in va)) or 1e-30
        nb_ = math.sqrt(sum(x*x for x in vb)) or 1e-30
        cos = dot/(na*nb_)
        maxerr = max((abs(x-y) for x, y in zip(va, vb)), default=0.0)
        ident = ta["bytes"] == tb["bytes"]
        rows.append((n, "identical" if ident else "differs", cos, maxerr))
        ok_bits = ok_bits and ident
    for r in rows:
        print(f"  {r[0]:<20} {r[1]:<14} cos={r[2]:.8f} maxabs={r[3]:.3e}")
    for key in ("te_model_sha256", "tokenizer_sha256", "tokenizer_id"):
        same = a["meta"].get(key) == b["meta"].get(key)
        print(f"  meta {key}: {'equal' if same else 'DIFF'}")
        ok_bits = ok_bits and (same or key == "tokenizer_id")
    same_prompt = a["meta"].get("prompt") == b["meta"].get("prompt")
    print(f"  meta prompt: {'equal' if same_prompt else 'DIFF'}")
    sha_eq = (a["payload_sha"] == b["payload_sha"] ==
              a["trailer_sha"] == b["trailer_sha"])
    print(f"  payload sha A={a['payload_sha']}")
    print(f"  payload sha B={b['payload_sha']} trailer-verified={sha_eq}")
    if not sha_eq:
        print("  VERDICT: integrity check FAILED in at least one file")
        return 2
    if ok_bits:
        print("  VERDICT: BIT-IDENTICAL")
        return 0
    if all(r[2] >= cos_thr for r in rows if isinstance(r[2], float)
           and not math.isnan(r[2])):
        print(f"  VERDICT: NEAR-EQUAL (all cosine >= {cos_thr})")
        return 3
    print("  VERDICT: DIFFERENT")
    return 4


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    thr = 0.999
    for a in sys.argv[1:]:
        if a.startswith("--cos-threshold"):
            thr = float(a.split("=", 1)[1])
    if len(args) != 2:
        print(__doc__); sys.exit(1)
    try:
        a, b = load(args[0]), load(args[1])
    except ValueError as e:
        print(f"FORMAT ERROR: {e}"); sys.exit(2)
    sys.exit(compare(a, b, thr))


if __name__ == "__main__":
    main()
