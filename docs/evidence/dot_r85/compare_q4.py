#!/usr/bin/env python3
"""Read only selected local Q4_K rows; do not perform alternate inference."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

spec = importlib.util.spec_from_file_location(
    "audit", Path(__file__).resolve().parents[1] / "dot_r80" / "audit.py")
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
ref = audit.ref


class Q4Rows:
    def __init__(self, path):
        self.file = path.open("rb")
        self.bytes = 0
        self.hash = hashlib.sha256()
        g = self.file

        def rd(fmt):
            fmt = "<" + fmt
            return struct.unpack(fmt, g.read(struct.calcsize(fmt)))

        magic, ver, nt, nk = rd("4sIQQ")
        if magic != b"GGUF" or ver != 3 or nk != 0 or not 0 < nt < 2000:
            raise ValueError("expected local GGUF v3 with no KV metadata")
        self.tensors = {}
        for _ in range(nt):
            n, = rd("Q")
            if not 0 < n < 4096:
                raise ValueError("bad tensor name length")
            name = g.read(n).decode()
            nd, = rd("I")
            if not 1 <= nd <= 4 or name in self.tensors:
                raise ValueError(f"invalid tensor: {name}")
            dims = rd("Q" * nd)
            typ, start = rd("IQ")
            self.tensors[name] = dims, typ, start
        self.start = (g.tell() + 31) & ~31

    def row(self, key, row, width):
        dims, typ, off = self.tensors[key]
        if typ != 12 or len(dims) != 2 or dims[0] != width:
            raise ValueError(f"{key}: unsupported GGUF type or shape: {typ}, {dims}")
        if not 0 <= row < dims[1] or width % 256:
            raise ValueError("invalid Q4_K row")
        size = width // 256 * 144
        self.file.seek(self.start + off + size * row)
        raw = self.file.read(size)
        if len(raw) != size:
            raise ValueError("truncated Q4_K")
        self.bytes += size
        self.hash.update(raw)
        out = []
        for off in range(0, size, 144):
            d, dm = struct.unpack_from("<ee", raw, off)
            scales = raw[off + 4 : off + 16]
            qs = raw[off + 16 : off + 144]
            for j in range(8):
                if j < 4:
                    sc, mi = scales[j] & 63, scales[j + 4] & 63
                else:
                    sc = (scales[j + 4] & 15) | ((scales[j - 4] >> 6) << 4)
                    mi = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4)
                vals = qs[(j // 2) * 32 : (j // 2 + 1) * 32]
                out.extend(d * sc * ((v >> 4) if j % 2 else (v & 15)) - dm * mi
                           for v in vals)
        return out


def main():
    parser = argparse.ArgumentParser()
    for arg in ("taps", "q4", "dense_index", "lora"):
        parser.add_argument(arg, type=Path)
    a = parser.parse_args()
    q4 = Q4Rows(a.q4)
    ad = ref.Safetensor(a.lora)
    index = json.loads(a.dense_index.read_text())["weight_map"]
    res = {}
    src_bytes = 0
    for b in (0, 25, 49):
        for kind, stage in enumerate(audit.STAGES):
            key = f"blocks.{b}.{stage}.weight"
            dims = q4.tensors[key][0]
            w, h = dims
            groups = 1 if kind else 3
            ids = [g*(h//groups) + j*((h//groups)-1)//15
                   for g in range(groups) for j in range(16)]
            r, digest = audit.live_rows(a.taps / f"b{b}_k{kind}.rows", ids)
            dense = ref.Safetensor(a.dense_index.parent / index[key])
            orig = [dense.row(key, audit.original_index(kind, i)) for i in ids]
            src_bytes += dense.n
            dense.f.close()
            compact = [q4.row(key, i, w) for i in ids]
            layout = "identity"
            cal = {}
            if kind == 0:
                candidate = [q4.row(key, audit.original_index(kind, i), w) for i in ids]
                use_cal = range(0, len(ids), 2)
                for name, rows in (("plain_thirds", compact), ("per_head_triplets", candidate)):
                    cal[name] = ref.compare(
                        [x for i in use_cal for x in rows[i]],
                        [x for i in use_cal for x in orig[i]])["rel_l2"]
                chosen = sorted(cal, key=cal.get)
                if cal[chosen[0]] > .30 or cal[chosen[1]] - cal[chosen[0]] < .15:
                    raise ValueError(f"ambiguous QKV order at block {b}: {cal}")
                layout = chosen[0]
                compact = compact if layout == "plain_thirds" else candidate
            held = list(range(1, len(ids), 2)) if kind == 0 else list(range(len(ids)))
            ka, kb = (f"diffusion_model.{key[:-7]}.lora_{s}.weight" for s in "AB")
            A = [ad.row(ka, i) for i in range(ad.header[ka]["shape"][0])]
            B = [ad.row(kb, ids[i]) for i in held]
            base_orig, base_q4, base_iq, post_orig, post_q4, post_iq = ([] for _ in range(6))
            for _, x, iq, result in r:
                qo = [ref.dot(x, orig[i]) for i in held]
                qq = [ref.dot(x, compact[i]) for i in held]
                z = [ref.dot(x, y) for y in A]
                delta = [ref.dot(z, y) for y in B]
                base_orig.extend(qo)
                base_q4.extend(qq)
                base_iq.extend(iq[i] for i in held)
                post_orig.extend(ref.rounding(v + d) for v, d in zip(qo, delta))
                post_q4.extend(ref.rounding(v + d) for v, d in zip(qq, delta))
                post_iq.extend(result[i] for i in held)
            res[key] = dict(
                q4_row_layout=layout, layout_calibration_relative_l2=cal,
                evaluated_channels=len(held), live_tap_sha256=digest,
                iq1_s_vs_original=ref.compare(base_iq, base_orig),
                q4_k_vs_original=ref.compare(base_q4, base_orig),
                iq1_s_plus_adapter_vs_original=ref.compare(post_iq, post_orig),
                q4_k_plus_adapter_vs_original=ref.compare(post_q4, post_orig))
    ad.f.close()
    q4.file.close()
    print(json.dumps(dict(samples=res, q4_payload_bytes=q4.bytes,
                          q4_requested_row_bytes_sha256=q4.hash.hexdigest(),
                          unquantized_payload_bytes=src_bytes, adapter_payload_bytes=ad.n,
                          alternate_inference_executed=False), indent=2))


if __name__ == "__main__":
    main()
