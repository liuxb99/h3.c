#!/usr/bin/env python3
"""h3-unified R06: per-tensor inventory table for the TE GGUF ladder.

Cross-checks the 14-shard safetensors index (HF names, shapes, dtypes) against
the GGUF tensor metadata of f16 / q5_k_m / q4_k_m tiers. Header-only reads —
no tensor data touched. Exit 0 iff every HF text tensor maps 1:1 into every
tier with shape-consistent (dims-reversed) metadata and no extra GGUF tensor.

Usage: te_gguf_tensor_table.py --te-dir DIR --orig-dir SRC --out-md OUT.md [--out-csv OUT.csv]
"""
import argparse, os, struct, json, sys, importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('v', os.path.join(HERE, 'te_gguf_validate.py'))
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)

TYPES = {0: 'f32', 1: 'f16', 8: 'q8_0', 12: 'q4_k', 13: 'q5_k', 14: 'q6_k', 30: 'bf16'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--te-dir', required=True)
    ap.add_argument('--orig-dir', required=True)
    ap.add_argument('--out-md', required=True)
    ap.add_argument('--out-csv', default=None)
    args = ap.parse_args()

    weight_map, headers = V.st_load_index(args.orig_dir)
    hf = {}
    for n, shard in weight_map.items():
        if n.startswith('model.visual.'):
            continue
        hdr = headers[shard][n]
        hf[n] = (tuple(hdr['shape']), hdr['dtype'])

    tiers = ['f16', 'q5_k_m', 'q4_k_m']
    gmaps = {}
    for t in tiers:
        kvs, tensors, mm, base = V.read_gguf(os.path.join(args.te_dir, 'minimax_h3_te_qwen3vl-%s.gguf' % t))
        gmaps[t] = {x['name']: x for x in tensors}
        mm.close()

    rows, missing, extra, shape_mis = [], [], [], []
    for n in sorted(hf):
        shape, dtype = hf[n]
        g = V.hf_to_gguf(n)
        if g is None or any(g not in gmaps[t] for t in tiers):
            missing.append((n, g))
            continue
        gguf_shape_rev = tuple(reversed(gmaps['f16'][g]['dims']))
        if gguf_shape_rev != shape:
            shape_mis.append((n, shape, gmaps['f16'][g]['dims']))
        row = [n, g, 'x'.join(str(x) for x in shape), dtype]
        row += [TYPES.get(gmaps[t][g]['type'], '?%d' % gmaps[t][g]['type']) for t in tiers]
        rows.append(row)
    for t in tiers:
        names = {V.hf_to_gguf(n) for n in hf}
        for gname in gmaps[t]:
            if gname not in names:
                extra.append((t, gname))

    all_ok = not missing and not extra and not shape_mis
    md = []
    md.append('# TE GGUF ladder — per-tensor inventory table (R06)\n')
    md.append('HF source: `%s` (14 shards, non-visual text tensors only; vision 352 tensors live in mmproj).\n' % args.orig_dir)
    md.append('Tiers compared: %s. GGUF shapes shown as HF order (dims reversed back).\n' % ', '.join(tiers))
    md.append('## Verdict\n')
    md.append('- HF text tensors: **%d**; mapped into all 3 tiers: **%d**; missing: **%d**; extra GGUF tensors: **%d**; shape mismatches: **%d**\n'
              % (len(hf), len(rows), len(missing), len(extra), len(shape_mis)))
    if missing:
        md.append('\nMissing: ' + ', '.join('%s->%s' % m for m in missing[:40]) + '\n')
    if extra:
        md.append('\nExtra: ' + ', '.join('%s/%s' % e for e in extra[:40]) + '\n')
    if shape_mis:
        md.append('\nShape mismatch: ' + '; '.join(map(str, shape_mis[:20])) + '\n')
    md.append('\n## Full table (%d rows)\n' % len(rows))
    md.append('| HF name | GGUF name | shape (HF) | src dtype | f16 | Q5_K_M | Q4_K_M |')
    md.append('|---|---|---|---|---|---|---|')
    for r in rows:
        md.append('| ' + ' | '.join(map(str, r)) + ' |')
    open(args.out_md, 'w').write('\n'.join(md) + '\n')
    if args.out_csv:
        import csv
        with open(args.out_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['hf_name', 'gguf_name', 'hf_shape', 'src_dtype', 'f16', 'q5_k_m', 'q4_k_m'])
            w.writerows(rows)
    print('tensors=%d mapped=%d missing=%d extra=%d shape_mismatch=%d -> %s'
          % (len(hf), len(rows), len(missing), len(extra), len(shape_mis), args.out_md))
    sys.exit(0 if all_ok else 2)

if __name__ == '__main__':
    main()
