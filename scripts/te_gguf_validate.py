#!/usr/bin/env python3
"""te_gguf_validate.py — h3-unified R06 clean-room TE GGUF ladder validator.

Checks a llama.cpp-produced TE-side GGUF (arch qwen3vl) against the original
MiniMax-H3 text-encoder safetensors WITHOUT running any big model:

  1. tensor inventory: mapped HF index names/shapes == GGUF tensor names/shape
     (dims reversed per ggml convention), plus ggml type histogram;
  2. numerical dequant audit: clean-room (stdlib struct + numpy) ports of
     dequantize_row_q4_K / q5_K / q8_0 per ggml-common.h (llama.cpp b13005):
     per sampled tensor vs original bf16 values -> cosine, max|err|, RMS;
     FAIL if cosine < 0.995 or max|err| > 2.5% * RMS(original);
  3. tokenizer metadata audit: vocab size, merges count, byte-level flags,
     GGUF token array identity vs vocab.json.

Usage:
  te_gguf_validate.py --gguf FILE --orig-dir DIR --tier NAME [--rows-headtail N]
                      [--layers a,b,c,...] [--report FILE.json]
Exit 0 = all sampled tensors pass; 1 = any FAIL; 2 = inventory mismatch.
"""
import argparse, json, mmap, os, struct, sys

try:
    import numpy as np
except ImportError:
    sys.exit("numpy required")

# ---------------------------------------------------------------- GGUF reader
KV_T = {0: 'u8', 1: 'i8', 2: 'u16', 3: 'i16', 4: 'u32', 5: 'i32',
        6: 'f32', 7: 'bool', 8: 'string', 9: 'array', 10: 'u64',
        11: 'i64', 12: 'f64'}
TYPE_SIZE = {0: 4, 1: 2, 30: 2}  # plain types: f32 f16 bf16

def rd_str(f):
    n = struct.unpack('<Q', f.read(8))[0]
    return f.read(n).decode('utf-8')

def rd_val(f, t):
    if t == 0: return struct.unpack('<B', f.read(1))[0]
    if t == 1: return struct.unpack('<b', f.read(1))[0]
    if t == 2: return struct.unpack('<H', f.read(2))[0]
    if t == 3: return struct.unpack('<h', f.read(2))[0]
    if t == 4: return struct.unpack('<I', f.read(4))[0]
    if t == 5: return struct.unpack('<i', f.read(4))[0]
    if t == 6: return struct.unpack('<f', f.read(4))[0]
    if t == 7: return struct.unpack('<B', f.read(1))[0] != 0
    if t == 8: return rd_str(f)
    if t == 10: return struct.unpack('<Q', f.read(8))[0]
    if t == 11: return struct.unpack('<q', f.read(8))[0]
    if t == 12: return struct.unpack('<d', f.read(8))[0]
    if t == 9:
        et = struct.unpack('<I', f.read(4))[0]
        n = struct.unpack('<Q', f.read(8))[0]
        if et == 8: return [rd_str(f) for _ in range(n)]
        fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
               10: 'Q', 11: 'q', 12: 'd', 7: 'B'}[et]
        sz = struct.calcstruct if False else struct.calcsize(fmt)
        raw = f.read(n * sz)
        return list(struct.unpack('<%d%s' % (n, fmt), raw))
    raise ValueError('kv type %d' % t)

def read_gguf(path):
    f = open(path, 'rb')
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    buf = memoryview(mm)
    pos = [0]
    def take(n):
        b = bytes(buf[pos[0]:pos[0] + n]); pos[0] += n; return b
    assert take(4) == b'GGUF', 'not a GGUF file'
    ver = struct.unpack('<I', take(4))[0]
    nt = struct.unpack('<Q', take(8))[0]
    nk = struct.unpack('<Q', take(8))[0]
    kvs = {}
    for _ in range(nk):
        k = rd_str_(take)
        t = struct.unpack('<I', take(4))[0]
        kvs[k] = rd_val_(take, t)
    tensors = []
    for _ in range(nt):
        name = rd_str_(take)
        nd = struct.unpack('<I', take(4))[0]
        dims = [struct.unpack('<Q', take(8))[0] for _ in range(nd)]
        gt = struct.unpack('<I', take(4))[0]
        off = struct.unpack('<Q', take(8))[0]
        tensors.append(dict(name=name, dims=dims, type=gt, offset=off))
    align = int(kvs.get('general.alignment', 32))
    data_start = (pos[0] + align - 1) // align * align
    return kvs, tensors, mm, data_start

def rd_str_(take):
    n = struct.unpack('<Q', take(8))[0]
    return take(n).decode('utf-8')

def rd_val_(take, t):
    if t == 9:
        et = struct.unpack('<I', take(4))[0]
        n = struct.unpack('<Q', take(8))[0]
        if et == 8:
            return [rd_str_(take) for _ in range(n)]
        fmt = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f',
               7: 'B', 10: 'Q', 11: 'q', 12: 'd'}[et]
        sz = struct.calcsize(fmt)
        return list(struct.unpack('<%d%s' % (n, fmt), take(n * sz)))
    fmts = {0: ('<B', 1), 1: ('<b', 1), 2: ('<H', 2), 3: ('<h', 2),
            4: ('<I', 4), 5: ('<i', 4), 6: ('<f', 4), 7: ('<B', 1),
            10: ('<Q', 8), 11: ('<q', 8), 12: ('<d', 8)}
    if t == 8:
        return rd_str_(take)
    fmt, sz = fmts[t]
    v = struct.unpack(fmt, take(sz))[0]
    return v != 0 if t == 7 else v

# ------------------------------------------------- clean-room dequant ports
def dq_f32(mm, base, off, n):
    a = np.frombuffer(mm, dtype=np.float32, count=n, offset=base + off); return a.copy()
def dq_f16(mm, base, off, n):
    a = np.frombuffer(mm, dtype=np.float16, count=n, offset=base + off)
    return a.astype(np.float32); 
def dq_bf16(mm, base, off, n):
    u = np.frombuffer(mm, dtype=np.uint16, count=n, offset=base + off)
    return (u.astype(np.uint32) << 16).view(np.float32).copy()

def _f16le_to_f32(u16):
    return u16.view(np.float16).astype(np.float32)

def dq_q8_0(mm, base, off, n):
    nblk = n // 32
    raw = np.frombuffer(mm, dtype=np.uint8, count=nblk * 34, offset=base + off)
    m = raw.reshape(nblk, 34)
    d = _f16le_to_f32(np.ascontiguousarray(m[:, 0:2]).view(np.uint16).reshape(nblk, 1))
    q = m[:, 2:].astype(np.int8).astype(np.float32)
    return (d * q).reshape(-1)

def _unpack_kq(m):  # block layout: dm(4: d,dmin fp16) + scales(12) + quants
    s = m[:, 4:16]
    sc4 = s[:, 0:4] & 63
    m4 = s[:, 4:8] & 63
    hi = s[:, 8:12]
    sc8 = np.concatenate([sc4, (hi & 0xF) | ((s[:, 0:4] >> 6) << 4)], axis=1)
    mm8 = np.concatenate([m4, (hi >> 4) | ((s[:, 4:8] >> 6) << 4)], axis=1)
    d = _f16le_to_f32(np.ascontiguousarray(m[:, 0:2]).view(np.uint16).reshape(len(m), 1))
    dmin = _f16le_to_f32(np.ascontiguousarray(m[:, 2:4]).view(np.uint16).reshape(len(m), 1))
    return d, dmin, sc8.astype(np.float32), mm8.astype(np.float32)

def dq_q4k(mm, base, off, n):
    nblk = n // 256
    raw = np.frombuffer(mm, dtype=np.uint8, count=nblk * 144, offset=base + off)
    m = raw.reshape(nblk, 144)
    d, dmin, sc, mnr = _unpack_kq(m)
    qs = m[:, 16:144]
    lo, hi_ = (qs & 0xF), (qs >> 4)
    out = np.empty((nblk, 8, 32), dtype=np.float32)
    for k in range(4):
        a = lo[:, 32 * k:32 * (k + 1)].astype(np.float32)
        b = hi_[:, 32 * k:32 * (k + 1)].astype(np.float32)
        d1 = d * sc[:, 2 * k].reshape(-1, 1); m1 = dmin * mnr[:, 2 * k].reshape(-1, 1)
        d2 = d * sc[:, 2 * k + 1].reshape(-1, 1); m2 = dmin * mnr[:, 2 * k + 1].reshape(-1, 1)
        out[:, 2 * k] = d1 * a - m1
        out[:, 2 * k + 1] = d2 * b - m2
    return out.reshape(-1)

def dq_q5k(mm, base, off, n):
    # port of dequantize_row_q5_K (llama.cpp b13005 ggml-quants.c)
    nblk = n // 256
    raw = np.frombuffer(mm, dtype=np.uint8, count=nblk * 176, offset=base + off)
    m = raw.reshape(nblk, 176)
    d, dmin, sc, mnr = _unpack_kq(m)
    qh = m[:, 16:48]          # 32 high-bit bytes, reused by all 4 groups
    qs = m[:, 48:176]
    lo, hi_ = (qs & 0xF), (qs >> 4)
    out = np.empty((nblk, 8, 32), dtype=np.float32)
    for k in range(4):
        u1, u2 = np.uint8(1 << (2 * k)), np.uint8(2 << (2 * k))
        q32 = qh[:, 0:32]
        bit1 = np.where((q32 & u1) != 0, np.float32(16), np.float32(0))
        bit2 = np.where((q32 & u2) != 0, np.float32(16), np.float32(0))
        a = lo[:, 32 * k:32 * (k + 1)].astype(np.float32) + bit1
        b = hi_[:, 32 * k:32 * (k + 1)].astype(np.float32) + bit2
        d1 = d * sc[:, 2 * k].reshape(-1, 1); m1 = dmin * mnr[:, 2 * k].reshape(-1, 1)
        d2 = d * sc[:, 2 * k + 1].reshape(-1, 1); m2 = dmin * mnr[:, 2 * k + 1].reshape(-1, 1)
        out[:, 2 * k] = d1 * a - m1
        out[:, 2 * k + 1] = d2 * b - m2
    return out.reshape(-1)

def dq_q6k(mm, base, off, n):
    # port of dequantize_row_q6_K: block 210 B = ql[128] qh[64] sc[16] d(fp16)
    nblk = n // 256
    raw = np.frombuffer(mm, dtype=np.uint8, count=nblk * 210, offset=base + off)
    m = raw.reshape(nblk, 210)
    ql, qh = m[:, 0:128], m[:, 128:192]
    sc = m[:, 192:208].astype(np.int8).astype(np.float32)
    d = _f16le_to_f32(np.ascontiguousarray(m[:, 208:210]).view(np.uint16).reshape(nblk, 1))
    out = np.empty((nblk, 256), dtype=np.float32)
    p = np.repeat(np.arange(2, dtype=np.int64), 16)  # is = l/16
    for c in range(2):
        qlo_a, qlo_b = ql[:, 64 * c:64 * c + 32], ql[:, 64 * c + 32:64 * (c + 1)]
        qhi_a, qhi_b = qlo_a >> 4, qlo_b >> 4
        qh32 = qh[:, 32 * c:32 * (c + 1)]
        lo_a, lo_b = (qlo_a & 0xF), (qlo_b & 0xF)
        combos = [
            (lo_a | ((qh32 >> 0) & 3) << 4, p + 0),
            (lo_b | ((qh32 >> 2) & 3) << 4, p + 2),
            (qhi_a | ((qh32 >> 4) & 3) << 4, p + 4),
            (qhi_b | ((qh32 >> 6) & 3) << 4, p + 6),
        ]
        for j, (q, sidx) in enumerate(combos):
            qv = q.astype(np.int8).astype(np.float32) - 32.0
            out[:, c * 128 + 32 * j:c * 128 + 32 * (j + 1)] = d * sc[:, 8 * c + sidx] * qv
    return out.reshape(-1)

DQ = {0: dq_f32, 1: dq_f16, 30: dq_bf16, 8: dq_q8_0, 12: dq_q4k, 13: dq_q5k, 14: dq_q6k}
BN = {0: 1, 1: 1, 30: 1, 8: 32, 12: 256, 13: 256, 14: 256}

# ------------------------------------------------------------- name mapping
SUF_MAP = {
    'input_layernorm.weight': 'attn_norm.weight',
    'post_attention_layernorm.weight': 'ffn_norm.weight',
    'self_attn.q_proj.weight': 'attn_q.weight',
    'self_attn.k_proj.weight': 'attn_k.weight',
    'self_attn.v_proj.weight': 'attn_v.weight',
    'self_attn.o_proj.weight': 'attn_output.weight',
    'self_attn.q_norm.weight': 'attn_q_norm.weight',
    'self_attn.k_norm.weight': 'attn_k_norm.weight',
    'mlp.gate_proj.weight': 'ffn_gate.weight',
    'mlp.up_proj.weight': 'ffn_up.weight',
    'mlp.down_proj.weight': 'ffn_down.weight',
}
TOP_MAP = {
    'model.language_model.embed_tokens.weight': 'token_embd.weight',
    'model.language_model.norm.weight': 'output_norm.weight',
    'lm_head.weight': 'output.weight',
}

def hf_to_gguf(name):
    if name in TOP_MAP:
        return TOP_MAP[name]
    p = name.split('.')
    if len(p) > 4 and p[0] == 'model' and p[1] == 'language_model' and p[2] == 'layers':
        rest = '.'.join(p[4:])
        for hf, g in SUF_MAP.items():
            if rest == hf:
                return 'blk.%s.%s' % (p[3], g)
    return None

# ------------------------------------------------------------ safetensors side
def st_load_index(d):
    idx = json.load(open(os.path.join(d, 'model.safetensors.index.json')))
    headers = {}
    import glob
    for p in sorted(glob.glob(os.path.join(d, 'model-*.safetensors'))):
        with open(p, 'rb') as f:
            ln = struct.unpack('<Q', f.read(8))[0]
            headers[os.path.basename(p)] = json.loads(f.read(ln))
    return idx['weight_map'], headers

def read_orig_bf16(mm, header, data_base, name):
    e = header[name]
    s0, s1 = e['data_offsets']
    u = np.frombuffer(mm, dtype=np.uint16,
                      count=(s1 - s0) // 2, offset=data_base + s0)
    return (u.astype(np.uint32) << 16).view(np.float32).copy()

# ---------------------------------------------------------------- comparison
def compare(gguf_mm, base, tinfo, orig_f32, label, rows_slice=None):
    """rows_slice: for 2-D row-subsampled tensors, (row0, nrows) on ggml rows
    (= HF rows); ggml row size = dims[0] elems."""
    gt, dims, off = tinfo['type'], tinfo['dims'], tinfo['offset']
    n0 = dims[0]
    if rows_slice:
        r0, nr = rows_slice
        elems = nr * n0
        # ggml rows are contiguous in dims[0]; quantized blocks row-aligned
        per_row = n0 // BN[gt]
        bpf = {0: 4, 1: 2, 30: 2, 8: 34, 12: 144, 13: 176, 14: 210}[gt]
        row_bytes = per_row * bpf
        deq = DQ[gt](gguf_mm, base, off + r0 * row_bytes, elems)
        # orig arrives flat (read_orig_bf16); HF row-major rows = n0 wide
        o = orig_f32.reshape(-1, n0)[r0:r0 + nr].reshape(-1)
    else:
        n = int(np.prod(dims))
        deq = DQ[gt](gguf_mm, base, off, n)
        o = orig_f32.reshape(-1)
        elems = n
    deq = np.ascontiguousarray(deq, dtype=np.float32)
    if deq.shape != o.shape:
        return dict(label=label, type=gt, error='shape %s vs %s' % (deq.shape, o.shape), verdict='FAIL')
    a = o.astype(np.float64); b = deq.astype(np.float64)
    rms = float(np.sqrt(np.mean(a * a)))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    mx = float(np.max(np.abs(a - b)))
    thr = 0.025 * rms
    ok = cos >= 0.995 and mx <= thr
    return dict(label=label, type=gt, elems=elems, cosine=round(cos, 6),
                max_abs_err=round(mx, 8), orig_rms=round(rms, 8),
                thr=round(thr, 8), verdict='PASS' if ok else 'FAIL')

# ---------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gguf', required=True)
    ap.add_argument('--orig-dir', required=True)
    ap.add_argument('--tier', default='q4_k_m')
    ap.add_argument('--layers', default='0,3,9,15,22,31,42,63')
    ap.add_argument('--rows-headtail', type=int, default=128)
    ap.add_argument('--ref-vocab', default=None,
                    help='vocab.json used for token identity check (default: '
                         '<orig-dir>/vocab.json; pass the audited clean copy at '
                         'FL2VA/tokenizer/vocab.json if the dir copy is corrupt)')
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    kvs, tensors, mm, base = read_gguf(args.gguf)
    tmap = {t['name']: t for t in tensors}
    layers = [int(x) for x in args.layers.split(',')]
    rows_hb = [0] + [l for l in layers]
    vocab = int(kvs.get('tokenizer.ggml.tokens', ['x']) and len(kvs.get('tokenizer.ggml.tokens', [])) or 0)

    weight_map, headers = st_load_index(args.orig_dir)
    kvs['block_count'] = next((v for k, v in kvs.items() if k.endswith('block_count')), None)

    # ---- 1. inventory check
    hf_text = {n for n in weight_map if not n.startswith('model.visual.')}
    mapped = {}
    bad_map = []
    for n in sorted(hf_text):
        g = hf_to_gguf(n)
        if g is None or g not in tmap:
            bad_map.append(n)
        else:
            mapped[g] = n
    inv = dict(hf_text_tensors=len(hf_text), gguf_tensors=len(tensors),
               mapped=len(mapped), unmapped_hf=len(bad_map))
    type_hist = {}
    shape_mismatch = []
    for g, n in mapped.items():
        t = tmap[g]
        hf_shape = headers[weight_map[n]] if False else None
        for shard, hdr in headers.items():
            if n in hdr:
                hf_shape = hdr[n]['shape']; dtype = hdr[n]['dtype']; break
        gguf_shape = list(reversed(t['dims']))
        if list(hf_shape) != gguf_shape:
            shape_mismatch.append((g, hf_shape, gguf_shape))
        type_hist[t['type']] = type_hist.get(t['type'], 0) + 1
    inv['shape_mismatch'] = shape_mismatch
    inv['type_hist'] = type_hist

    # ---- 2. numerical audit
    results = []
    orig_mms = {}
    def orig_tensor(name, shard):
        if shard not in orig_mms:
            f = open(os.path.join(args.orig_dir, shard), 'rb')
            ln = struct.unpack('<Q', f.read(8))[0]
            orig_mms[shard] = (f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), 8 + ln)
        _, om, db = orig_mms[shard]
        return read_orig_bf16(om, headers[shard], db, name)

    for l in layers:
        for hf_suf, g_suf in SUF_MAP.items():
            hf_name = 'model.language_model.layers.%d.%s' % (l, hf_suf)
            if hf_name not in weight_map: continue
            g = tmap['blk.%d.%s' % (l, g_suf)]
            orig = orig_tensor(hf_name, weight_map[hf_name])
            results.append(compare(mm, base, g, orig, 'L%d.%s' % (l, g_suf.replace('.weight', ''))))
    # embed / lm head head-tail rows
    for hf_name, gname, kind in [
            ('model.language_model.embed_tokens.weight', 'token_embd.weight', 'embd'),
            ('lm_head.weight', 'output.weight', 'lm_head')]:
        t = tmap[gname]
        n_rows = t['dims'][1]
        orig = orig_tensor(hf_name, weight_map[hf_name])
        hb = args.rows_headtail
        for tag, r0 in [('head', 0), ('tail', n_rows - hb)]:
            results.append(compare(mm, base, t, orig, '%s.%s' % (kind, tag), rows_slice=(r0, hb)))
    t = tmap['output_norm.weight']
    results.append(compare(mm, base, t, orig_tensor('model.language_model.norm.weight', weight_map['model.language_model.norm.weight']), 'output_norm'))

    # ---- 3. tokenizer metadata
    tok_report = dict(gguf_vocab=vocab,
                      gguf_merges=len(kvs.get('tokenizer.ggml.merges', [])),
                      pre=kvs.get('tokenizer.ggml.pre'),
                      byte_fallback=kvs.get('tokenizer.ggml.add_byte_fallback'),
                      bos=kvs.get('tokenizer.ggml.bos_token_id'),
                      eos=kvs.get('tokenizer.ggml.eos_token_id'),
                      add_bos=kvs.get('tokenizer.ggml.add_bos_token'),
                      chat_template_len=len(kvs.get('tokenizer.chat_template', '') or ''))
    vpath = args.ref_vocab or os.path.join(args.orig_dir, 'vocab.json')
    if os.path.exists(vpath):
        try:
            vj = json.load(open(vpath))
            gg_tokens = kvs.get('tokenizer.ggml.tokens', [])
            tok_report['ref_vocab'] = os.path.basename(vpath)
            tok_report['vocab_json_size'] = len(vj)
            tok_report['tokens_prefix_identical_to_vocab_json'] = (
                list(gg_tokens[:len(vj)]) == list(vj.keys()))
            tok_report['gguf_tokens_beyond_vocab'] = len(gg_tokens) - len(vj)
        except json.JSONDecodeError as e:
            tok_report['ref_vocab_parse_error'] = str(e)[:120]
    fails = [r for r in results if r.get('verdict') != 'PASS']
    out = dict(gguf=os.path.basename(args.gguf), tier=args.tier,
               arch=kvs.get('general.architecture'),
               block_count=kvs.get('block_count'),
               inventory=inv, tokenizer=tok_report,
               sampled=len(results), pass_count=len(results) - len(fails),
               fail_count=len(fails), results=results)
    txt = json.dumps(out, indent=1, ensure_ascii=False)
    if args.report:
        open(args.report, 'w').write(txt)
        print('report ->', args.report)
    print('inventory: hf_text=%d gguf=%d unmapped=%d shape_mismatch=%d' %
          (inv['hf_text_tensors'], inv['gguf_tensors'], inv['unmapped_hf'], len(shape_mismatch)))
    print('type_hist:', type_hist)
    print('tokenizer:', json.dumps(tok_report, ensure_ascii=False))
    print('sampled=%d PASS=%d FAIL=%d' % (len(results), len(results) - len(fails), len(fails)))
    for r in fails[:12]:
        print('  FAIL', json.dumps(r))
    sys.exit(2 if (bad_map or shape_mismatch) else (1 if fails else 0))

if __name__ == '__main__':
    main()
