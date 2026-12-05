#!/usr/bin/env python3
"""R02 fixed bf16 reader + full tap compare (bf16 bits go into f32 HIGH half)."""
import array, json, math, struct, sys

T, H, W, CH = 12, 16, 16, 24
PERCH = T * H * W

def rd_f32(p, n=None):
    b = open(p, 'rb').read()
    a = array.array('f'); a.frombytes(b[: len(b) // 4 * 4])
    d = list(a)
    if n is not None and len(d) != n:
        raise SystemExit(f'{p}: want {n} got {len(d)}')
    return d

def rd_bf16(p, n=None):
    b = open(p, 'rb').read()
    a = array.array('H'); a.frombytes(b[: len(b) // 2 * 2])
    d = [struct.unpack('f', bytes((0, 0, u & 0xFF, u >> 8)))[0] for u in a]
    if n is not None and len(d) != n:
        raise SystemExit(f'{p}: want {n} got {len(d)}')
    return d

def remap26(d26):
    out = [0.0] * (768 * 96)
    for c in range(CH):
        base = c * PERCH
        for t in range(T):
            tb = base + t * 256
            for hh in range(H):
                hb = tb + hh * W
                for ww in range(W):
                    r = (t * 8 + (hh >> 1)) * 8 + (ww >> 1)
                    out[r * 96 + c * 4 + (hh & 1) * 2 + (ww & 1)] = d26[hb + ww]
    return out

def stats(v):
    n = len(v); mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / n
    return {'n': n, 'mean': mean, 'std': math.sqrt(var),
            'min': min(v), 'max': max(v),
            'nan_inf': sum(1 for x in v if math.isnan(x) or math.isinf(x))}

def compare(a, b, tag):
    n = min(len(a), len(b))
    num = rmse2 = na = nb = 0.0
    for i in range(n):
        x, y = a[i], b[i]
        num += x * y; rmse2 += (x - y) ** 2; na += x * x; nb += y * y
    den = math.sqrt(na * nb)
    return {'tag': tag, 'cos': round(num / den, 6) if den else None,
            'rel_rmse': round(math.sqrt(rmse2 / n) / (math.sqrt(na / n) + 1e-12), 6),
            'a': stats(a), 'b': stats(b)}

D2 = '/Volumes/SSD2T/tmp/h3_r02_dumps'
def main():
    O, H3, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
    pairs = [
        ('init_x_t', f'{O}/init_x_t_16_16_12_26_1_f32.raw', 'f32',
         f'{H3}/step0_denoise_input_latents_768x96_f32.raw', 'f32'),
        ('noised_in', f'{O}/step1_noised_input_16_16_12_26_1_f32.raw', 'f32',
         f'{H3}/step0_denoise_input_latents_768x96_f32.raw', 'f32'),
        ('vel_s0', f'{O}/step1_velocity_pred_16_16_12_26_1_f32.raw', 'f32',
         f'{H3}/step0_velocity_bf16_768x96_bf16.raw', 'bf16'),
        ('final_x0', f'{O}/final_x0_latentout_16_16_12_26_1_f32.raw', 'f32',
         f'{H3}/video_latent_final_f32_768x96_f32.raw', 'f32'),
    ]
    res = []
    for name, op, ot, hp, ht in pairs:
        ov = remap26(rd_f32(op, 26 * PERCH))
        hv = rd_bf16(hp, 768 * 96) if ht == 'bf16' else rd_f32(hp, 768 * 96)
        res.append(compare(ov, hv, name))
    # derived: h3 x0_est = x_init - sigma*v (sigma=1 at step0) vs oracle denoised_scaled
    ov = remap26(rd_f32(f'{O}/step1_denoised_scaled_16_16_12_26_1_f32.raw', 26 * PERCH))
    x0 = remap26(rd_f32(f'{O}/init_x_t_16_16_12_26_1_f32.raw', 26 * PERCH))
    x0h = remap26(rd_f32(f'{H3}/step0_denoise_input_latents_768x96_f32.raw', 768 * 96))
    v = rd_bf16(f'{H3}/step0_velocity_bf16_768x96_bf16.raw', 768 * 96)
    h3x0 = [x0h[i] - v[i] for i in range(768 * 96)]
    res.append(compare(ov, h3x0, 'x0_derived'))
    json.dump(res, open(OUT, 'w'), indent=1, default=float)
    for r in res:
        print(f"{r['tag']:12s} cos={r['cos']} rel_rmse={r['rel_rmse']} "
              f"A[mu={r['a']['mean']:.4f} sd={r['a']['std']:.4f}] "
              f"B[mu={r['b']['mean']:.4f} sd={r['b']['std']:.4f} nan={r['b']['nan_inf']}]")

if __name__ == '__main__':
    main()
