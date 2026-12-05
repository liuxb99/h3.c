#!/usr/bin/env python3
"""R02 cross-engine per-tap compare: sd-cli oracle dumps (dims W,H,T,C; C-major
storage [c][t][h][w], 26ch) vs h3 patchify taps (rows=(t,hp,wp), cols=(c,dh,dw),
24 video channels). Emits machine-readable JSON metrics per pair."""
import array, json, math, struct, sys

T, H, W = 12, 16, 16
CH = 24
PERCH = T * H * W

def rd_f32(p, n=None):
    b = open(p, 'rb').read()
    a = array.array('f'); a.frombytes(b[: len(b) // 4 * 4])
    d = list(a)
    if n is not None and len(d) != n:
        raise SystemExit(f'{p}: want {n} f32 got {len(d)}')
    return d

def rd_bf16(p, n=None):
    b = open(p, 'rb').read()
    a = array.array('H'); a.frombytes(b[: len(b) // 2 * 2])
    d = [struct.unpack('f', bytes((u & 0xFF, u >> 8, 0, 0)))[0] for u in a]
    if n is not None and len(d) != n:
        raise SystemExit(f'{p}: want {n} bf16 got {len(d)}')
    return d

def oracle_to_h3_layout(d26):
    """remap first 24 channels c-major [c][t][h][w] -> h3 rows 768x96."""
    out = [0.0] * (768 * 96)
    for c in range(CH):
        base = c * PERCH
        for t in range(T):
            tb = base + t * 256
            for hh in range(H):
                hb = tb + hh * W
                for ww in range(W):
                    hp, dh = hh >> 1, hh & 1
                    wp, dw = ww >> 1, ww & 1
                    r = (t * 8 + hp) * 8 + wp
                    out[r * 96 + c * 4 + dh * 2 + dw] = d26[hb + ww]
    return out

def stats(v):
    n = len(v)
    mean = sum(v) / n
    var = sum((x - mean) ** 2 for x in v) / n
    return {'n': n, 'mean': round(mean, 6), 'std': round(math.sqrt(var), 6),
            'min': round(min(v), 6), 'max': round(max(v), 6),
            'nan_inf': sum(1 for x in v if math.isnan(x) or math.isinf(x))}

def compare(a, b, tag):
    n = min(len(a), len(b))
    num = rmse2 = 0.0; na = nb = 0.0
    for i in range(n):
        x, y = a[i], b[i]
        num += x * y; rmse2 += (x - y) ** 2; na += x * x; nb += y * y
    den = math.sqrt(na) * math.sqrt(nb)
    return {'tag': tag, 'cos': round(num / den, 6) if den else None,
            'rel_rmse': round(math.sqrt(rmse2 / n) / (math.sqrt(na / n) + 1e-12), 6),
            'a': stats(a), 'b': stats(b)}

def main(oracle_dir, h3_dir, out_path):
    pairs = [
        ('init', f'{oracle_dir}/init_x_t_16_16_12_26_1_f32.raw', 'f32',
         f'{h3_dir}/step0_denoise_input_latents_768x96_f32.raw', 'f32'),
        ('vel_s0', f'{oracle_dir}/step1_velocity_pred_16_16_12_26_1_f32.raw', 'f32',
         f'{h3_dir}/s0_velocity_bf16_768x96_bf16.raw', 'bf16'),
        ('x1', f'{oracle_dir}/step2_noised_input_16_16_12_26_1_f32.raw', 'f32',
         f'{h3_dir}/s0_video_latent_f32_768x96_f32.raw', 'f32'),
        ('x0_s0', f'{oracle_dir}/step1_denoised_scaled_16_16_12_26_1_f32.raw', 'f32',
         None, 'derived'),
    ]
    results = []
    h3_init = None
    for name, opath, otyp, hpath, htyp in pairs:
        ov = oracle_to_h3_layout(rd_f32(opath, 26 * PERCH))
        if htyp == 'derived':
            if h3_init is None:
                h3_init = rd_f32(f'{h3_dir}/step0_denoise_input_latents_768x96_f32.raw', 768 * 96)
            vel = rd_bf16(f'{h3_dir}/s0_velocity_bf16_768x96_bf16.raw', 768 * 96)
            hv = [h3_init[i] - vel[i] for i in range(768 * 96)]  # x0 = x - sigma*v, sigma=1
        else:
            hv = rd_bf16(hpath, 768 * 96) if htyp == 'bf16' else rd_f32(hpath, 768 * 96)
            if name == 'init':
                h3_init = hv
        results.append(compare(ov, hv, name))
    json.dump(results, open(out_path, 'w'), indent=1)
    for r in results:
        print(f"{r['tag']:8s} cos={r['cos']} rel_rmse={r['rel_rmse']} "
              f"A[μ={r['a']['mean']} σ={r['a']['std']}] "
              f"B[μ={r['b']['mean']} σ={r['b']['std']} nan={r['b']['nan_inf']}]")

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
