#!/usr/bin/env python3
# R08: 逐階段對拍 h3.c 四臂 vs sd.cpp oracle（統一輸入 r07c 注入版）
# oracle dumps: /Volumes/SSD2T/tmp/h3_r07c_oracle (packed 79872: video 0:73728, audio 後 6144)
# ours: /Volumes/SSD2T/tmp/h3_r02_dumps/algn_taps_<CELL>_cpu (video-only 73728 taps)
import struct, os, sys, math, json

ORACLE = '/Volumes/SSD2T/tmp/h3_r07c_oracle'
OURS_BASE = '/Volumes/SSD2T/tmp/h3_r02_dumps'
VCOUNT = 73728

def rd(path, n=None):
    b = open(path, 'rb').read()
    if n is None: n = len(b)//4
    return struct.unpack('<%df' % n, b[:n*4])

def find(d, tag):
    fs = [f for f in os.listdir(d) if f.startswith(tag)]
    if not fs: return None
    return os.path.join(d, sorted(fs)[0])

def stats(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return {'empty': (len(a), len(b))}
    mx = 0.0; sx = 0.0; dot=0.0; na=0.0; nb=0.0; mpos = -1
    for i in range(n):
        d = abs(a[i]-b[i])
        sx += d*d
        if d > mx: mx = d; mpos = i
        dot += a[i]*b[i]; na += a[i]*a[i]; nb += b[i]*b[i]
    cos = dot / (math.sqrt(na*nb) + 1e-30)
    return dict(maxabs=round(mx,6), rmse=round(math.sqrt(sx/n),6), cos=round(cos,6),
                maxabs_row=mpos, maxabs_frame=mpos//3072 if n>=3072 else -1)

def stage(cell, ours_dir):
    o = lambda t: rd(find(ORACLE, t))[:VCOUNT]
    def u(t):
        p = find(ours_dir, t)
        return rd(p) if p else None
    out = {'cell': cell}
    pairs = [
        ('s1_x0_inject',  u('step0_denoise_input_latents'), o('step1_noised_input')),
        ('s3_model_raw',  u('s0_model_raw_f32'),            o('step1_velocity_pred')),
        ('s4_denoised',   u('s0_pred_f32'),                 o('step1_denoised_scaled')),
        ('s6_latent_next',u('s0_latent_after_euler_f32'),   o('step2_noised_input')),
        ('s3b_model_raw2',u('s1_model_raw_f32'),            o('step2_velocity_pred')),
        ('s4b_denoised2', u('s1_pred_f32'),                 o('step2_denoised_scaled')),
        ('final_latent',  u('video_latent_final_f32'),      o('final_x0_pre_norm')),
    ]
    for name, a, b in pairs:
        if a is None or b is None:
            out[name] = {'missing': a is None, }
            continue
        out[name] = stats(a, b)
    # euler delta comparison (stage5): delta = next - x
    for tag, (nxt, base, oracle_pair) in {
        's5_euler_delta': ('s0_latent_after_euler_f32','step0_denoise_input_latents','step2_noised_input'),
    }.items():
        na, ba = u(nxt), u(base)
        if na is None or ba is None:
            continue
        a = [p-q for p,q in zip(na, ba)]
        b = [p-q for p,q in zip(rd(find(ORACLE,oracle_pair))[:VCOUNT], o('step1_noised_input'))]
        out[tag] = stats(a, b)
    return out

if __name__ == '__main__':
    cells = sys.argv[1:] or ['AA','AB','AC','AD']
    res = []
    for c in cells:
        d = os.path.join(OURS_BASE, 'algn_taps_%s_cpu' % c)
        if not os.path.isdir(d):
            res.append({'cell': c, 'error': 'no taps dir'}); continue
        res.append(stage(c, d))
    print(json.dumps(res, indent=1, ensure_ascii=False))
