#!/usr/bin/env python3
"""R07 step-chain parity: our taps vs sd.cpp oracle dumps (stdlib only).
Usage: analyze_r07.py <taps_dir> <out.json>
Latent mapping: oracle raws are ggml (16,16,12,26,1) c-major; take first 73728 floats (= channels 0..23) to match our [c][t][h][w] count-73728 tensors.
"""
import json, math, os, struct, sys

def rd_f32(path, limit=None):
    with open(path, 'rb') as f: b = f.read()
    n = len(b)//4
    if limit and n > limit: n = limit
    return list(struct.unpack('<%df' % n, b[:n*4]))

def stats(v):
    n=len(v); m=sum(v)/n
    var=sum((x-m)**2 for x in v)/n
    return {"n":n,"mean":round(m,5),"std":round(math.sqrt(var),5),"meanabs":round(sum(abs(x) for x in v)/n,5)}

def cos(a,b):
    n=min(len(a),len(b)); a=a[:n]; b=b[:n]
    dab=sa=sb=0.0
    for x,y in zip(a,b): dab+=x*y; sa+=x*x; sb+=y*y
    if sa<=0 or sb<=0: return None
    return round(dab/math.sqrt(sa*sb),6)

def sub_scaled(a,b,s):  # a - s*b
    return [x-s*y for x,y in zip(a,b)]

def main():
    taps, out = sys.argv[1], sys.argv[2]
    od = os.environ.get("ORACLE_DIR", "/Volumes/SSD2T/tmp/h3_r07_dumps/oracle")
    injf = os.environ.get("INJECT_FILE", "/Volumes/SSD2T/tmp/h3_r02_dumps/inj79872.raw")
    inj_full = rd_f32(injf)          # 79872
    inj_vid = inj_full[:73728]
    L = 73728
    def O(name):
        p = [f for f in os.listdir(od) if f.startswith(name)][0]
        return rd_f32(os.path.join(od,p), L)
    def T(name):
        p = [f for f in os.listdir(taps) if f.startswith(name)]
        if not p: return None
        return rd_f32(os.path.join(taps,p[0]), L)
    r = {"taps": taps}
    our_in = T("step0_denoise_input_latents")
    or_init, or_x1 = O("init_x_t"), O("step1_noised_input")
    or_x2, or_v1 = O("step2_noised_input"), O("step1_velocity_pred")
    or_dn1 = O("step1_denoised_scaled")
    our_m0, our_p0 = T("s0_model_raw"), T("s0_pred")
    our_a0 = T("s0_latent_after_euler_f32")
    # elementwise input-parity verification (not just cosine)
    r["our_input_vs_inject_maxabs"] = max(abs(a - b) for a, b in zip(our_in, inj_vid))
    r["oracle_x1_vs_inject_maxabs"] = max(abs(a - b) for a, b in zip(or_x1, inj_full))
    sig1 = 1.0  # step1 sigma per scalars.csv
    # sanity: oracle x1 == init? (noiser may modify)
    r["init_vs_our_input_cos"] = cos(our_in, or_init)
    r["init_vs_oracle_x1_cos"] = cos(or_x1, or_init)
    r["our_input_stats"]=stats(our_in); r["oracle_x1_stats"]=stats(or_x1)
    # model output comparison (conditioning-dependent)
    r["model_raw_vs_oracle_v1_cos"] = cos(our_m0, or_v1)
    r["our_model_stats"]=stats(our_m0); r["oracle_v1_stats"]=stats(or_v1)
    # x0 consistency in oracle: denoised ?= x1 - sigma*v1
    r["oracle_denoised_minus(x1-s*v1)_maxabs"]= max(abs(a-(b-sig1*c)) for a,b,c in zip(or_dn1,or_x1,or_v1))
    # oracle consumption direction: dot(x2-x1, v1)
    d=[a-b for a,b in zip(or_x2,or_x1)]
    r["oracle_dot_x2minus_x1_v1"]=round(sum(x*y for x,y in zip(d,or_v1)),3)
    # our consumption direction (this arm): dot(after-input, model_raw)
    if our_a0 and our_m0:
        d2=[a-b for a,b in zip(our_a0,our_in)]
        r["our_dot_afterminusinput_modelraw"]=round(sum(x*y for x,y in zip(d2,our_m0)),3)
        r["our_after_vs_oracle_x2_cos"]=cos(our_a0,or_x2)
    # pred vs model_raw relation (PRED arm scaling)
    if our_p0 and our_m0: r["pred_vs_modelraw_cos"]=cos(our_p0,our_m0)
    with open(out,"w") as f: json.dump(r,f,indent=1)
    for k,v in r.items(): print(k,"=",v)

if __name__=="__main__": main()
