#!/usr/bin/env python3
"""R02 exp tap comparator: aligned GGUF+T_SIGMA_MODE taps vs aligned oracle.
usage: r02_cmp_exp.py <h3_taps_dir> <out_json>
Full per-tap metrics: cos, RMSE, mean/std, min/max, NaN counts.
Also fits the oracle solver self-consistency: final - lat1 = d * x for
x in {velocity(eps), lat1, velocity-flip} to pin the oracle convention."""
import array, json, math, os, sys

ORACLE = "/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2"
PAIRS = [
    ("s0_video_latent", "step0_denoise_input_latents_768x96_f32.raw",
     "h3 s0_video_latent_f32_768x96_f32.raw"),
    ("s0_velocity_bf16", "step0_velocity_bf16_768x96_bf16.raw",
     "s0_velocity_bf16_768x96_bf16.raw"),
    ("s1_velocity_bf16", "s1_velocity_bf16_768x96_bf16.raw",
     "s1_velocity_bf16_768x96_bf16.raw"),
    ("s1_video_latent", "s1_video_latent_f32_768x96_f32.raw",
     "s1_video_latent_f32_768x96_f32.raw"),
    ("video_latent_final", "video_latent_final_f32_768x96_f32.raw",
     "video_latent_final_f32_768x96_f32.raw"),
]

def load_raw(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        blob = f.read()
    if path.endswith("_bf16.raw"):
        n = len(blob) // 2
        return array.array("H", blob[: 2 * n]), True
    n = len(blob) // 4
    return array.array("f", blob[: 4 * n]), False

def to_f32(vals, bf16):
    if not bf16:
        return list(vals)
    out = array.array("f")
    for v in vals:
        out.frombytes(((v & 0x7FFF) << 16).to_bytes(4, "little"))
        if v & 0x8000:
            out[-1] = -out[-1]
    return list(out)

def stats(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return None
    sa = sb = saa = sbb = sab = 0.0
    nan_a = nan_b = 0
    for i in range(n):
        x, y = a[i], b[i]
        if math.isnan(x):
            nan_a += 1
        if math.isnan(y):
            nan_b += 1
        sa += x; sb += y; saa += x*x; sbb += y*y; sab += x*y
    mean_a, mean_b = sa / n, sb / n
    var_a = max(saa / n - mean_a*mean_a, 0.0)
    var_b = max(sbb / n - mean_b*mean_b, 0.0)
    denom = math.sqrt(saa - sa*sa/n) * math.sqrt(sbb - sb*sb/n)
    return {
        "n": n,
        "cos": (sab - sa*sb/n) / denom if denom > 0 else None,
        "rmse": math.sqrt(sum((a[i]-b[i])**2 for i in range(n)) / n),
        "mean_h3": mean_a, "mean_oracle": mean_b,
        "std_h3": math.sqrt(var_a), "std_oracle": math.sqrt(var_b),
        "min_h3": min(a[:n]), "max_h3": max(a[:n]),
        "min_oracle": min(b[:n]), "max_oracle": max(b[:n]),
        "nan_h3": nan_a, "nan_oracle": nan_b,
    }

def main():
    h3dir = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    report = {}
    for name, oracle_file, h3_file in PAIRS:
        o = load_raw(os.path.join(ORACLE, oracle_file))
        h = load_raw(os.path.join(h3dir, h3_file))
        if not o or not h:
            report[name] = {"missing": bool(o) ^ bool(h)}
            continue
        a = to_f32(*h)
        b = to_f32(*o)
        report[name] = stats(a, b)
    # oracle solver self-consistency: which update maps lat1->final?
    lat1 = load_raw(os.path.join(ORACLE, "s1_video_latent_f32_768x96_f32.raw"))
    fin = load_raw(os.path.join(ORACLE, "video_latent_final_f32_768x96_f32.raw"))
    vel1 = load_raw(os.path.join(ORACLE, "s1_velocity_bf16_768x96_bf16.raw"))
    if lat1 and fin and vel1:
        l = list(lat1[0]); f = list(fin[0]); v = to_f32(*vel1)
        d = [f[i] - l[i] for i in range(min(len(f), len(v)))]
        num = sum(d[i]*v[i] for i in range(len(d)))
        den = sum(v[i]*v[i] for i in range(len(v)))
        k = num/den if den else 0
        dd = min(len(d), len(v))
        cosv = sum(d[i]*v[i] for i in range(dd)) / (
            math.sqrt(sum(x*x for x in d))*math.sqrt(sum(v[i]*v[i] for i in range(dd))) or 1)
        report["oracle_solver_check"] = {
            "fitted_scalar_final_minus_lat1_over_vel1": k,
            "cos_delta_vs_vel1": cosv,
            "expected_eps_convention_scalar": -0.0118694,
        }
    text = json.dumps(report, indent=1)
    if out:
        with open(out, "w") as f:
            f.write(text)
    print(text)

main()
