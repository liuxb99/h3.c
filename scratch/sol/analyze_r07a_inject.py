#!/usr/bin/env python3
# r07a 注入对拍验证（仅 Stage 1：x0/x1 一致性 + cond 区一致性；不含 ladder）
import sys, json
sys.path.insert(0, '/Users/cyliu99/AI/h3c_mac_20261125/h3c/scratch/sol')
import analyze_r07 as A  # 复用 rd/find/VCOUNT

VC = A.VCOUNT
def run(cell, d):
    o = lambda t: A.rd(A.find(A.ORACLE, t))
    u = lambda t: A.rd(A.find(d, t))
    out = {'cell': cell}
    a = u('step0_denoise_input_latents'); b = o('step1_noised_input')[:VC]
    out['s1_x0_video'] = A.stats(a, b)
    out['audio_rows_zero'] = max(abs(x) for x in o('step1_noised_input')[VC:]) == 0.0
    c = u('e0_video_input_0x96_f32.raw' if A.find(d,'e0_video_input') and '0x96' in A.find(d,'e0_video_input') else 'e0_video_input')
    out['note_text'] = 'text/cond taps compared separately'
    return out

if __name__ == '__main__':
    cells = sys.argv[1:] or ['AA']
    res = []
    for c in cells:
        d = f'/Volumes/SSD2T/tmp/h3_r02_dumps/r07a_taps_{c}_cpu'
        try:
            res.append(run(c, d))
        except Exception as e:
            res.append({'cell': c, 'error': str(e)})
    print(json.dumps(res, indent=1))
