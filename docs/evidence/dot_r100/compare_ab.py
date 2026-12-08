#!/usr/bin/env python3
"""Audit the single approved native Q4_K clip against the existing matched IQ1_S."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"dot_r74"))
from compare_fc2 import buffer_b16, compare

def hash_bytes(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def path_audit(a,b):
    def parts(d):
        args=shlex.split((d/'args.sh').read_text())
        for op in ('--gguf','-o'):
            args[args.index(op)+1]='<comparison dimension>'
        return args
    assert parts(a)==parts(b), "the nominal settings are not matched"
    assert (a/'inputs.SHA256').read_text().splitlines()[0]==(b/'inputs.SHA256').read_text().splitlines()[0]
    for d in (a,b):
        assert (d/'engine.exit').read_text().strip()=='0'
        assert (d/'status').read_text().strip().startswith('PRODUCED')
    clips={}
    for mode,d in [('iq1s',a),('q4k',b)]:
        streams=json.loads((d/'ffprobe.json').read_text())['streams']
        assert streams[0]['codec_name']=='h264' and streams[1]['codec_name']=='aac'
        assert (streams[0]['width'],streams[0]['height'],streams[0]['nb_read_frames'],streams[0]['avg_frame_rate'])==(256,256,'22','24/1')
        resource=(d/'engine.log').read_text(errors='replace')
        runtime={}
        for k,p in [('wall_s',r'^\s*([\d.]+) real'),('peak_rss_bytes',r'^\s*(\d+) +maximum resident set size'),('peak_footprint_bytes',r'^\s*(\d+) +peak memory footprint')]:
            runtime[k]=float(re.findall(p,resource,re.M)[-1]) if k=='wall_s' else int(re.findall(p,resource,re.M)[-1])
        assert (d/'health.before.json').read_bytes()==(d/'health.after.json').read_bytes()
        clips[mode]={'mp4_sha256':hash_bytes(d/'matched.mp4'),'strip_sha256':hash_bytes(d/'strip.png'),
                     'streams':streams,'runtime':runtime,
                     'health_sha256':hash_bytes(d/'health.before.json'),
                     'swap_unchanged':(d/'swap.before.txt').read_bytes()==(d/'swap.after.txt').read_bytes(),
                     'swap_before':(d/'swap.before.txt').read_text().strip(),'swap_after':(d/'swap.after.txt').read_text().strip()}
    return clips

def taps(t):
    def get(pattern):
        p,=t.glob(pattern)
        return p.read_bytes()
    return {k:get(p) for k,p in {
        'video_noise':'step0_denoise_input_latents_*.raw','audio_noise':'step0_denoise_input_audio_*.raw',
        'te_raw':'e1_text_source_*_bf16.raw','refined_text':'e1_after_finalnorm_*_bf16.raw',
        'packed':'e0_hidden_packed_*_bf16.raw'}.items()}

def anchor_metrics(path):
    s=path.read_text(errors='replace')
    rows=re.findall(r'\[h3-packed-anchor-audit\] step=(\d+) sigma=(\S+) n=\d+ rms_ref=(\S+).*?cos_x0_first=(\S+) cos_x0_shifted_ref=(\S+)',s)
    assert len(rows)==6
    return [dict(step=int(i),sigma=float(s),rms_ref=float(f),cos_aligned=float(a),cos_shifted=float(b)) for i,s,f,a,b in rows]

def read_clip(d):
    return subprocess.check_output(['ffmpeg','-v','error','-i',d/'matched.mp4',
        '-vf','scale=64:64:flags=area','-pix_fmt','rgb24','-f','rawvideo','-'])

def main():
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("candidate",type=Path);a=p.parse_args()
    base,new=a.base,a.candidate
    clips=path_audit(base,new)
    trace=(new/'engine.log').read_text(errors='replace')
    entries=re.findall(r"\[trace\] dispatch name='([^']+)' type=(\d+) .*? kernel=(\S+) dst=",trace)
    kinds=collections.Counter((t,k) for _,t,k in entries);per_target=collections.Counter(n for n,_,_ in entries)
    assert set(kinds)=={('12','h3_mm_gguf_q4_k_f32')} and len(per_target)==208
    assert 'validated 208 adapter pairs' in trace and '208 packed weights resident' in trace
    assert 'neutralized tower features' not in trace
    x,y=(taps(d.with_name(d.name+'-taps')) for d in (base,new))
    assert all(x[k]==y[k] for k in ('video_noise','audio_noise'))
    te=compare(buffer_b16(x['te_raw']),buffer_b16(y['te_raw']))
    nontext=119*5376*2
    assert x['packed'][nontext:]==y['packed'][nontext:]
    offsets=range(0,22*64*64*3,64*64*3)
    A,B=read_clip(base),read_clip(new);assert len(A)==len(B)==22*64*64*3
    diff=[sum(abs(j-k) for j,k in zip(A[i:i+64*64*3],B[i:i+64*64*3]))/(64*64*3) for i in offsets]
    print(json.dumps({'clips':clips,'q4k_native_dispatches':sum(kinds.values()),'q4k_unique_projections':len(per_target),
                      'q4k_dispatch_type_and_kernel':dict(("_".join(k),n) for k,n in kinds.items()),
                      'q4k_min_max_dispatches_per_target':[min(per_target.values()),max(per_target.values())],
                      'paired_initial_noise_equal':True,
                      'paired_q4_te_same_recipe_byte_equal':x['te_raw']==y['te_raw'],
                      'paired_q4_te_actual_pre_dit':te,
                      'paired_first_dit_nontext_rows_equal':True,
                      'refined_text_iq1s_vs_q4k':compare(buffer_b16(x['refined_text']),buffer_b16(y['refined_text'])),
                      'downscaled_frame_mean_abs_rgb_delta_0_255':diff,
                      'anchor_metrics':{str(k):anchor_metrics(d/'engine.log') for k,d in [('iq1s',base),('q4k',new)]}},indent=2))

if __name__=="__main__":main()
