"""File-format and resource checks for actual matched 124-frame DiT and a 22f control."""
import hashlib, json, pathlib, re, subprocess, sys
out,old=map(pathlib.Path,sys.argv[1:3])
def sha64(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def get(log,p):return re.search(p,log)[1]
def find(log,pattern):return re.findall(pattern,log)
def run(d,count):
 log=(d/'engine.log').read_text(errors='replace')
 stream=json.loads((d/'ffprobe.json').read_text())['streams']
 v,a=stream
 assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'],v['nb_read_frames'],a['codec_name'])==('h264',256,256,'24/1',str(count),'aac')
 assert int(a['nb_read_frames'])>0
 anchor=[(int(i),float(x),float(y)) for i,x,y in find(log,r'\[h3-packed-anchor-audit\] step=(\d+) [^\n]*?cos_x0_first=([-+0-9.eE]+) cos_x0_shifted_ref=([-+0-9.eE]+)')]
 assert [a[0] for a in anchor]==list(range(6))
 assert 'minimax_h3_fl2va_pruned-IQ1_S.gguf' in log and 'pruned-Q4_K.gguf' not in log
 assert 'TE Q4 mappings dropped before DiT' in log
 assert 'streaming RGB directly to MP4 ('+str(count)+' frames)' in log
 res=[tuple(map(int,a)) for a in find((d/'resource.log').read_text(),r'free=(\d+) health=([01]) rss_kib=(\d+) elapsed=(\d+)')]
 assert res and all(q[1]==1 for q in res)
 assert sha64(d/'health.before.json')==sha64(d/'health.after.json')
 pts=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp','-of','json',str(d/'matched.mp4')]))['frames']
 p=[int(f['best_effort_timestamp']) for f in pts]
 assert len(p)==count and p[1]>p[0] and len(set(b-a for a,b in zip(p,p[1:])))==1
 return {'mp4_sha256':sha64(d/'matched.mp4'),'frames':count,'fps':24,'aac':True,
         'wall_seconds':float(get(log,r'(\d+\.\d+) real\s+\d+\.\d+ user')),
         'peak_rss_bytes':int(get(log,r'(\d+)\s+maximum resident set size')),
         'peak_footprint_bytes':int(get(log,r'(\d+)\s+peak memory footprint')),
         'minimum_free_pct':min(r[0] for r in res),
         'sampled_rss_peak_kib':max(r[2] for r in res),
         'health_sha256':sha64(d/'health.after.json'),
         'swap_unchanged':sha64(d/'swap.before.txt')==sha64(d/'swap.after.txt'),
         'sequential_steps_anchor_vs_shifted_cosines':anchor}
short,long=run(old,22),run(out,124)
log=(out/'engine.log').read_text(errors='replace')
m=re.search(r'row-admission\] packed=(\d+) cap=(\d+) video=(\d+) audio=(\d+) text=(\d+) image_cond=(\d+)',log)
assert m and all(int(i) for i in m.groups()) and m[1]=='2965' and m[2]=='3100'
long['layout']={k:int(v) for k,v in zip(('all_rows','row_cap','video','audio','text','image_condition'),m.groups())}
print(json.dumps({'new_124f_iq1s':long,'r101_22f_iq1s':short},indent=2))
