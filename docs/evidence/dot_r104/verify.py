"""Container, resource and decoded frame evidence for the bounded attention arm."""
import pathlib,re,sys,hashlib,json,subprocess
d,old=map(pathlib.Path,sys.argv[1:3])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def one(p,tiled):
 l=(p/'engine.log').read_text(errors='replace')
 tile=re.search(r'\[h3-bounded-exact-sdpa\] Q tile=(\d+) K/V=(\d+) staging=(\d+) bytes',l)
 assert bool(tile)==tiled
 if tiled: assert tile.groups()==('192','705','5505024')
 assert 'minimax_h3_fl2va_pruned-IQ1_S.gguf' in l and 'pruned-Q4_K.gguf' not in l
 assert 'TE Q4 mappings dropped before DiT' in l and 'streaming RGB directly to MP4 (22 frames)' in l
 assert sha(p/'health.before.json')==sha(p/'health.after.json')
 v,a=json.loads((p/'ffprobe.json').read_text())['streams']
 assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'],v['nb_read_frames'],a['codec_name'])==('h264',256,256,'24/1','22','aac')
 rows=re.findall(r'free=(\d+) health=([01]) rss_kib=(\d+) elapsed=(\d+)',(p/'resource.log').read_text())
 assert rows and all(x[1]=='1' for x in rows)
 anchors=re.findall(r'\[h3-packed-anchor-audit\] step=(\d+) [^\n]*?cos_x0_first=([-+0-9.eE]+) cos_x0_shifted_ref=([-+0-9.eE]+)',l)
 assert [int(x[0]) for x in anchors]==list(range(6))
 wall=float(re.search(r'(\d+\.\d+) real\s+\d+\.\d+ user',l)[1])
 rss=int(re.search(r'(\d+)\s+maximum resident set size',l)[1])
 fp=int(re.search(r'(\d+)\s+peak memory footprint',l)[1])
 info={'MP4_sha256':sha(p/'matched.mp4'),'wall_s':wall,'max_rss_bytes':rss,'peak_footprint_bytes':fp,
  'min_system_free_pct':min(int(x[0]) for x in rows),'swap_unchanged':sha(p/'swap.before.txt')==sha(p/'swap.after.txt'),
  'Strata_sha256':sha(p/'health.after.json'),'cos_x0_first_and_shifted':[list(map(float,xy[1:])) for xy in anchors]}
 return info,subprocess.check_output(['ffmpeg','-v','error','-i',str(p/'matched.mp4'),'-map','0:v:0','-f','rawvideo','-pix_fmt','rgb24','-'])
t,b=one(d,True),one(old,False)
assert len(t[1])==len(b[1])==22*256*256*3
print(json.dumps({'bounded':t[0],'whole_graph_R101':b[0],'decoded_clip_RGB_exact':t[1]==b[1],
    'mean_pixel_abs_difference_255':sum(abs(a-b) for a,b in zip(t[1],b[1]))/len(t[1])},indent=2))
