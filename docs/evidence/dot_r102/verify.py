"""Check decoded container, chronology and hook coverage for the component run."""
import hashlib, json, pathlib, re, subprocess, sys
d=pathlib.Path(sys.argv[-1])
log=(d/'run.log').read_text(errors='replace')
meta=json.loads((d/'stream.json').read_text())['streams']
v,a=meta
assert (v['codec_name'],v['width'],v['height'],v['avg_frame_rate'],v['nb_read_frames'])==('h264',1344,768,'24/1','124')
assert (a['codec_name'],a['channels'],a['sample_rate'])==('aac',1,'32000')
windows=[tuple(map(int,g)) for g in re.findall(r'encoded chronological (\d+)/124 frames, window (\d+)',log)]
assert windows==[(17,1),(34,2),(51,3),(68,4),(85,5),(102,6),(119,7),(124,8)]
pcm=subprocess.check_output(['ffmpeg','-v','error','-i',str(d/'vae_component.mp4'),'-map','0:a:0','-acodec','pcm_s16le','-f','s16le','-'])
assert len(pcm)>0 and pcm.count(b'\x00')==len(pcm)
frames=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_frames','-show_entries','frame=best_effort_timestamp','-of','json',str(d/'vae_component.mp4')]))['frames']
pts=[int(f['best_effort_timestamp']) for f in frames]
assert len(pts)==124 and len(set(y-x for x,y in zip(pts,pts[1:])))==1 and pts[1]>pts[0]
psnr={int(fr):float(s) for fr,s in re.findall(r'frame (\d+) reference PSNR ([0-9.]+) dB',log)}
assert set(psnr)=={0,16,17,61,62,118,119,123}
assert (d/'health.before.json').read_bytes()==(d/'health.after.json').read_bytes()
resources=[tuple(map(int,f)) for f in re.findall(r'elapsed=(\d+) free=(\d+) rss_kib=(\d+) health=(\d+)',(d/'guard.log').read_text())]
assert resources and min(v[-1] for v in resources)==1
get=lambda pat:re.search(pat,log)[1]
out={'semantic_scope':'VAE encode from actual reference still, repeat latent, real Metal VAE decoder/mux. No DiT, no TE, no motion.',
  'width':1344,'height':768,'frames':124,'fps':24,'h264':True,'aac_silent':True,
  'windows_cumulative':windows, 'reference_psnr_db_before_mux':psnr,
  'wall_seconds':float(get(r'([0-9.]+) real\s+[0-9.]+ user')),
  'peak_rss_bytes':int(get(r'(\d+)\s+maximum resident set size')),
  'peak_footprint_bytes':int(get(r'(\d+)\s+peak memory footprint')),
  'rgb24_window_bytes':52641792,
  'decoder_estimated_buffers_bytes':int(get(r'admission: decoder buffers (\d+) bytes')),
  'sampled_2s_free_min_pct':min(v[1] for v in resources),
  'sampled_2s_peak_rss_kib':max(v[2] for v in resources),
  'strata_health_sha256':hashlib.sha256((d/'health.after.json').read_bytes()).hexdigest(),
  'swap_unchanged':(d/'swap.before.txt').read_bytes()==(d/'swap.after.txt').read_bytes(),
  'mp4_sha256':hashlib.sha256((d/'vae_component.mp4').read_bytes()).hexdigest()}
print(json.dumps(out,indent=2))
