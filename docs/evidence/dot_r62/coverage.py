"""R62: verify runtime coverage and compute simple decoded-frame continuity."""
import collections,hashlib,json,math,re,statistics,subprocess,sys
from pathlib import Path
root=Path(sys.argv[1]);video=root/'all-pika-pilot.mp4'
log=(root/'engine.log').read_text(errors='replace')
assert (root/'engine.exit').read_text().strip()=='0'
header=re.search(r'validated (\d+) adapter pairs on resident IQ1_S, identity rows',log)
assert header and '[H3_GGUF_MODEL]' in log
rows=re.findall(r'\[h3-packed-lora-probe\] (\S+) tokens=(\d+) rank=(\d+) delta_rms=([0-9.e+-]+) sec=([0-9.]+)',log)
assert rows
counts=collections.Counter(r[0] for r in rows)
amp=[float(x[3]) for x in rows]
ref={k:v for k,v in counts.items() if not k.startswith('blocks.')}
blocks={k:v for k,v in counts.items() if k.startswith('blocks.')}
diffmd5=(root/'all-pika.framemd5').read_text()
commands=['ffmpeg','-v','error','-i',str(video),'-map','0:v:0','-vf','scale=112:64:flags=area,format=gray','-f','rawvideo','-']
raw=subprocess.check_output(commands)
w=112*64
assert len(raw)%w==0
frames=[raw[i:i+w] for i in range(0,len(raw),w)]
fields={'decoded_frames':len(frames),'adjacent_gray_mae_0_255':[sum(abs(a-b) for a,b in zip(x,y))/w for x,y in zip(frames,frames[1:])]}
result={'header_validated_pairs':int(header.group(1)),'runtime_distinct_pairs':len(counts),
  'core_distinct_pairs':len(blocks),'refiner_distinct_pairs':len(ref),'core_calls_per_target_histogram':dict(collections.Counter(blocks.values())),
  'refiner_calls_per_target_histogram':dict(collections.Counter(ref.values())),
  'total_updates':len(rows),'rank_histogram':dict(collections.Counter(int(x[2]) for x in rows)),
  'delta_rms_min_max':[min(amp),max(amp)], 'summed_adapter_stage_s':sum(float(i[4]) for i in rows),
  'video_sha256':hashlib.file_digest(video.open('rb'),'sha256').hexdigest(),
  'frames':fields,'observed_source_only':True}
bytes_=(json.dumps(result,indent=2)+'\n').encode()
assert all(math.isfinite(x) and x>=0 for x in amp)
(root/'coverage.json').write_bytes(bytes_)
print(bytes_.decode())
