import json, statistics, subprocess, sys
p=sys.argv[1]
w,h=112,64
raw=subprocess.check_output(['ffmpeg','-v','error','-i',p,'-map','0:v:0','-vf',f'scale={w}:{h}','-f','rawvideo','-pix_fmt','gray','-'])
assert len(raw)%(w*h)==0
frames=[raw[i:i+w*h] for i in range(0,len(raw),w*h)]
print(json.dumps({'decoded_frames':len(frames),'analysis_dimensions':[w,h],
 'gray_sd_by_frame':[round(statistics.pstdev(x),3) for x in frames],
 'adjacent_absmean':[round(sum(abs(p-q) for p,q in zip(x,y))/len(x),3) for x,y in zip(frames,frames[1:])],
 'duplicates':sum(x==y for x,y in zip(frames,frames[1:]))},indent=2))
