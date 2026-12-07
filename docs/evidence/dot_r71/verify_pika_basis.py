import sys,struct,json,time,math
from pathlib import Path
base=Path(sys.argv[1])
names=["pika_h3_flex_ref2va_v1_bf16.safetensors","pika_h3_flex_ref2va_comfy_bf16.safetensors","pika_h3_flex_fl2va_v1_bf16.safetensors"]
def op(p):
 f=p.open("rb");n=struct.unpack("<Q",f.read(8))[0];d=json.loads(f.read(n));return f,n+8,d
packs=[op(base/n) for n in names]
A=sorted(k for k in set(packs[0][2]).intersection(packs[1][2]) if k.endswith(".lora_A.weight"))
assert len(A)>100,len(A)
def sample(entry,k):
 f,off,h=entry;t=h[k];a,b=t["shape"]
 assert t["dtype"]=="BF16" and b%256==0,(k,t)
 x=[]
 for j in range(8):
  i=j*(a-1)//7
  f.seek(off+t["data_offsets"][0]+i*b*2)
  raw=f.read(2*b); assert len(raw)==2*b
  f32=bytearray(4*b);f32[2::4]=raw[::2];f32[3::4]=raw[1::2]
  x.extend(struct.unpack('<%df'%b,f32))
 return x,b
def rot(xs):
 ys=list(xs)
 for i in range(0,len(ys),256):
  for step in [1,4,16,64]:
   for j in range(i,i+256,4*step):
    for k in range(j,j+step):
     a,b,c,d=[ys[k+l*step] for l in range(4)]
     v=a+b+c+d
     for l,x in enumerate((d,c,b,a)):ys[k+l*step]=v-2*x
 return [x/16 for x in ys]
def cos(a,b):
 return sum(x*y for x,y in zip(a,b))/math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))
assert max(abs(a-b) for a,b in zip(rot(rot(list(range(256)))),range(256)))<1e-6
t0=time.monotonic()
chosen=[k for k in A if any(".blocks.%d."%b in k for b in [0,25,49])]
if not chosen:chosen=A[::max(1,len(A)//12)][:12]
out=[]
for k in chosen:
 a,cols=sample(packs[0],k);b,_=sample(packs[1],k)
 r=rot(a)
 obj={"target":k,"sampled_rows":8,"columns":cols,"direct_cos":cos(a,b),"walsh_cos":cos(r,b)}
 if k in packs[2][2]:
  c,n=sample(packs[2],k)
  if cols==n:obj.update(fl2va_vs_ref_direct_cos=cos(c,a),fl2va_vs_ref_walsh_cos=cos(c,r))
 out.append(obj)
print(json.dumps({"asset_names":names,"metadata_keys":[list(q[2].get("__metadata__",{})) for q in packs],"samples":out,"seconds":time.monotonic()-t0},indent=2))
