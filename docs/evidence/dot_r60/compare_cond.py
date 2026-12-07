"""Compare existing H3C1 text-conditioning artifacts, not TE or model weights."""
import hashlib, json, math, struct, sys
from pathlib import Path

def parse(path):
    raw=path.read_bytes()
    offset=0
    def take(size):
        nonlocal offset
        if size<0 or offset+size>len(raw): raise ValueError("short H3C1")
        v=raw[offset:offset+size]
        offset+=size
        return v
    def u(fmt="I"): return struct.unpack("<"+fmt,take(struct.calcsize(fmt)))[0]
    def string():
        s=take(u())
        if not s.endswith(b"\0"): raise ValueError("unterminated H3C1 string")
        return s[:-1].decode()
    if take(4)!=b"H3C1" or u()!=2: raise ValueError("not H3C1 v2")
    meta={}
    for _ in range(u()):
        k=string()
        if k in meta: raise ValueError("duplicate metadata key")
        meta[k]=string()
    names=[]
    for _ in range(u()):
        name, dtype, dims=string(), u(), u()
        if dims not in (1,2): raise ValueError("invalid rank")
        shape=tuple(u("Q") for _ in range(dims))
        string()
        size=u("Q")
        names.append((name,dtype,shape,size))
    start=offset
    vals={}
    for name,dtype,shape,size in names:
        if name in vals: raise ValueError("duplicate tensor")
        vals[name]=(dtype,shape,take(size))
    blob=raw[start:offset]
    if take(1)!=b"\1" or take(32)!=hashlib.sha256(blob).digest() or offset!=len(raw):
        raise ValueError("corrupt payload digest")
    d,shape,data=vals["cond_text_values"]
    if d!=1 or len(shape)!=2 or math.prod(shape)*2!=len(data): raise ValueError("not BF16 text")
    floats=struct.unpack("<%sf"%(len(data)//2),b"".join(b"\0\0"+data[i:i+2] for i in range(0,len(data),2)))
    if any(not math.isfinite(v) for v in floats):raise ValueError("invalid conditioner")
    return meta, shape, floats, vals, hashlib.sha256(raw).hexdigest(), hashlib.sha256(blob).hexdigest()

def compare(a,b):
    dot=sum(x*y for x,y in zip(a,b))
    aa=sum(x*x for x in a)
    bb=sum(y*y for y in b)
    if not aa or not bb:raise ValueError("zero norm")
    return dict(cos=dot/math.sqrt(aa*bb), norm_ratio=math.sqrt(bb/aa),
                rms=math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a)))
paths=[Path(f) for f in sys.argv[1:]]
if len(paths)<2:raise SystemExit("compare_cond.py BASE Q4 [Q5 ...]")
records=[parse(p) for p in paths]
result={}
for path,x in zip(paths[1:],records[1:]):
    a=records[0]
    if a[1]!=x[1]:raise ValueError("different text shapes")
    if any(a[0].get(k)!=x[0].get(k) for k in ("prompt","negative_prompt","tokenizer_sha256")):
        raise ValueError("different prompts or tokenizer identity")
    w=a[1][0]
    if w!=5120:raise ValueError("unexpected text width, no automatic transpose")
    metrics=[compare(a[2][i:i+w],x[2][i:i+w]) for i in range(0,len(a[2]),w)]
    result[path.name]={"candidate_file_sha256":x[4],"candidate_payload_sha256":x[5],
       "baseline_file_sha256":a[4],"baseline_payload_sha256":a[5],"shape":a[1],
       "aux_tensor_identity":{k: a[3].get(k)==x[3].get(k) for k in (a[3].keys()|x[3].keys()) if k!="cond_text_values"},
       "aggregate":compare(a[2],x[2]),"row_cos_min":min(m["cos"] for m in metrics),"row_metrics":metrics}
print(json.dumps(result,indent=2,sort_keys=True))
