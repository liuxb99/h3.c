#!/usr/bin/env python3
"""Test whether per-operator gain can explain the live original-weight gap."""
import argparse,importlib.util,json,math
from pathlib import Path
p=Path(__file__).resolve().parents[1]/"dot_r80/audit.py"
spec=importlib.util.spec_from_file_location("r80",p)
r80=importlib.util.module_from_spec(spec);spec.loader.exec_module(r80)
r=r80.ref
args=argparse.ArgumentParser(description=__doc__)
for x in ("early","late","probe","packed","original_index","adapter"):
    args.add_argument(x,type=Path)
a=args.parse_args()
inds=r80.pack_rows(a.probe,a.packed)
index=json.loads(a.original_index.read_text())["weight_map"]
adapter=r.Safetensor(a.adapter)
results={}
source_bytes=0
def fit(pairs):
    xy=sum(x*y for x,y in pairs)
    xx=sum(x*x for x,y in pairs)
    return max(.5,min(1.5,xy/max(xx,1e-20)))
def metrics(pairs,pred):
    x=[a for a,_ in pairs];y=[b for _,b in pairs]
    return r.compare(pred if pred is not None else x,y)
for (block,kind), rows in sorted(inds.items()):
    ids=sorted(rows)
    key=f"blocks.{block}.{r80.STAGES[kind]}.weight"
    source=r.Safetensor(a.original_index.parent/index[key])
    w=[source.row(key,r80.original_index(kind,j)) for j in ids]
    source_bytes+=source.n; source.f.close()
    lora_prefix=f"diffusion_model.{key[:-7]}"
    ka=lora_prefix+".lora_A.weight";kb=lora_prefix+".lora_B.weight"
    rank=adapter.header[ka]["shape"][0]; assert 1<=rank<=512
    A=[adapter.row(ka,j) for j in range(rank)]
    B=[adapter.row(kb,j) for j in ids]
    def evaluate(folder):
        act,_=r80.live_rows(folder/f"b{block}_k{kind}.rows",ids)
        pairs=[]; source_delta=[]; adapter_delta=[]
        for token,x,base,actual in act:
            q=[r.dot(x,y) for y in w]
            proj=[r.dot(x,t) for t in A]
            delta=[r.dot(proj,t) for t in B]
            goal=[r.rounding(value+d) for value,d in zip(q,delta)]
            pairs.extend(zip(actual,goal))
            source_delta.extend(b-a for a,b in zip(base,q))
            adapter_delta+=delta
        return pairs,source_delta,adapter_delta
    e,_,_=evaluate(a.early)
    l,q,lr=evaluate(a.late)
    gain=fit(e)
    # Fit each independent output column over eight real early rows. These
    # are probes, not production model operations or corrections.
    columns=[fit(e[j::len(ids)]) for j in range(len(ids))]
    global_result=metrics(l,[x*gain for x,_ in l])
    columns_result=metrics(l,[x*columns[i%len(ids)] for i,(x,_) in enumerate(l)])
    base=metrics(l,None)
    ratio=math.sqrt(sum(v*v for v in q)/max(sum(v*v for v in lr),1e-30))
    residual_alignment=sum(x*y for x,y in zip(q,lr))/max(math.sqrt(sum(v*v for v in q)*sum(v*v for v in lr)),1e-30)
    results[key]=dict(n=len(l),gain_fit_on_early=gain,held_late=base,
        held_operator_gain=global_result,held_sampled_column_gains=columns_result,
        quant_error_to_adapter_delta_rms_ratio=ratio,
        original_minus_quant_vs_adapter_cos=residual_alignment)
adapter.f.close()
print(json.dumps(dict(source_bytes=source_bytes,adapter_bytes=adapter.n,
  limits="one moving fixture, early knot fit, late knot holdout; no output was substituted into engine",
  operators=results),indent=2))
