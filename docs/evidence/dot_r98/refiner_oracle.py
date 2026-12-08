#!/usr/bin/env python3
"""Bounded stage-local FL2VA text-refiner reference, using actual native taps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dot_r74"))
from compare_fc2 import Safetensor, buffer_b16, compare, dot, native_row, rounding

H, I, F, T, HEAD = 5376, 7168, 14336, 5120, 128


def load_packed(probe, gguf):
    z = subprocess.check_output([probe.resolve(),gguf,"--refiner"])
    assert z[:4] == b"H3P1" and len(z)<10<<20
    result, off = {}, 4
    while off < len(z):
        i,t,r,n=struct.unpack_from("<4I",z,off)
        assert i<2 and t<4 and n in (H,I,F)
        off+=16
        result.setdefault((i,t),{})[r]=struct.unpack_from(f"<{n}f",z,off)
        off+=4*n
    assert off==len(z) and len(result)==8
    return result, hashlib.sha256(z).hexdigest()


def run(root, index_path, lora_path, probe, gguf):
    index = json.loads(index_path.read_text())["weight_map"]
    cfg = json.loads(index_path.with_name("config.json").read_text())
    assert (cfg["hidden_size"], cfg["num_attention_heads"] * cfg["attention_head_dim"],
            cfg["ffn_hidden_size"], cfg["text_dim"]) == (H, I, F, T)
    model_path = index_path.parent / index["condition_proj.weight"]
    dense, adapter = Safetensor(model_path), Safetensor(lora_path)
    taps, digests, metrics = {}, {}, {}
    packed, packed_sha = load_packed(probe,gguf)

    # A single read per small native tensor; sample rows by seeking.
    def row(tag, width, n):
        if tag not in taps:
            p, = root.glob(tag + "_*x*_bf16.raw")
            m = re.fullmatch(re.escape(tag) + r"_(\d+)x(\d+)_bf16\.raw", p.name)
            assert m and int(m[2]) == width and p.stat().st_size == int(m[1]) * width * 2, p
            with p.open("rb") as fh:
                digests[tag] = hashlib.file_digest(fh, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(fh.read()).hexdigest()
            taps[tag] = (p.open("rb"), int(m[1]), width)
        fh, rows, cols = taps[tag]
        assert cols == width and n < rows
        return native_row(fh, width, n)

    def vector(name):
        assert index_path.parent / index[name] == model_path
        t = dense.header[name]
        n, = t["shape"]
        b = t["data_offsets"]
        assert t["dtype"] == "BF16"
        dense.f.seek(dense.off+b[0])
        raw = dense.f.read(b[1]-b[0])
        assert len(raw) == n * 2
        dense.n += len(raw)
        return buffer_b16(raw)

    def emit(label, pairs):
        a, b = map(list, zip(*pairs))
        metrics[label] = {**compare(a, b), "exact": sum(x == y for x, y in zip(a, b))}

    def rmsnorm(xs, w, eps):
        scale = 1/math.sqrt(dot(xs, xs)/len(xs)+eps)
        return [rounding(x*scale*y) for x, y in zip(xs, w)]

    def silu(x):
        return x / (1+math.exp(-x)) if x >= 0 else x * math.exp(x) / (1+math.exp(x))

    row("e1_text_source", T, 0)
    rows = taps["e1_text_source"][1]
    chosen = sorted(set([0, rows//9, rows//4, rows//2, 3*rows//4, rows-2, rows-1]))
    channels = [j*(H-1)//31 for j in range(32)]
    b = vector("condition_proj.bias")
    W = {j: dense.row("condition_proj.weight", j) for j in channels}
    emit("condition_proj_vs_original_no_token_encoder_assumption",
         [(row("e1_after_cond", H, k)[j], rounding(dot(row("e1_text_source", T, k), W[j])+b[j]))
          for k in chosen for j in channels])
    for i in range(2):
        p, w = f"rb{i}_", f"token_refiner.blocks.{i}."
        x = "e1_after_cond" if i == 0 else "e1_after_refiner0"
        n1, n2 = vector(w+"norm1.weight"), vector(w+"norm2.weight")
        qw, kw = vector(w+"attn.q_norm.weight"), vector(w+"attn.k_norm.weight")
        heads = (0, 7, 16, 31, 47, 55)
        for tag, inp, v in (("norm1", x, n1), ("norm2", p+"resid", n2)):
            emit(p+tag, [(z, r) for k in chosen
                        for z, r in zip(row(p+tag,H,k), rmsnorm(row(inp,H,k), v, cfg["norm_eps"]))])
        qkv_err, aerr, verr = [], [], []
        for j in heads:
            a, b = j*HEAD, (j+1)*HEAD
            Q = [row(p+"q",I,k)[a:b] for k in chosen]
            K = [row(p+"k",I,k)[a:b] for k in range(rows)]
            V = [row(p+"v",I,k)[a:b] for k in range(rows)]
            for l,k in enumerate(chosen):
                raw = row(p+"qkv",3*I,k)
                qkv_err += list(zip(Q[l], rmsnorm(raw[a:b],qw,cfg["qk_norm_eps"])))
                qkv_err += list(zip(K[k], rmsnorm(raw[I+a:I+b],kw,cfg["qk_norm_eps"])))
                verr += list(zip(V[k], raw[2*I+a:2*I+b]))
                scores = [dot(Q[l],v)/math.sqrt(HEAD) for v in K]
                m = max(scores)
                prob = [math.exp(w-m) for w in scores]
                total = math.fsum(prob)
                ex = [rounding(dot(prob,c)/total) for c in zip(*V)]
                aerr += list(zip(row(p+"sdpa",I,k)[a:b], ex))
        emit(p+"qk_plain_thirds_rms", qkv_err)
        emit(p+"v_plain_thirds", verr)
        emit(p+"attention_from_live_qkv", aerr)
        for dest, left, right in (("resid",x,p+"outproj"), ("output",p+"resid",p+"fc2")):
            emit(p+dest, [(z,rounding(a+b)) for k in chosen
                           for z,a,b in zip(row(p+dest,H,k),row(left,H,k),row(right,H,k))])
        mlp = [j*(F-1)//511 for j in range(512)]
        good, flip, double_round = [],[],[]
        for k in chosen:
            zz, g = row(p+"fc1",2*F,k), row(p+"activated",F,k)
            for j in mlp:
                a,b = zz[j],zz[F+j]
                good.append((g[j],rounding(silu(a)*b)))
                flip.append((g[j],rounding(silu(b)*a)))
                double_round.append((g[j],rounding(rounding(silu(a))*b)))
        emit(p+"activation_gate_first",good)
        emit(p+"activation_swapped_negative_control",flip)
        emit(p+"activation_gate_first_intermediate_bf16",double_round)
        # Compare bounded original-weight projections plus exact deployed LoRA,
        # holding each projection input at the captured native activation.
        for t, (s, act, out, ni, no, remap) in enumerate((
            ("attn.qkv_proj","norm1","qkv",H,3*I,
             lambda j: (j%I//HEAD*3+j//I)*HEAD+j%HEAD),
            ("attn.out_proj","sdpa","outproj",I,H,lambda j:j),
            ("mlp.fc1","norm2","fc1",H,2*F,lambda j:j),
            ("mlp.fc2","activated","fc2",F,H,lambda j:j))):
            key=w+s+".weight"
            ak,bk=(f"diffusion_model.{w+s}.lora_{ab}.weight" for ab in ("A","B"))
            r=adapter.header[ak]["shape"][0]
            assert 0<r<=512
            PP=packed[i,t]
            rr=sorted(PP)[::2]
            AA=[adapter.row(ak,j) for j in range(r)]
            BB={j:adapter.row(bk,j) for j in rr}
            packed_pairs, observed = [], []
            for k in chosen:
                u,y=row(p+act,ni,k),row(p+out,no,k)
                d=[dot(u,z) for z in AA]
                deltas={j:dot(d,BB[j]) for j in rr}
                observed.append((u,y,deltas))
                packed_pairs.extend((y[j],rounding(dot(u,PP[j])+deltas[j])) for j in rr)
            emit(p+s+"_vs_decoded_iq1_s_plus_local_adapter",packed_pairs)
            layouts=[("source_contract",remap)]
            if t==0:
                layouts.append(("same_file_negative_control",lambda j:j))
            if t==2:
                layouts.append(("swapped_half_negative_control",lambda j:(j+F)%(2*F)))
            for name,rem in layouts:
                WW={j:dense.row(key,rem(j)) for j in rr}
                pairs=[]
                for u,y,deltas in observed:
                    pairs.extend((y[j],rounding(dot(u,WW[j])+deltas[j])) for j in rr)
                emit(p+s+"_"+name+"_vs_original_plus_local_adapter",pairs)
                sums = [0.0,0.0,0.0]
                for j in rr:
                    a,b=PP[j],WW[j]
                    sums[0]+=dot(a,a); sums[1]+=dot(b,b); sums[2]+=dot(a,b)
                xx,yy,xy=sums
                metrics[p+s+"_"+name+"_weight_rows"]={"n":len(rr)*ni,
                  "cos":xy/math.sqrt(xx*yy),"rel_l2":math.sqrt(max(0,xx+yy-2*xy)/yy)}
    finalw=vector("token_refiner.final_norm.weight")
    emit("final_rms",[(z,t) for k in chosen for z,t in zip(row("e1_after_finalnorm",H,k),
            rmsnorm(row("e1_after_refiner1",H,k),finalw,cfg["final_norm_eps"]))])
    for fh, *_ in taps.values():
        fh.close()
    dense.f.close()
    adapter.f.close()
    return {"native_input_rows":rows,"chosen_rows":chosen,
            "dense_payload_bytes":dense.n,"adapter_payload_bytes":adapter.n,
            "metrics":metrics,"tap_sha256":digests,"packed_rows_sha256":packed_sha}

def main():
    p=argparse.ArgumentParser()
    for name in ("root","dense_index","lora","probe","gguf"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    print(json.dumps(run(a.root,a.dense_index,a.lora,a.probe,a.gguf),indent=2))

if __name__=="__main__":
    main()
