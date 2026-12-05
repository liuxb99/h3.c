#!/usr/bin/env python3
"""R02 text-embedding compare: sd-cli cond.c_crossattn dump (ggml dims 5120x22)
vs h3 e1_text_source (22x5120 bf16). Tries both orientations; reports cosine."""
import array, math, struct, sys

def rd_f32(p):
    b = open(p, 'rb').read()
    a = array.array('f'); a.frombytes(b[: len(b) // 4 * 4])
    return list(a)

def rd_bf16(p):
    b = open(p, 'rb').read()
    a = array.array('H'); a.frombytes(b[: len(b) // 2 * 2])
    return [struct.unpack('f', bytes((u & 0xFF, u >> 8, 0, 0)))[0] for u in a]

def row_cos(a, b, n, stride_a, stride_b, off_a=0, off_b=0):
    res = []
    for i in range(n):
        ao, bo = i * stride_a + off_a, i * stride_b + off_b
        num = na = nb = 0.0
        for k in range(5120):
            x, y = a[ao + k], b[bo + k]
            num += x * y; na += x * x; nb += y * y
        res.append(round(num / (math.sqrt(na) * math.sqrt(nb) + 1e-30), 4))
    return res

sd_path = sys.argv[1] if len(sys.argv) > 1 else '/Volumes/SSD2T/tmp/h3_r02_dumps/taps_oracle2/text_emb_crossattn_5120_22_f32.raw'
h3_path = sys.argv[2] if len(sys.argv) > 2 else None
sd = rd_f32(sd_path)
print('sd crossattn elems', len(sd))
if h3_path:
    h = rd_bf16(h3_path)
    print('h3 text elems', len(h))
    # orientation A: sd stored c-major fastest (5120 first dim) => token i at offset i*5120
    a = row_cos(sd, h, 22, 5120, 5120)
    print('row cos (sd token-major 5120x22 vs h3 row-major 22x5120):', a)
    # orientation B: sd is 5120x22 = token dim first: token i col stride 22*?  try transpose
    b = []
    for i in range(22):
        num = na = nb = 0.0
        for k in range(5120):
            x, y = sd[k * 22 + i], h[i * 5120 + k]
            num += x * y; na += x * x; nb += y * y
        b.append(round(num / (math.sqrt(na) * math.sqrt(nb) + 1e-30), 4))
    print('row cos (sd transposed):', b)
