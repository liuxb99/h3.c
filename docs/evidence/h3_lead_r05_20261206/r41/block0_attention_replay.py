#!/usr/bin/env python3
"""R41: replay sd.cpp's block-0 attention (TransformerBlock.forward, attention
part) from the MATCHED hidden_in, using the GGUF weights, plain-thirds QKV,
oracle adaln semantics; compare the TEXT rows' residual against the oracle's
block0_attn_out tap. Knobs: attention scale (1/128 vs 1/sqrt128) and the text
segment's modality tag (0/1/2)."""
import numpy as np, math, sys

W = "/Volumes/SSD2T/tmp/h3_r41_weights"
E = "/Volumes/SSD2T/tmp/h3_r41_engine_a2"
O = "/Volumes/SSD2T/tmp/h3_r41_oracle_bprime"
HID, TOK, HEADS, HDIM, FFN = 5376, 22, 56, 128, 14336
INNER = HEADS * HDIM
ROWS = 920

def bf16_arr(p):
    d = np.fromfile(p, dtype=np.uint16)
    s = np.where(d & 0x8000, -1.0, 1.0).astype(np.float64)
    e = ((d >> 7) & 0xff).astype(np.int64); m = (d & 0x7f).astype(np.float64)
    return np.where(e == 0, s * m * 2.0**-133, s * (1 + m/128.0) * np.power(2.0, (e-127).astype(np.float64)))

def f32_arr(p):
    return np.fromfile(p, dtype=np.float32).astype(np.float64)

# joint rows: engine order [text 0..21, audio 22..151, video 152..919]
eng_hidden = bf16_arr(f"{E}/b0_s0_hidden_in_920x5376_bf16.raw").reshape(ROWS, HID)
# oracle row order [text, video, audio]
hidden = np.concatenate([eng_hidden[0:22], eng_hidden[152:920], eng_hidden[22:152]], axis=0)

# weights
norm1_w = f32_arr(f"{W}/blocks_0_norm1_weight.f32.raw")
qkv_w   = f32_arr(f"{W}/blocks_0_attn_qkv_proj_weight.f32.raw").reshape(INNER*3, HID)
out_w   = f32_arr(f"{W}/blocks_0_attn_out_proj_weight.f32.raw").reshape(HID, INNER)
qn      = f32_arr(f"{W}/blocks_0_attn_q_norm_weight.f32.raw")
kn      = f32_arr(f"{W}/blocks_0_attn_k_norm_weight.f32.raw")
t_table = f32_arr(f"{W}/adaln_t_table.f32.raw").reshape(1025, 8)
apw     = f32_arr(f"{W}/blocks_0_adaln_proj_linear_weight.f32.raw").reshape(96768, 8)
apb     = f32_arr(f"{W}/blocks_0_adaln_proj_linear_bias.f32.raw")

# rope: engine's tables at scale 1.0, rows in ENGINE order -> remap to oracle order
ct = f32_arr(f"{E}/b0_rope_cos_table_920x48_f32.raw").reshape(ROWS, 48)
st = f32_arr(f"{E}/b0_rope_sin_table_920x48_f32.raw").reshape(ROWS, 48)
cos_t = np.concatenate([ct[0:22], ct[152:920], ct[22:152]], axis=0)
sin_t = np.concatenate([st[0:22], st[152:920], st[22:152]], axis=0)

# adaln mods at t=0: curve index 0 -> t_emb = table row 0
t_emb = t_table[0]                       # (8,)
mods = t_emb @ apw.T + apb               # (96768,) = one timestep row
mods = mods.reshape(3, 32256)            # 3 modality slots x (6 gates * 5376)
def gates(slot):
    g = mods[slot].reshape(6, HID)
    return g  # [shift, scale, gate, ...] per modulate(row, 0, 1)

target = f32_arr(f"{O}/mid_step1_block0_attn_out_5376_22_f32.raw").reshape(22, HID)

def rmsnorm(x, g, eps):
    ss = np.mean(x*x, axis=-1, keepdims=True)
    return x * (1.0/np.sqrt(ss + eps)) * g

def head_rms(v, g, eps):
    v2 = v.reshape(-1, HEADS, HDIM)
    ss = np.mean(v2*v2, axis=-1, keepdims=True)
    return (v2 * (1.0/np.sqrt(ss+eps)) * g).reshape(v.shape)

def run(text_slot, audio_slot, video_slot, scale, eps=1e-5):
    slots = np.array([text_slot]*22 + [video_slot]*768 + [audio_slot]*130)
    sh = np.stack([gates(s)[0] for s in slots])
    sc = np.stack([gates(s)[1] for s in slots])
    n = np.stack([rmsnorm(hidden[i], norm1_w, eps) for i in range(ROWS)])
    h = n * (1.0 + sc) + sh
    qkv = h @ qkv_w.T
    q = head_rms(qkv[:, :INNER], qn, eps)
    k = head_rms(qkv[:, INNER:2*INNER], kn, eps)
    v = qkv[:, 2*INNER:]
    # rope: half-split pairing, dims 0..95 rotated (96 rope dims), 96..127 pass
    def rope_apply(x):
        out = x.copy().reshape(ROWS, HEADS, HDIM)
        a = x.reshape(ROWS, HEADS, HDIM)
        for d in range(48):
            c = cos_t[:, d:d+1]        # (ROWS,1)
            s = sin_t[:, d:d+1]
            x0 = a[:, :, d]; x1 = a[:, :, d+48]
            out[:, :, d]   = x0*c - x1*s
            out[:, :, d+48] = x0*s + x1*c
        return out.reshape(ROWS, INNER)
    q = rope_apply(q); k = rope_apply(k)
    att = np.zeros((ROWS, HEADS, HDIM))
    for hh in range(HEADS):
        logits = q.reshape(ROWS,HEADS,HDIM)[:,hh,:] @ k.reshape(ROWS,HEADS,HDIM)[:,hh,:].T * scale
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits); w /= w.sum(axis=1, keepdims=True)
        att[:, hh, :] = w @ v.reshape(ROWS,HEADS,HDIM)[:,hh,:]
    proj = att.reshape(ROWS, INNER) @ out_w.T
    resid = hidden + proj * np.stack([gates(s)[2] for s in slots])
    return resid

for scale, sname in ((1.0/128.0, "1/128"), (1.0/math.sqrt(128.0), "1/sqrt128")):
    for text_slot in (0, 1, 2):
        r = run(text_slot, 1, 0, scale)   # audio slot guess 1, video 0
        c = float(r[0:22].reshape(-1) @ target.reshape(-1) /
                  (np.linalg.norm(r[0:22]) * np.linalg.norm(target)))
        print(f"scale={sname} text_slot={text_slot}: block0 attn text-residual vs oracle cos={c:.6f}")
        sys.stdout.flush()
