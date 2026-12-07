#!/usr/bin/env python3
"""Verify the MiniMax-H3 NVFP4-AWQ text-encoder quantisation semantics.

The released ``qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`` stores, per linear,
``weight`` (U8, two E2M1 codes per byte, high nibble first), ``weight_scale``
(F8_E4M3 in the cuBLAS 128x4 blocked layout), ``weight_scale_2`` (F32 scalar)
and optionally ``pre_quant_scale`` (BF16, one value per *input* channel, the AWQ
smoothing factor).

Decode rule (verified against the bf16 text encoder as an oracle):

    W[r, c] = e2m1(code) * weight_scale[r, c // 16] * weight_scale_2
              * pre_quant_scale[c]            (when present)

Note the multiplication by ``pre_quant_scale``: the file stores ``W / s`` (the
AWQ-smoothed weight), so multiplying by ``s`` recovers the deployable weight and
NO runtime input scaling is needed.

Usage:  uv run --with numpy python3 tools/probe_nvfp4_te.py
"""
import json
import os
import struct
import sys

import numpy as np

NVFP4 = "/Volumes/SSD2T/models/MiniMax-H3-comfy-int8/" \
         "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
TE_DIR = "/Volumes/SSD2T/models/MiniMaxAI/MiniMax-H3/FL2VA/text_encoder"
BLOCK = 16
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6,
                 -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def header(path):
    with open(path, "rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(size)), 8 + size


def raw(path, header_, base, name):
    info = header_[name]
    begin, end = info["data_offsets"]
    with open(path, "rb") as stream:
        stream.seek(base + begin)
        return stream.read(end - begin), info


def f8_e4m3(payload, shape):
    bits = np.frombuffer(payload, dtype=np.uint8).astype(np.uint32)
    sign = (bits >> 7) & 1
    exponent = (bits >> 3) & 0xF
    mantissa = bits & 7
    out = np.zeros(exponent.shape, dtype=np.float32)
    normal = exponent != 0
    out[normal] = np.ldexp(1.0 + mantissa[normal] / 8.0,
                           exponent[normal].astype(np.int32) - 7)
    subnormal = (exponent == 0) & (mantissa != 0)
    out[subnormal] = mantissa[subnormal].astype(np.float32) * (2.0 ** -9)
    out[sign == 1] = -out[sign == 1]
    return out.reshape(shape)


def from_blocked(blocked, rows, cols):
    """Inverse of comfy_kitchen.float_utils.to_blocked (cuBLAS tile layout)."""
    row_blocks = -(-rows // 128)
    col_blocks = -(-cols // 4)
    padded_rows, padded_cols = row_blocks * 128, col_blocks * 4
    step = blocked.reshape(-1, 32, 16)
    step = step.reshape(-1, 32, 4, 4).transpose(0, 2, 1, 3)
    step = step.reshape(row_blocks, col_blocks, 4, 32, 4)
    step = step.reshape(row_blocks, col_blocks, 128, 4)
    return step.transpose(0, 2, 1, 3).reshape(padded_rows, padded_cols)[
        :rows, :cols]


def bf16(payload, shape):
    return (np.frombuffer(payload, dtype=np.uint16).astype(np.uint32) << 16) \
        .view(np.float32).reshape(shape)


def dequant(path, header_, base, name):
    payload, info = raw(path, header_, base, name + ".weight")
    rows, packed = info["shape"]
    cols = packed * 2
    codes = np.frombuffer(payload, dtype=np.uint8).reshape(rows, packed)
    low, high = codes & 0x0F, codes >> 4
    values = np.empty((rows, packed, 2), dtype=np.float32)
    values[:, :, 0] = E2M1[high]
    values[:, :, 1] = E2M1[low]
    values = values.reshape(rows, cols)

    scale_payload, scale_info = raw(path, header_, base, name + ".weight_scale")
    scales = f8_e4m3(scale_payload, tuple(scale_info["shape"]))
    scale2 = np.frombuffer(raw(path, header_, base,
                               name + ".weight_scale_2")[0],
                           dtype=np.float32)[0]
    scales = from_blocked(scales, scale_info["shape"][0],
                          scale_info["shape"][1])
    weight = values.reshape(rows, cols // BLOCK, BLOCK) * \
        (scales.reshape(rows, cols // BLOCK, 1) * scale2)
    weight = weight.reshape(rows, cols)
    if name + ".pre_quant_scale" in header_:
        payload, info = raw(path, header_, base, name + ".pre_quant_scale")
        weight = weight * bf16(payload, tuple(info["shape"]))
    return weight


def cosine(left, right):
    return float((left * right).sum() /
                 np.sqrt((left ** 2).sum() * (right ** 2).sum()))


def main():
    quant_header, quant_base = header(NVFP4)
    quant_header.pop("__metadata__", None)
    index = json.load(open(os.path.join(TE_DIR,
                                        "model.safetensors.index.json")))
    weight_map = index["weight_map"]
    # The engine names the TE rows "model.layers.N..." while the released
    # bf16 text-encoder shards carry the language-model prefix.
    probes = ["layers.0.mlp.down_proj.weight",
              "layers.0.self_attn.q_proj.weight",
              "layers.0.self_attn.k_proj.weight",
              "layers.0.self_attn.v_proj.weight",
              "layers.0.self_attn.o_proj.weight",
              "layers.0.mlp.up_proj.weight",
              "layers.0.mlp.gate_proj.weight"]
    ok = True
    for suffix in probes:
        name = "model." + suffix[: -len(".weight")]
        weight = dequant(NVFP4, quant_header, quant_base, name)
        shard_key = next(key for key in weight_map
                         if key.endswith(suffix) and "language_model" in key)
        shard = os.path.join(TE_DIR, weight_map[shard_key])
        shard_header, shard_base = header(shard)
        payload, info = raw(shard, shard_header, shard_base, shard_key)
        reference = bf16(payload, tuple(info["shape"]))
        score = cosine(weight, reference)
        # 4-bit error is matrix-dependent: the AWQ-smoothed down_proj and the
        # attention projection verify the layout exactly (>0.98); an
        # unsmoothed, outlier-heavy MLP matrix lands around 0.95-0.96, which is
        # still far above the 0.80/0.89 that the wrong (plain / naive-blocked)
        # scale layouts produced.
        verdict = "PASS" if score > 0.95 else "FAIL"
        ok = ok and score > 0.95
        print(f"{suffix:40s} cos {score:.6f}  {verdict}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
