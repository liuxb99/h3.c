#!/usr/bin/env python3
"""R03-D: honest unified-memory accounting for MiniMax-H3 on Apple Silicon.

This calculator models the *current* h3-metal engine (h3.c) at a requested
canvas/frame count and then applies one optimisation at a time.  Every
constant that comes from source is annotated with ``file:line`` in the h3.c
worktree.  Numbers that cannot be measured off-device are labelled ESTIMATE
and every row says whether a Mac ``--profile`` run is still required.

It deliberately contains no CUDA/VRAM numbers: Apple Silicon uses unified
memory shared with the CPU, and a discrete-GPU VRAM peak is not a Metal
unified-memory requirement (R03_BRIEF.md honesty rule 3).

Usage:
    python3 tools/r03_memory_calculator.py                 # baseline report
    python3 tools/r03_memory_calculator.py --ram 256
    python3 tools/r03_memory_calculator.py --csv docs/spark/R03_MEMORY_TABLES.csv
    python3 tools/r03_memory_calculator.py --calibrate
    python3 tools/r03_memory_calculator.py --sensitivity
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import asdict, dataclass, field
from typing import Iterable

# ---------------------------------------------------------------------------
# Source constants (h3.c worktree, branch spark/r03/d at 8974cc0)
# ---------------------------------------------------------------------------

# h3_dit.c:15-24
HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
INNER = HEADS * HEAD_DIM          # 7168
FFN = 14336
VIDEO_CHANNELS = 24
VIDEO_PATCH = 96                 # 4 * 24
AUDIO_CHANNELS = 32
AUDIO_STREAMS = 2
TEXT_DIM = 5120
DIT_BLOCKS = 50                  # h3_dit_schedule.h:11

# h3_host.h:11 and h3_host.c:13-45
VAE_SPATIAL_RATIO = 16
PATCH_H = 2
PATCH_W = 2
PIXEL_FRAMES_PER_CHUNK = 17
LATENT_FRAMES_PER_CHUNK = 5
LATENT_PREFIX_FRAMES = 2
FPS = 24
AUDIO_LATENT_FPS = 40

# h3_video_vae.c:14-30
VAE_CHUNK_LATENT_TIME = 7
VAE_HIDDEN = 2048
VAE_HEADS = 32
VAE_HEAD_DIM = 64
VAE_INNER = VAE_HEADS * VAE_HEAD_DIM   # 2048
VAE_FFN = 8192
VAE_LAYERS = 36
VAE_SUFFIX = 5
VAE_OUTPUT_PATCH = 3 * 4 * 16 * 16
VAE_TILE_FLOOR = 256
VAE_TILE_CEIL = 320
VAE_TILE_OVERLAP_MIN = 64

# h3_text_encoder.c:13-23
TEXT_LAYERS = 50
TEXT_VOCAB = 151936
TEXT_HIDDEN = 5120
TEXT_INTERMEDIATE = 25600
TEXT_QUERY_HEADS = 64
TEXT_KV_HEADS = 8
TEXT_HEAD_DIM = 128
TEXT_QUERY_DIM = TEXT_QUERY_HEADS * TEXT_HEAD_DIM   # 8192
TEXT_KV_DIM = TEXT_KV_HEADS * TEXT_HEAD_DIM         # 1024

# h3_audio_vae.c:13-24
AUDIO_LATENT_CHANNELS = 32
AUDIO_LATENT_DIM = 2048
AUDIO_DECODER_DIM = 1024
AUDIO_STAGES = 7
AUDIO_RESBLOCKS = 3
AUDIO_RESIDUAL_PAIRS = 3
AUDIO_UPSAMPLE_RATES = (5, 5, 2, 2, 2, 2, 2)

# h3_dit_schedule.h:8-10 and h3_dit_schedule.c:262-309
DIT_TIME_DIM = 2688
DIT_MODALITIES = 3
DIT_ADALN_SLOTS = 6
DIT_BLOCK_OUTPUT = DIT_MODALITIES * DIT_ADALN_SLOTS * HIDDEN   # 96768
DIT_FINAL_OUTPUT = DIT_MODALITIES * 2 * HIDDEN                 # 32256

# Spark sliding-window KV policy: sparkstreamer/backends/minimax_h3/
# sgf_attention.py:24-37 (history = max(0, chunk-5) .. chunk-1, cache keeps 5).
KV_WINDOW_CHUNKS = 5

# Published / measured calibration points from README.md
README_DIT_BF16_TENSOR_GIB = 36.4        # README.md:716-717
README_DIT_INT8_TENSOR_GIB = 25.9        # README.md:716-717
README_512_E2E_PEAK_GB = 40.1            # README.md:687-689
README_SSD_SLOT_GIB = 2.0                # README.md:144-145 (512 square)
README_VAE_WEIGHT_GIB = 9.0              # h3_video_vae.c:532-534 comment

GIB = 1024.0 ** 3
GB = 1000.0 ** 3


def gib(value: float) -> float:
    return value / GIB


def gb(value: float) -> float:
    return value / GB


def ceil_div(a: int, b: int) -> int:
    return -(-a // b)


# ---------------------------------------------------------------------------
# Geometry: exact port of h3_host.c:13-45 and h3_frame_grid (h3_host.c:231)
# ---------------------------------------------------------------------------

def align_frame_count(requested: int) -> int:
    """h3_host.c:19-25."""
    value = 5 if requested < 5 else requested
    remainder = (value - 5) % 17
    if remainder != 0:
        value += 17 - remainder
    return value


def video_latent_t(frame_count: int) -> int:
    """h3_host.c:27-30."""
    if frame_count <= 5:
        return 2
    return ((frame_count - 5) // 17) * 5 + 2


def audio_latent_t(frame_count: int) -> int:
    """h3_host.c:37-38: llround(frame_count * 40 / 24)."""
    return int(round(frame_count * AUDIO_LATENT_FPS / FPS))


def latent_canvas(width: int, height: int) -> tuple[int, int]:
    """h3_host.c:41-44."""
    return width // VAE_SPATIAL_RATIO, height // VAE_SPATIAL_RATIO


@dataclass(frozen=True)
class Geometry:
    width: int
    height: int
    frames_requested: int
    frames: int
    latent_w: int
    latent_h: int
    video_t: int
    audio_t: int
    frame_rows: int          # patch rows per latent frame (h3_host.c:231-268)
    video_rows: int          # h3_host.c:294-310
    audio_rows: int          # h3_host.c:277-292
    text_rows: int
    condition_video_rows: int
    condition_audio_rows: int
    sequence: int

    @property
    def pixels(self) -> int:
        return self.width * self.height

    @property
    def chunks(self) -> int:
        """Spark chunk count: latent frames = prefix 2 + 5 * chunks."""
        return max(0, (self.video_t - LATENT_PREFIX_FRAMES) // LATENT_FRAMES_PER_CHUNK)


def geometry(width: int = 1344, height: int = 768, frames: int = 124,
             text_tokens: int = 100,
             condition_video_rows: int = 0,
             condition_audio_rows: int = 0,
             reference_image_rows: int = 0,
             reference_audio_rows: int = 0) -> Geometry:
    aligned = align_frame_count(frames)
    latent_w, latent_h = latent_canvas(width, height)
    if latent_h < 2 or latent_w < 2 or latent_h % 2 or latent_w % 2:
        raise ValueError("latent canvas must be even and >= 2x2")
    video_t = video_latent_t(aligned)
    audio_t = audio_latent_t(aligned)
    frame_rows = (latent_h // PATCH_H) * (latent_w // PATCH_W)
    video_rows = video_t * frame_rows
    audio_rows = audio_t * AUDIO_STREAMS
    cond_video = condition_video_rows + reference_image_rows
    cond_audio = condition_audio_rows + reference_audio_rows
    sequence = text_tokens + cond_video + cond_audio + audio_rows + video_rows
    return Geometry(width, height, frames, aligned, latent_w, latent_h,
                    video_t, audio_t, frame_rows, video_rows, audio_rows,
                    text_tokens, cond_video, cond_audio, sequence)


# ---------------------------------------------------------------------------
# DiT weights: exact element count from h3_dit.c:502-526, 1241-1355
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DitWeightBreakdown:
    blocks: int
    per_block_elements: int
    core_elements: int
    refiner_elements: int

    @property
    def total_elements(self) -> int:
        return self.core_elements + self.refiner_elements


def dit_weight_breakdown(blocks: int = DIT_BLOCKS) -> DitWeightBreakdown:
    qkv = (INNER * 3) * HIDDEN
    out = HIDDEN * INNER
    fc1 = (FFN * 2) * HIDDEN
    fc2 = HIDDEN * FFN
    norms = 2 * HIDDEN + 2 * HEAD_DIM
    per_block = qkv + out + fc1 + fc2 + norms
    patch = HIDDEN * VIDEO_PATCH + HIDDEN + HIDDEN * AUDIO_CHANNELS + HIDDEN
    final = HIDDEN + VIDEO_PATCH * HIDDEN + VIDEO_PATCH + \
        AUDIO_CHANNELS * HIDDEN + AUDIO_CHANNELS
    # h3_dit.c:820-885: two token-refiner blocks plus condition projection.
    refiner_block = per_block
    refiner = (2 * refiner_block + HIDDEN * TEXT_DIM + HIDDEN +
               HIDDEN)
    return DitWeightBreakdown(blocks, per_block,
                              blocks * per_block + patch + final,
                              refiner)


# Bytes per stored element for each weight format.
WEIGHT_FORMATS = {
    "BF16": 2.0,
    "INT8": 1.0,
    "INT4": 0.5,
    "W4A8": 0.5,   # packed INT4 weights, BF16 activations (R03-B shader)
    "MXFP8": 1.0,
}

# Per-output-channel F32 scales: h3_dit.c:686-699, 724-726, 744-746.
def dit_scale_bytes(blocks: int = DIT_BLOCKS) -> int:
    per_block = (INNER * 3 + HIDDEN + FFN * 2 + HIDDEN) * 4
    return blocks * per_block


def quantization_extra_bytes(fmt: str, elements: float) -> float:
    """Scale/metadata bytes beyond the raw payload."""
    if fmt == "BF16":
        return 0.0
    if fmt == "INT8":
        return 0.0  # scale bytes are added explicitly by dit_scale_bytes()
    if fmt in ("INT4", "W4A8"):
        # group=32: one BF16 scale per 32 weights
        return elements / 32.0 * 2.0
    if fmt == "MXFP8":
        # OCP MX: one E8M0 scale per 32 values
        return elements / 32.0 * 1.0
    raise ValueError(f"unknown weight format {fmt}")


def dit_weight_bytes(fmt: str = "BF16", blocks: int = DIT_BLOCKS) -> float:
    breakdown = dit_weight_breakdown(blocks)
    elements = breakdown.core_elements
    payload = elements * WEIGHT_FORMATS[fmt] + quantization_extra_bytes(fmt, elements)
    if fmt == "INT8":
        payload += dit_scale_bytes(blocks)
    return payload


def dit_weight_bytes_mixed(blocks: int = DIT_BLOCKS, *,
                           mlp_int8: bool = True,
                           qkv_int8: bool = False,
                           out_int8: bool = False) -> float:
    """Weight bytes for a partially quantized DiT.

    h3.c quantizes the MLP first (h3_dit.c:680-702), then QKV
    (h3_dit.c:704-731) and the attention output (h3_dit.c:733-749).  The
    README's 25.9 GiB figure is explicitly the FC1/FC2 release
    (README.md:714-718), so QKV/out stay BF16 in that measurement.
    """
    qkv = (INNER * 3) * HIDDEN
    out = HIDDEN * INNER
    fc1 = (FFN * 2) * HIDDEN
    fc2 = HIDDEN * FFN
    blocks_bytes = 0.0
    for elements, quantized in ((qkv, qkv_int8), (out, out_int8),
                                (fc1, mlp_int8), (fc2, mlp_int8)):
        # int8 payload plus one F32 scale per output channel
        blocks_bytes += elements if quantized else elements * 2
    # scales: one per output channel of each quantized matrix
    scales = 0
    if qkv_int8:
        scales += INNER * 3
    if out_int8:
        scales += HIDDEN
    if mlp_int8:
        scales += FFN * 2 + HIDDEN
    total = blocks_bytes * blocks + scales * 4 * blocks
    total += (2 * HIDDEN + 2 * HEAD_DIM) * 2 * blocks
    leftover = dit_weight_breakdown(blocks).core_elements - \
        (qkv + out + fc1 + fc2 + 2 * HIDDEN + 2 * HEAD_DIM) * blocks
    total += leftover * 2
    return total


# ---------------------------------------------------------------------------
# DiT activation arena: exact port of h3_dit.c:1356-1556
# ---------------------------------------------------------------------------

@dataclass
class ArenaOptions:
    fused_mlp: bool = True            # h3_dit.c:1601 (default)
    nax_mlp: bool = True              # M5 TensorOps: h3_dit.c:1617
    int8_mlp: bool = True             # h3_dit.c:1618-1620
    activation_aliases: bool = True   # h3_dit.c:1362
    fused_patch_pack: bool = True     # h3_dit.c:1364-1365
    fused_patch_projection: bool = True
    core_reuse: int = 1              # h3_dit.c:1534-1536
    token_reduction: bool = False
    bf16_final: bool = True           # h3_dit.c:1606


@dataclass(frozen=True)
class ArenaBreakdown:
    bf16_elements: int
    f32_elements: int
    i8_bytes: int
    f32_scale_bytes: int

    @property
    def bytes(self) -> int:
        return self.bf16_elements * 2 + self.f32_elements * 4 + \
            self.i8_bytes + self.f32_scale_bytes


def dit_activation_bytes(geom: Geometry, options: ArenaOptions | None = None) -> ArenaBreakdown:
    o = options or ArenaOptions()
    seq = geom.sequence
    audio = geom.audio_rows
    video = geom.video_rows
    audio_total = geom.audio_rows + geom.condition_audio_rows
    video_total = geom.video_rows + geom.condition_video_rows

    bf16 = 0
    f32 = 0
    # h3_dit.c:1367-1380: persistent arena.
    f32 += video_total * VIDEO_PATCH          # video_input
    f32 += audio_total * AUDIO_CHANNELS       # audio_input
    bf16 += seq * HIDDEN                      # hidden
    bf16 += seq * HIDDEN                      # mod_attention
    bf16 += seq * INNER * 3                   # qkv
    bf16 += seq * INNER                       # query
    bf16 += seq * INNER                       # key
    bf16 += seq * INNER                       # value
    bf16 += seq * HIDDEN                      # attention_output
    f32 += audio                              # final_audio_inverse (vector)
    f32 += video                              # final_video_inverse (vector)
    bf16 += audio * AUDIO_CHANNELS             # audio_output_bf16
    bf16 += video * VIDEO_PATCH                # video_output_bf16
    # h3_dit.c:1393-1404
    if not o.fused_patch_pack:
        bf16 += video_total * HIDDEN
        bf16 += audio_total * HIDDEN
    if not o.fused_patch_projection:
        f32 += video_total * HIDDEN
        f32 += audio_total * HIDDEN
    # h3_dit.c:1417-1432
    if not o.activation_aliases:
        bf16 += seq * INNER
        bf16 += seq * HIDDEN
        bf16 += seq * HIDDEN
    # h3_dit.c:1437-1455 (split final slices are disabled by default)
    # h3_dit.c:1459-1472: F32 final path only when bf16_final is off.
    if not o.bf16_final:
        f32 += audio * HIDDEN
        f32 += video * HIDDEN
        f32 += audio * AUDIO_CHANNELS
        f32 += video * VIDEO_PATCH
    # h3_dit.c:1478-1494
    if not o.fused_mlp:
        bf16 += seq * FFN * 2
    if not o.fused_mlp or o.nax_mlp or o.int8_mlp:
        bf16 += seq * FFN
    i8 = 0
    scale = 0
    if o.int8_mlp:
        padded = (seq + 127) & ~127
        i8 += padded * FFN
        scale += padded * (FFN // 1024) * 4
    # h3_dit.c:1514-1556
    if o.core_reuse > 1:
        bf16 += 2 * seq * HIDDEN
    return ArenaBreakdown(bf16, f32, i8, scale)


# ---------------------------------------------------------------------------
# KV / attention working set
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class KvBreakdown:
    query_rows: int
    key_value_rows: int
    qkv_bytes: float
    query_bytes: float
    key_bytes: float
    value_bytes: float
    heads_bytes: float

    @property
    def kv_bytes(self) -> float:
        return self.key_bytes + self.value_bytes

    @property
    def total_bytes(self) -> float:
        return self.qkv_bytes + self.query_bytes + self.key_bytes + \
            self.value_bytes

    @property
    def dense_sequence(self) -> int:
        return self.query_rows


def kv_working_set(geom: Geometry, chunked: bool = False,
                   kv_window_chunks: int | None = KV_WINDOW_CHUNKS,
                   kv_keep_fraction: float = 1.0) -> KvBreakdown:
    """Per-forward Q/K/V buffers.

    H3 has no autoregressive cross-step KV cache: every denoising step
    recomputes the full packed sequence (h3_dit.c:1876-1960).  The K/V
    working set here is therefore the per-forward materialisation.

    With the Spark-style chunked rollout the query rows are one chunk
    (5 latent frames) and K/V rows are the sliding history window
    (sgf_attention.py:24-37) plus the current chunk.  ``kv_keep_fraction``
    models an eviction policy that keeps only part of that window resident.
    """
    seq = geom.sequence
    if not chunked:
        query_rows = seq
        kv_rows = seq
    else:
        query_rows = LATENT_FRAMES_PER_CHUNK * geom.frame_rows
        if kv_window_chunks is None:
            history_frames = geom.video_t - LATENT_FRAMES_PER_CHUNK
        else:
            history_frames = min(geom.video_t - LATENT_FRAMES_PER_CHUNK,
                                 kv_window_chunks * LATENT_FRAMES_PER_CHUNK)
        kv_rows = history_frames * geom.frame_rows + query_rows
        prefix = seq - geom.video_rows
        kv_rows += prefix
    kv_rows = max(1, int(kv_rows * kv_keep_fraction))
    return KvBreakdown(
        query_rows=query_rows,
        key_value_rows=kv_rows,
        qkv_bytes=query_rows * INNER * 3 * 2,
        query_bytes=query_rows * INNER * 2,
        key_bytes=kv_rows * INNER * 2,
        value_bytes=kv_rows * INNER * 2,
        heads_bytes=query_rows * INNER * 2,
    )


# ---------------------------------------------------------------------------
# SDPA workspace model (R04 open question 1)
# ---------------------------------------------------------------------------
#
# h3_gpu.m:1449-1517 builds one MPSGraph per (dtype, batch, sequence, heads,
# head_dim, scale, causal, headMajor, outputHeadMajor) key.  The graph is only
# placeholders -> optional transposes -> scaledDotProductAttention -> optional
# transpose.  Placeholders allocate nothing; the workspace is whatever
# MPSGraph's lowering of the SDPA op needs.  We cannot see that lowering from
# source, so we bound it from the graph's own tensor sizes.

ATTENTION_WORKSPACE_MODES = (
    "factor",          # legacy: factor x dense K+V (R03 default)
    "fused_headmajor", # int8 QKV path writes head-major (h3_gpu.m:4022)
    "fused_rowmajor",  # BF16 path: MPSGraph transposes Q/K/V (h3_gpu.m:1476-1481)
    "tiled128",        # unfused softmax, query block 128
    "tiled512",        # unfused softmax, query block 512
    "tiled1024",       # unfused softmax, query block 1024
    "dense",           # materialised [heads, seq, seq] scores
)


def dense_score_bytes(geom: Geometry, dtype_bytes: int = 2) -> float:
    """One [heads, seq, seq] score matrix (BF16 by default)."""
    return float(HEADS) * geom.sequence * geom.sequence * dtype_bytes


def sdpa_workspace_bytes(geom: Geometry, mode: str = "fused_rowmajor",
                         query_block: int = 512,
                         rola_keep_fraction: float = 1.0) -> float:
    """ESTIMATE of the MPSGraph SDPA workspace at this geometry.

    ``rola_keep_fraction`` caps a block-sparse kernel's score workspace: only
    selected KV blocks are materialised.  It does not shrink the dense K/V
    inputs themselves.
    """
    query_tensor = float(geom.sequence) * INNER * 2   # one Q/K/V buffer
    output = query_tensor
    if mode == "fused_headmajor":
        workspace = output
    elif mode == "fused_rowmajor":
        # Three transposed inputs plus the transposed result (h3_gpu.m:1476-1481).
        workspace = 4 * query_tensor
    elif mode.startswith("tiled"):
        block = int(mode[len("tiled"):])
        # Scores and probabilities for one query block across all heads, FP32.
        workspace = 2 * HEADS * block * geom.sequence * 4
        workspace += 2 * query_tensor
    elif mode == "dense":
        workspace = dense_score_bytes(geom)
    else:
        raise ValueError(f"unknown attention workspace mode {mode}")
    # A block-sparse kernel only materialises selected blocks.
    return workspace * rola_keep_fraction


# ---------------------------------------------------------------------------
# RoLA block budget (R03-A policy: prefix always, top-k video, current block)
# ---------------------------------------------------------------------------

ROLA_BLOCK_SIZE = 64          # rola_config.py:20
ROLA_TOPK_RATIO = 0.1         # rola_config.py:18
ROLA_RANK = 128              # rola_config.py:19


def rola_blocks(geom: Geometry, block_size: int = ROLA_BLOCK_SIZE,
                topk_ratio: float = ROLA_TOPK_RATIO) -> dict:
    sequence_blocks = ceil_div(geom.sequence, block_size)
    prefix_rows = geom.sequence - geom.video_rows
    prefix_blocks = ceil_div(prefix_rows, block_size)
    video_blocks = ceil_div(geom.video_rows, block_size)
    selected_video = max(1, int(math.floor(topk_ratio * video_blocks)))
    kept = min(sequence_blocks, prefix_blocks + selected_video + 1)
    return {
        "sequence_blocks": sequence_blocks,
        "prefix_blocks": prefix_blocks,
        "video_blocks": video_blocks,
        "selected_video_blocks": selected_video,
        "kept_blocks": kept,
        "kept_fraction": kept / sequence_blocks,
        # bool map [heads, q_blocks, kv_blocks] as in rola.py:191-201
        "block_map_bytes": float(HEADS) * sequence_blocks * sequence_blocks,
    }


# ---------------------------------------------------------------------------
# Video VAE decode compute (R04 open question 10)
# ---------------------------------------------------------------------------

def video_vae_flops(geom: Geometry, tile_pixels: int | None = None) -> float:
    """Forward FLOPs for the whole resident-tiled video VAE decode.

    Structure: h3_video_vae.c:831-890 decodes every tile for every chunk;
    h3_host.c latent frames give chunks = (video_t - 2) / 5.
    """
    plan = video_vae_plan(geom, tile_pixels)
    seq = plan.sequence_per_tile
    linear = 2 * seq * (
        (VAE_INNER * 3) * VAE_HIDDEN +      # qkv
        VAE_HIDDEN * VAE_INNER +            # out
        (VAE_FFN * 2) * VAE_HIDDEN +        # ff1
        VAE_FFN * VAE_HIDDEN)               # ff2
    attention = 4 * seq * seq * VAE_INNER   # QK + PV
    per_tile = VAE_LAYERS * (linear + attention)
    tiles = plan.tiles_x * plan.tiles_y
    chunks = max(1, (geom.video_t - LATENT_PREFIX_FRAMES) // LATENT_FRAMES_PER_CHUNK)
    return per_tile * tiles * chunks


def vae_decode_seconds(geom: Geometry, effective_tflops: float = 21.0,
                       tile_pixels: int | None = None) -> float:
    return video_vae_flops(geom, tile_pixels) / (effective_tflops * 1e12)


# ---------------------------------------------------------------------------
# AdaLN schedule cache: h3_dit_schedule.c:262-320
# ---------------------------------------------------------------------------

def schedule_rows(steps: int = 20, visual_condition: bool = False,
                  audio_condition: bool = False) -> int:
    count = 0
    for step in range(steps):
        # sigma differs per modality except at step 0 (h3_dit_schedule.c:101-117)
        count += 1 if step == 0 else 2
    if visual_condition:
        count += 1
    if audio_condition:
        count += 1
    return count


def schedule_bytes(steps: int = 20, visual_condition: bool = False,
                   audio_condition: bool = False,
                   blocks: int = DIT_BLOCKS) -> float:
    rows = schedule_rows(steps, visual_condition, audio_condition)
    per_block = rows * DIT_BLOCK_OUTPUT * 2
    final = rows * DIT_FINAL_OUTPUT * 2
    return blocks * per_block + final


# ---------------------------------------------------------------------------
# Video VAE: exact port of h3_video_vae.c:650-731 and 397-420
# ---------------------------------------------------------------------------

def tile_count_for_extent(extent: int, tile_pixels: int) -> int:
    if extent <= tile_pixels:
        return 1
    count = ceil_div(extent, tile_pixels)
    while tile_pixels * count - VAE_TILE_OVERLAP_MIN * (count - 1) < extent:
        count += 1
    return count


def configured_tile_pixels(pixel_h: int, pixel_w: int,
                           override: int | None = None) -> int:
    if override:
        return override
    best = VAE_TILE_FLOOR
    best_score = None
    for pixels in range(VAE_TILE_FLOOR, VAE_TILE_CEIL + 1, VAE_SPATIAL_RATIO):
        tiles = tile_count_for_extent(pixel_h, pixels) * \
            tile_count_for_extent(pixel_w, pixels)
        score = tiles * pixels * pixels
        if best_score is None or score < best_score:
            best, best_score = pixels, score
    return best


@dataclass(frozen=True)
class VaePlan:
    pixel_h: int
    pixel_w: int
    tile_pixels: int
    tiles_y: int
    tiles_x: int
    patches_per_tile: int
    sequence_per_tile: int
    activation_bytes: int
    weights_bytes: int
    output_staging_bytes: int


def video_vae_plan(geom: Geometry, tile_pixels: int | None = None) -> VaePlan:
    pixel_h = geom.latent_h * VAE_SPATIAL_RATIO
    pixel_w = geom.latent_w * VAE_SPATIAL_RATIO
    tile = configured_tile_pixels(pixel_h, pixel_w, tile_pixels)
    tiles_y = tile_count_for_extent(pixel_h, tile)
    tiles_x = tile_count_for_extent(pixel_w, tile)
    patches = VAE_CHUNK_LATENT_TIME * (tile // VAE_SPATIAL_RATIO) ** 2
    sequence = patches + VAE_SUFFIX
    # h3_video_vae.c:397-420 (all F32).
    bf16_like = 0
    bf16_like += patches * 24                       # post
    bf16_like += patches * VAE_HIDDEN               # patch_hidden
    bf16_like += sequence * VAE_HIDDEN              # hidden
    bf16_like += sequence * VAE_HIDDEN              # norm
    bf16_like += sequence * VAE_INNER * 3           # qkv
    bf16_like += sequence * VAE_INNER * 4           # query/key/value/heads
    bf16_like += sequence * VAE_HIDDEN              # branch
    bf16_like += sequence * VAE_FFN * 2             # ff1
    bf16_like += sequence * VAE_FFN                 # activated
    bf16_like += sequence * VAE_OUTPUT_PATCH        # projected
    activation = bf16_like * 4
    weights = video_vae_weight_bytes()
    # Per-tile decoded pixels are kept until stitching (h3_video_vae.c:761-810):
    # FIRST_CHUNK_FRAMES x tile x tile x RGB x F32.
    output_staging = tiles_y * tiles_x * 22 * tile * tile * 3 * 4
    return VaePlan(pixel_h, pixel_w, tile, tiles_y, tiles_x, patches, sequence,
                   activation, weights, output_staging)


def video_vae_weight_bytes() -> int:
    """Derived from h3_video_vae.c:33-120 (F32 weights).

    Per block: qkv (2048 x 3072), out (2048 x 1024), w1 (16384 x 2048),
    w2 (2048 x 8192); 36 blocks, plus embedding/projection/registers.
    """
    qkv = VAE_HIDDEN * (VAE_INNER * 3)
    out = VAE_HIDDEN * VAE_INNER
    w1 = (VAE_FFN * 2) * VAE_HIDDEN
    w2 = VAE_HIDDEN * VAE_FFN
    norms = 2 * VAE_HIDDEN + 2 * VAE_INNER
    per_block = qkv + out + w1 + w2 + norms
    embed = 24 * VAE_HIDDEN + VAE_HIDDEN
    proj = VAE_OUTPUT_PATCH * VAE_HIDDEN + VAE_OUTPUT_PATCH
    registers = 4 * VAE_HIDDEN
    return (VAE_LAYERS * per_block + embed + proj + registers) * 4


# ---------------------------------------------------------------------------
# Audio VAE: structure from h3_audio_vae.c:13-24, 425-470
# ---------------------------------------------------------------------------

def audio_vae_weight_bytes() -> float:
    """ESTIMATE from the decoder channel schedule (F32 weights).

    h3_audio_vae.c:425-426 halves DECODER_DIM per stage (1024, 512, ... 8);
    h3_audio_vae.c:447-463 loads three residual blocks with kernels 3/7/11
    and the stage upsample conv (kernels 9,9,4,...).  Bias/norm vectors are
    approximated at 10%.  The encoder used for audio references is a similar
    size but is not resident during a text-to-AV generation.
    """
    upsample = 0
    residual = 0
    for index in range(AUDIO_STAGES):
        cin = AUDIO_DECODER_DIM >> index
        cout = AUDIO_DECODER_DIM >> (index + 1)
        kernel = 9 if index < 2 else 4
        upsample += cin * cout * kernel
        for _ in range(AUDIO_RESBLOCKS):
            for kernel in (3, 7, 11):
                residual += 2 * cout * cout * kernel
    elements = (upsample + residual) * 1.10
    return elements * 4


def audio_vae_activation_bytes(geom: Geometry) -> float:
    length = geom.audio_t
    peak = 0
    for index in range(AUDIO_STAGES):
        length *= AUDIO_UPSAMPLE_RATES[index]
        channels = AUDIO_DECODER_DIM >> (index + 1)
        peak = max(peak, AUDIO_STREAMS * length * channels)
    # work/sum/upsampled/activated/branch are alive together (h3_audio_vae.c:539-543)
    return peak * 4 * 6


# ---------------------------------------------------------------------------
# Text encoder ring: h3_text_encoder.c:124-146, 166-210
# ---------------------------------------------------------------------------

def text_layer_weight_elements() -> int:
    return (TEXT_QUERY_DIM * TEXT_HIDDEN + 2 * TEXT_KV_DIM * TEXT_HIDDEN +
            TEXT_HIDDEN * TEXT_QUERY_DIM +
            2 * TEXT_INTERMEDIATE * TEXT_HIDDEN + TEXT_HIDDEN * TEXT_INTERMEDIATE +
            2 * TEXT_HIDDEN + 2 * TEXT_HEAD_DIM)


def text_encoder_ring_bytes(depth: int = 3) -> int:
    return text_layer_weight_elements() * 2 * depth


def text_encoder_activation_bytes(token_count: int) -> int:
    """h3_text_encoder.c:577-587 (BF16 activations)."""
    elements = token_count * TEXT_HIDDEN * 4      # hidden, norm, attn out, mlp out
    elements += token_count * TEXT_QUERY_DIM * 2  # query, heads
    elements += token_count * TEXT_KV_DIM * 2      # key, value
    elements += token_count * TEXT_INTERMEDIATE * 2
    return elements * 2


def text_encoder_total_weight_bytes() -> int:
    return text_layer_weight_elements() * 2 * TEXT_LAYERS


# ---------------------------------------------------------------------------
# Full peak model
# ---------------------------------------------------------------------------

@dataclass
class Scenario:
    name: str
    description: str
    weights_gib: float = 0.0
    kv_gib: float = 0.0
    activations_gib: float = 0.0
    schedule_gib: float = 0.0
    video_vae_gib: float = 0.0
    audio_vae_gib: float = 0.0
    text_encoder_gib: float = 0.0
    attention_workspace_gib: float = 0.0
    metal_overhead_gib: float = 0.0
    fragmentation_gib: float = 0.0
    os_reserve_gib: float = 0.0
    ram_gib: float = 128.0
    status: str = "ESTIMATE"
    mac_profile_required: str = "yes"
    notes: str = ""
    what_would_change: str = ""

    @property
    def components_gib(self) -> float:
        return (self.weights_gib + self.kv_gib + self.activations_gib +
                self.schedule_gib + self.video_vae_gib + self.audio_vae_gib +
                self.text_encoder_gib + self.attention_workspace_gib +
                self.metal_overhead_gib + self.fragmentation_gib)

    @property
    def peak_gib(self) -> float:
        """Process footprint: allocator-visible bytes, not the OS reserve."""
        return self.components_gib

    @property
    def headroom_gib(self) -> float:
        return self.ram_gib - self.peak_gib - self.os_reserve_gib

    @property
    def headroom_fraction(self) -> float:
        return self.headroom_gib / self.ram_gib

    @property
    def recommended_working_set_gib(self) -> float:
        # Apple's recommendedMaxWorkingSetSize is roughly 75% of physical
        # memory on Apple Silicon; the exact value is device-specific and is
        # printed by `./h3 --info` (h3_metal.m:31-34).
        return 0.75 * self.ram_gib

    @property
    def headroom_vs_recommended_gib(self) -> float:
        return self.recommended_working_set_gib - self.peak_gib

    def row(self) -> dict:
        return {
            "ram_gib": self.ram_gib,
            "scenario": self.name,
            "description": self.description,
            "weights_gib": round(self.weights_gib, 3),
            "kv_gib": round(self.kv_gib, 3),
            "activations_gib": round(self.activations_gib, 3),
            "schedule_gib": round(self.schedule_gib, 3),
            "video_vae_gib": round(self.video_vae_gib, 3),
            "audio_vae_gib": round(self.audio_vae_gib, 3),
            "text_encoder_gib": round(self.text_encoder_gib, 3),
            "attention_workspace_gib": round(self.attention_workspace_gib, 3),
            "metal_overhead_gib": round(self.metal_overhead_gib, 3),
            "fragmentation_gib": round(self.fragmentation_gib, 3),
            "os_reserve_gib": round(self.os_reserve_gib, 3),
            "peak_gib": round(self.peak_gib, 3),
            "headroom_gib": round(self.headroom_gib, 3),
            "headroom_pct": round(100.0 * self.headroom_fraction, 1),
            "headroom_vs_recommended_gib": round(
                self.headroom_vs_recommended_gib, 3),
            "status": self.status,
            "mac_profile_required": self.mac_profile_required,
            "notes": self.notes,
            "what_would_change": self.what_would_change,
        }


@dataclass
class Model:
    geom: Geometry
    steps: int = 20
    ram_gib: float = 128.0
    layers: int = DIT_BLOCKS
    attention_workspace_factor: float = 1.0
    os_reserve_gib: float | None = None
    arena_options: ArenaOptions = field(default_factory=ArenaOptions)

    def reserve(self) -> float:
        if self.os_reserve_gib is not None:
            return self.os_reserve_gib
        return 8.0 if self.ram_gib <= 128 else 10.0

    def overhead(self, tensor_gib: float) -> tuple[float, float]:
        # Calibrated at 512: process footprint 40.1 GB vs 36.4 GiB tensor
        # storage leaves ~1 GB for Metal command buffers, MPSGraph objects and
        # host buffers (README.md:687-689,716-717).  Alignment waste is small:
        # each Metal buffer is page-rounded (h3_gpu.m:559).
        return 1.0, max(0.05, 0.005 * tensor_gib)

    def _assemble(self, name: str, description: str, *,
                  weights_bytes: float = 0.0,
                  activations_bytes: float = 0.0,
                  kv: KvBreakdown | None = None,
                  schedule: float = 0.0,
                  video_vae: float = 0.0,
                  audio_vae: float = 0.0,
                  text_encoder: float = 0.0,
                  attention_factor: float | None = None,
                  attention_bytes: float | None = None,
                  status: str = "ESTIMATE",
                  mac_profile: str = "yes",
                  notes: str = "",
                  what_would_change: str = "") -> Scenario:
        factor = self.attention_workspace_factor if attention_factor is None \
            else attention_factor
        kv_bytes = kv.total_bytes if kv else 0.0
        workspace = factor * (kv.kv_bytes if kv else 0.0) \
            if attention_bytes is None else attention_bytes
        tensor_gib = gib(weights_bytes + activations_bytes + kv_bytes +
                         schedule + video_vae + audio_vae + text_encoder +
                         workspace)
        overhead, fragmentation = self.overhead(tensor_gib)
        return Scenario(
            name=name,
            description=description,
            weights_gib=gib(weights_bytes),
            kv_gib=gib(kv_bytes),
            activations_gib=gib(activations_bytes),
            schedule_gib=gib(schedule),
            video_vae_gib=gib(video_vae),
            audio_vae_gib=gib(audio_vae),
            text_encoder_gib=gib(text_encoder),
            attention_workspace_gib=gib(workspace),
            metal_overhead_gib=overhead,
            fragmentation_gib=fragmentation,
            os_reserve_gib=self.reserve(),
            ram_gib=self.ram_gib,
            status=status,
            mac_profile_required=mac_profile,
            notes=notes,
            what_would_change=what_would_change,
        )

    # -- phases -----------------------------------------------------------
    def text_encoder_phase(self, depth: int = 3) -> Scenario:
        tokens = self.geom.text_rows
        return self._assemble(
            "phase:text_encoder",
            "Qwen3-VL streamed ring + token activations",
            text_encoder=text_encoder_ring_bytes(depth) +
            text_encoder_activation_bytes(tokens),
            status="ESTIMATE",
            mac_profile="yes",
            notes="ring bytes from h3_text_encoder.c:124-146,166-210",
        )

    def dit_phase(self, fmt: str = "BF16", chunked: bool = False,
                  kv_keep_fraction: float = 1.0,
                  kv_window: bool = True,
                  sparse: bool = False,
                  ssd_streaming: bool = False,
                  attention_mode: str | None = None,
                  rola_topk: float = ROLA_TOPK_RATIO,
                  rola_block_size: int = ROLA_BLOCK_SIZE,
                  name: str | None = None,
                  description: str | None = None,
                  what_would_change: str = "") -> Scenario:
        bf16_core = dit_weight_bytes("BF16", self.layers)
        if fmt == "BF16":
            weights = bf16_core
        else:
            weights = dit_weight_bytes(fmt, self.layers)
        if ssd_streaming:
            # h3_dit.c:608-634: two BF16 matrix slots + norms.
            slot = (INNER * 3 * HIDDEN + HIDDEN * INNER + FFN * 2 * HIDDEN +
                    HIDDEN * FFN) * 2
            weights = 2 * slot + 0.05 * GIB
        arena_options = self.arena_options
        if fmt == "W4A8":
            # Packed INT4 weights with BF16 activations: no int8 activation arena.
            arena_options = ArenaOptions(
                fused_mlp=self.arena_options.fused_mlp,
                nax_mlp=self.arena_options.nax_mlp,
                int8_mlp=False,
                activation_aliases=self.arena_options.activation_aliases,
                core_reuse=self.arena_options.core_reuse,
                bf16_final=self.arena_options.bf16_final)
        arena = dit_activation_bytes(self.geom, arena_options).bytes
        if chunked:
            arena = self._chunked_arena_bytes(
                kv_keep_fraction, int8_activations=(fmt != "W4A8"))
        kv = kv_working_set(
            self.geom, chunked=chunked,
            kv_window_chunks=KV_WINDOW_CHUNKS if kv_window else None,
            kv_keep_fraction=kv_keep_fraction)
        # Sparse attention keeps dense K/V but its gather temporaries are a
        # fraction of the dense working set (RoLA block_size=64, topk=0.1:
        # rola_config.py:18-21).  Memory benefit is workspace-only.
        factor = 0.25 if sparse else None
        attention_bytes = None
        rola = rola_blocks(self.geom, rola_block_size, rola_topk)
        if attention_mode:
            attention_bytes = sdpa_workspace_bytes(
                self.geom, attention_mode,
                rola_keep_fraction=rola["kept_fraction"] if sparse else 1.0)
        schedule = schedule_bytes(self.steps,
                                  self.geom.condition_video_rows > 0,
                                  self.geom.condition_audio_rows > 0,
                                  blocks=self.layers)
        return self._assemble(
            name or ("dit:" + fmt.lower() +
                     ("+chunk" if chunked else "") +
                     ("+kv" if chunked and kv_keep_fraction < 1.0 else "") +
                     ("+sparse" if sparse else "") +
                     ("+ssd" if ssd_streaming else "")),
            description or "DiT weights + activation arena + per-forward KV",
            weights_bytes=weights,
            activations_bytes=arena,
            kv=kv,
            schedule=schedule,
            attention_factor=factor,
            attention_bytes=attention_bytes,
            status=("CALIBRATED_512"
                    if fmt == "BF16" and not chunked and not sparse
                    and not attention_mode
                    else "ESTIMATE"),
            mac_profile="yes",
            notes=("attention workspace is the dominant unknown at "
                   f"seq={self.geom.sequence}; profile on Mac"),
            what_would_change=what_would_change,
        )

    def _mixed_int8_scenario(self) -> Scenario:
        weights = dit_weight_bytes_mixed(
            mlp_int8=True, qkv_int8=False, out_int8=False)
        arena = dit_activation_bytes(self.geom, self.arena_options).bytes
        kv = kv_working_set(self.geom)
        schedule = schedule_bytes(self.steps,
                                  self.geom.condition_video_rows > 0,
                                  self.geom.condition_audio_rows > 0,
                                  blocks=self.layers)
        return self._assemble(
            "quant_int8_mlp_only",
            "int8 MLP with BF16 QKV/out (the configuration behind 25.9 GiB)",
            weights_bytes=weights, activations_bytes=arena, kv=kv,
            schedule=schedule, status="CALIBRATED_512",
            mac_profile="yes",
            notes="matches README.md:714-718 calibration",
        )

    def _chunked_arena_bytes(self, kv_keep_fraction: float,
                             int8_activations: bool = True) -> float:
        """Arena for a chunked rollout (query rows = one chunk).

        Persistent residual state stays full-sequence; projection/MLP buffers
        are query-sized; K/V are history-window-sized.
        """
        seq = self.geom.sequence
        query = LATENT_FRAMES_PER_CHUNK * self.geom.frame_rows
        kv = kv_working_set(self.geom, chunked=True,
                            kv_keep_fraction=kv_keep_fraction)
        kv_rows = kv.key_value_rows
        total = 0
        # hidden, mod_attention, attention_output, activated, int8 activation
        total += query * HIDDEN * 2 * 3
        total += query * FFN * 2
        if int8_activations:
            total += ((query + 127) & ~127) * FFN
        # qkv + query + heads
        total += query * INNER * 3 * 2
        total += query * INNER * 2 * 2
        # key + value history
        total += 2 * kv_rows * INNER * 2
        # residual state carried across chunks (h3_dit.c:1535-1538)
        total += 2 * seq * HIDDEN * 2
        # patch inputs / final heads (small, exact)
        total += (self.geom.video_rows + self.geom.condition_video_rows) * VIDEO_PATCH * 4
        total += (self.geom.audio_rows + self.geom.condition_audio_rows) * AUDIO_CHANNELS * 4
        total += self.geom.video_rows * VIDEO_PATCH * 2
        total += self.geom.audio_rows * AUDIO_CHANNELS * 2
        return float(total)

    def audio_vae_phase(self) -> Scenario:
        return self._assemble(
            "phase:audio_vae",
            "AudioVAE decoder (F32) at full clip audio length",
            audio_vae=audio_vae_weight_bytes() +
            audio_vae_activation_bytes(self.geom),
            status="ESTIMATE",
            mac_profile="yes",
            notes="weights ESTIMATE from channel schedule; --info gives exact",
        )

    def video_vae_phase(self) -> Scenario:
        plan = video_vae_plan(self.geom)
        frames_f32 = self.geom.frames * self.geom.height * self.geom.width * 3 * 4
        rgb8 = self.geom.frames * self.geom.height * self.geom.width * 3
        return self._assemble(
            "phase:video_vae",
            f"Resident video VAE decoder, {plan.tiles_x}x{plan.tiles_y} tiles "
            f"at {plan.tile_pixels}px",
            video_vae=plan.activation_bytes + plan.weights_bytes +
            plan.output_staging_bytes + frames_f32 + rgb8,
            status="ESTIMATE",
            mac_profile="yes",
            notes="weights derived from h3_video_vae.c:33-120; 9 GiB comment",
        )

    def preview_resident_phase(self) -> Scenario:
        base = self.dit_phase()
        base.name = "baseline_bf16_plus_show"
        base.description = "Baseline DiT with --show preview VAE resident"
        base.video_vae_gib = gib(10.0 * GIB)
        base.notes = "README.md:95,153: --show adds roughly 10 GiB"
        return base

    def encode_mux_phase(self) -> Scenario:
        frames_f32 = self.geom.frames * self.geom.height * self.geom.width * 3 * 4
        rgb8 = self.geom.frames * self.geom.height * self.geom.width * 3
        pcm = self.geom.audio_t * 800 * 2 * 4
        return self._assemble(
            "phase:encode_mux",
            "RGB conversion + FFmpeg A/V mux",
            video_vae=frames_f32 + rgb8 + pcm + 0.4 * GIB,
            status="ESTIMATE",
            mac_profile="yes",
            notes="0.4 GiB child-process ESTIMATE; h3_ffmpeg.c:608-700",
        )

    def phases(self) -> list[Scenario]:
        return [self.text_encoder_phase(), self.dit_phase(),
                self.audio_vae_phase(), self.video_vae_phase(),
                self.encode_mux_phase()]

    def peak_phase(self) -> Scenario:
        return max(self.phases(), key=lambda scenario: scenario.peak_gib)

    # -- optimisation table ----------------------------------------------
    def scenarios(self) -> list[Scenario]:
        rows: list[Scenario] = []
        rows.append(self.dit_phase(name="baseline_bf16",
                                   description="Full-residency BF16, dense full attention"))
        rows.append(self.dit_phase(name="ssd_streaming",
                                   description="Existing two-slot SSD weight streaming",
                                   ssd_streaming=True))
        rows.append(self.dit_phase(fmt="INT8", name="quant_int8",
                                   description="Runtime int8 MLP/QKV/attn-out, BF16 freed"))
        rows.append(self._mixed_int8_scenario())
        rows.append(self.dit_phase(fmt="INT4", name="quant_int4",
                                   description="Proposed INT4 group-32 weights"))
        rows.append(self.dit_phase(fmt="MXFP8", name="quant_mxfp8",
                                   description="Proposed MXFP8 weights"))
        rows.append(self.dit_phase(chunked=True, kv_window=False,
                                   name="chunking",
                                   description="7 chunks x 5 latent frames, unbounded KV history"))
        rows.append(self.dit_phase(chunked=True, kv_keep_fraction=1.0,
                                   name="chunking_kv_window",
                                   description="Chunked rollout + 5-chunk sliding KV window "
                                               "(sgf_attention.py:24-37)"))
        rows.append(self.dit_phase(chunked=True, kv_keep_fraction=1.0,
                                   sparse=True, name="chunking_kv_window_sparse",
                                   description="Chunked + windowed KV + RoLA block-sparse attention"))
        rows.append(self.dit_phase(chunked=True, kv_keep_fraction=0.25,
                                   sparse=True, name="chunking_kv_evict_sparse",
                                   description="Chunked + 25% KV residency + sparse attention"))
        rows.append(self.dit_phase(fmt="INT8", chunked=True,
                                   kv_keep_fraction=1.0, sparse=True,
                                   name="chunking_kv_window_sparse_int8",
                                   description="Chunked + windowed KV + sparse + int8 weights"))
        rows.append(self.dit_phase(fmt="INT4", chunked=True,
                                   kv_keep_fraction=0.25, sparse=True,
                                   name="best_combined_int4",
                                   description="Chunked + 25% KV + sparse + INT4"))
        risk = self.dit_phase(name="risk_workspace_x4",
                              description="Baseline with 4x attention workspace "
                                          "(non-fused SDPA tiling worst case)")
        risk.attention_workspace_gib *= 4.0
        risk.status = "ESTIMATE"
        rows.append(risk)
        rows.append(self.preview_resident_phase())
        for phase in self.phases():
            rows.append(phase)
        return rows

    # -- R04 suite --------------------------------------------------------
    def r04_scenarios(self) -> list[Scenario]:
        """R04 levers: SDPA workspace modes, RoLA budgets, W4A8, chunking,
        SSD streaming.  Every row carries a 'what would change the answer'
        note for the document tables."""
        rows: list[Scenario] = []
        ws_note = {
            "fused_headmajor":
                "If MPSGraph lowers SDPA to a fused kernel, this is the floor. "
                "A Mac profile that logs the SDPA encode delta decides it.",
            "fused_rowmajor":
                "Adds the three Q/K/V transposes MPSGraph must make for "
                "row-major BF16 inputs. A head-major QKV write removes them.",
            "tiled512":
                "Assumes an unfused softmax with a 512-row query block. Larger "
                "blocks or FP32 probabilities would raise it.",
            "tiled1024":
                "Assumes a 1024-row query block in FP32. This is the plausible "
                "upper bound before the dense case.",
            "dense":
                "Only if MPSGraph materialises all heads at once. It cannot fit "
                "either Mac, so a real run must not land here.",
        }
        rows.append(self.dit_phase(
            attention_mode="fused_headmajor", name="ws_fused_headmajor",
            description="BF16 DiT, head-major SDPA (int8 QKV path floor)",
            what_would_change=ws_note["fused_headmajor"]))
        rows.append(self.dit_phase(
            attention_mode="fused_rowmajor", name="ws_fused_rowmajor",
            description="BF16 DiT, row-major SDPA with Q/K/V transposes",
            what_would_change=ws_note["fused_rowmajor"]))
        rows.append(self.dit_phase(
            attention_mode="tiled512", name="ws_tiled512",
            description="BF16 DiT, unfused softmax, 512-row query block",
            what_would_change=ws_note["tiled512"]))
        rows.append(self.dit_phase(
            attention_mode="tiled1024", name="ws_tiled1024",
            description="BF16 DiT, unfused softmax, 1024-row query block",
            what_would_change=ws_note["tiled1024"]))
        dense = self.dit_phase(
            attention_mode="dense", name="ws_dense_scores",
            description="BF16 DiT, fully materialised [heads, seq, seq] scores",
            what_would_change=ws_note["dense"])
        dense.status = "BOUND_ONLY"
        rows.append(dense)
        rows.append(self.dit_phase(
            ssd_streaming=True, attention_mode="fused_rowmajor",
            name="ssd_streaming",
            description="Two-slot SSD weight streaming, fused row-major SDPA",
            what_would_change="Memory is stable; the cost is speed (h3.c "
                              "README reports 84% slower at 512 square)."))
        rows.append(self.dit_phase(
            fmt="W4A8", attention_mode="fused_rowmajor", name="w4a8",
            description="Packed INT4 weights, BF16 activations, fused row-major SDPA",
            what_would_change="Needs a packed-W4A8 Metal kernel. If dequant "
                              "stages a full BF16 block, add ~0.72 GiB."))
        rows.append(self.dit_phase(
            fmt="W4A8", ssd_streaming=True, attention_mode="fused_rowmajor",
            name="w4a8_ssd",
            description="W4A8 weights streamed two slots at a time",
            what_would_change="SSD streaming and packed weights both change "
                              "the residency model; only a Mac A/B can validate."))
        for topk, label in ((0.1, "rola10"), (0.2, "rola20")):
            blocks = rola_blocks(self.geom, ROLA_BLOCK_SIZE, topk)
            rows.append(self.dit_phase(
                sparse=True, attention_mode="fused_rowmajor",
                rola_topk=topk, name=f"sparse_{label}",
                description=f"RoLA topk {topk:g} (keeps {100*blocks['kept_fraction']:.1f}% "
                            f"of blocks, map {blocks['block_map_bytes']/1e6:.1f} MB)",
                what_would_change="The low-rank branch needs Spark-trained "
                                  "weights the H3 checkpoint lacks; only the "
                                  "block-routing policy is portable today."))
        rows.append(self.dit_phase(
            chunked=True, attention_mode="fused_rowmajor",
            name="chunking_kv_window",
            description="7 chunks x 5 latent frames + 5-chunk KV window",
            what_would_change="Chunk-causal is a semantics change; if the "
                              "bidirectional baseline must be preserved this row is N/A."))
        rows.append(self.dit_phase(
            chunked=True, sparse=True, attention_mode="fused_rowmajor",
            name="chunking_kv_window_rola10",
            description="Chunked + KV window + RoLA topk 0.1",
            what_would_change="RoLA and KV window shrink overlapping pools; "
                              "the combined saving is less than the sum."))
        best = self.dit_phase(
            fmt="W4A8", chunked=True, sparse=True,
            attention_mode="fused_rowmajor", name="best_combined_w4a8",
            description="Chunked + KV window + RoLA 0.1 + W4A8",
            what_would_change="Every factor is unbuilt or unmeasured; this is a "
                              "design target, not a result.")
        rows.append(best)
        rows.append(self.dit_phase(
            fmt="W4A8", chunked=True, sparse=True, ssd_streaming=True,
            attention_mode="fused_rowmajor", name="best_combined_w4a8_ssd",
            description="Best combined plus two-slot SSD streaming",
            what_would_change="Lowest memory, highest I/O and speed risk; needs "
                              "a Mac A/B against full residency."))
        rows.append(self.video_vae_phase_with_share())
        text = self.text_encoder_phase()
        text.what_would_change = (
            "Ring depth 2 vs 3 (1.83 vs 2.74 GiB) and the real prompt token count.")
        rows.append(text)
        audio = self.audio_vae_phase()
        audio.what_would_change = (
            "The exact AudioVAE weight inventory from `./h3 --info`; the "
            "activation term is already small.")
        rows.append(audio)
        mux = self.encode_mux_phase()
        mux.what_would_change = (
            "Whether decoded frames are retained for muxing or streamed, and "
            "the FFmpeg/x264 child-process buffers.")
        rows.append(mux)
        return rows

    def video_vae_phase_with_share(self, effective_tflops: float = 21.0) -> Scenario:
        scenario = self.video_vae_phase()
        flops = video_vae_flops(self.geom)
        seconds = vae_decode_seconds(self.geom, effective_tflops)
        scenario.name = "phase:video_vae_flops"
        scenario.description = (
            f"{flops/1e12:.0f} TFLOP decode; {seconds:.0f} s at "
            f"{effective_tflops:g} TFLOP/s effective")
        scenario.what_would_change = (
            "Effective F32 throughput of the VAE kernels. 80 s implies 21 "
            "TFLOP/s; at the Metal study's 45 TFLOP/s it would be 37 s, at the "
            "DiT anchor 19.3 TFLOP/s it would be 86 s, at 5 TFLOP/s 333 s. "
            "Only a Mac timing decides.")
        return scenario


# ---------------------------------------------------------------------------
# Calibration against h3.c's published numbers
# ---------------------------------------------------------------------------

def calibration_512() -> dict:
    """Compare the model with the numbers published in README.md."""
    geom = geometry(512, 512, 22, text_tokens=100)
    arena = dit_activation_bytes(geom, ArenaOptions()).bytes
    schedule = schedule_bytes(20, False, False)
    weights_bf16 = dit_weight_bytes("BF16")
    tensor_bf16 = gib(weights_bf16 + arena + schedule)
    weights_int8_all = dit_weight_bytes("INT8")
    tensor_int8_all = gib(weights_int8_all + arena + schedule)
    weights_int8_mlp = dit_weight_bytes_mixed(
        mlp_int8=True, qkv_int8=False, out_int8=False)
    tensor_int8_mlp = gib(weights_int8_mlp + arena + schedule)
    e2e_gb = gb(tensor_bf16 * GIB + 1.0 * GIB)
    return {
        "geometry": {
            "canvas": f"{geom.width}x{geom.height}",
            "frames": geom.frames,
            "latent": f"{geom.video_t}x{geom.latent_h}x{geom.latent_w}",
            "sequence": geom.sequence,
            "video_rows": geom.video_rows,
            "audio_rows": geom.audio_rows,
        },
        "dit_core_bf16_gib": round(gib(weights_bf16), 3),
        "arena_512_gib": round(gib(arena), 3),
        "schedule_gib": round(gib(schedule), 3),
        "predicted_tensor_peak_bf16_gib": round(tensor_bf16, 3),
        "measured_tensor_peak_bf16_gib": README_DIT_BF16_TENSOR_GIB,
        "bf16_error_pct": round(100 * (tensor_bf16 - README_DIT_BF16_TENSOR_GIB) /
                                README_DIT_BF16_TENSOR_GIB, 2),
        "predicted_int8_mlp_only_gib": round(tensor_int8_mlp, 3),
        "measured_tensor_peak_int8_gib": README_DIT_INT8_TENSOR_GIB,
        "int8_mlp_only_error_pct": round(
            100 * (tensor_int8_mlp - README_DIT_INT8_TENSOR_GIB) /
            README_DIT_INT8_TENSOR_GIB, 2),
        "predicted_int8_all_gib": round(tensor_int8_all, 3),
        "int8_all_vs_measured_gib": round(tensor_int8_all -
                                         README_DIT_INT8_TENSOR_GIB, 3),
        "measured_512_e2e_peak_gb": README_512_E2E_PEAK_GB,
        "predicted_512_e2e_peak_gb": round(e2e_gb, 2),
        "e2e_error_pct": round(100 * (e2e_gb - README_512_E2E_PEAK_GB) /
                               README_512_E2E_PEAK_GB, 2),
        "vae_derived_gib": round(gib(video_vae_weight_bytes()), 3),
        "vae_comment_gib": README_VAE_WEIGHT_GIB,
        "vae_error_pct": round(100 * (gib(video_vae_weight_bytes()) -
                                      README_VAE_WEIGHT_GIB) /
                               README_VAE_WEIGHT_GIB, 2),
        "notes": [
            "BF16 and VAE predictions agree with the published numbers to well "
            "under one percent because they use exact checkpoint shapes.",
            "The 25.9 GiB int8 measurement matches int8 MLP only with BF16 "
            "QKV/attention-out, exactly the FC1/FC2 release described in "
            "README.md:714-718; quantizing everything predicts 18.6 GiB.",
            "The 512 end-to-end figure is a different configuration (steps, "
            "layers, references) and is used only as an order-of-magnitude "
            "check against the 40.1 GB process footprint.",
        ],
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_table(scenarios: Iterable[Scenario]) -> str:
    header = ("| scenario | weights | KV | act | sched | VAE | TE | attn ws | "
              "peak GiB | headroom GiB | vs rec. | status |")
    rule = "|" + "---|" * 13
    lines = [header, rule]
    for s in scenarios:
        lines.append(
            f"| {s.name} | {s.weights_gib:.2f} | {s.kv_gib:.2f} | "
            f"{s.activations_gib:.2f} | {s.schedule_gib:.2f} | "
            f"{s.video_vae_gib:.2f} | {s.text_encoder_gib:.2f} | "
            f"{s.attention_workspace_gib:.2f} | **{s.peak_gib:.2f}** | "
            f"{s.headroom_gib:.2f} | {s.headroom_vs_recommended_gib:.2f} | "
            f"{s.status} |")
    return "\n".join(lines)


def write_csv(path: str, scenarios: Iterable[Scenario]) -> None:
    rows = [s.row() for s in scenarios]
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1344)
    parser.add_argument("--height", type=int, default=768)
    parser.add_argument("--frames", type=int, default=124)
    parser.add_argument("--text-tokens", type=int, default=100)
    parser.add_argument("--layers", type=int, default=DIT_BLOCKS)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--ram", type=float, default=128.0)
    parser.add_argument("--attention-workspace-factor", type=float, default=1.0)
    parser.add_argument("--csv", metavar="PATH")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--suite", choices=("r03", "r04"), default="r03",
                        help="scenario set to print/write (default r03)")
    parser.add_argument("--vae-tflops", type=float, default=21.0,
                        help="effective TFLOP/s for the VAE decode share")
    args = parser.parse_args(argv)

    geom = geometry(args.width, args.height, args.frames,
                    text_tokens=args.text_tokens)
    model = Model(geom, steps=args.steps, ram_gib=args.ram,
                  layers=args.layers,
                  attention_workspace_factor=args.attention_workspace_factor)
    scenarios = model.r04_scenarios() if args.suite == "r04" else model.scenarios()

    if args.calibrate:
        print(json.dumps(calibration_512(), indent=2))
        return 0
    if args.sensitivity:
        flops = video_vae_flops(geom)
        print(f"# video VAE decode FLOPs: {flops/1e12:.1f} TFLOP "
              f"({geom.chunks} chunks x {video_vae_plan(geom).tiles_x * video_vae_plan(geom).tiles_y} tiles)")
        for tflops in (5.0, 10.0, 19.3, 21.0, 30.0, 45.0):
            print(f"#   at {tflops:5.1f} TFLOP/s -> {vae_decode_seconds(geom, tflops):7.1f} s")
        print(f"# dense SDPA score matrix: {gib(dense_score_bytes(geom)):.1f} GiB BF16")
        for mode in ATTENTION_WORKSPACE_MODES[1:]:
            print(f"#   workspace {mode:>16}: "
                  f"{gib(sdpa_workspace_bytes(geom, mode)):9.2f} GiB")
        print()
        print(f"# Geometry {geom.width}x{geom.height}x{geom.frames_requested} "
              f"-> frames {geom.frames}, latent "
              f"{geom.video_t}x{geom.latent_h}x{geom.latent_w}, rows "
              f"{geom.video_rows}+{geom.audio_rows}+{geom.text_rows} "
              f"= {geom.sequence}")
        for factor in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            kv = kv_working_set(geom)
            dense_scores = HEADS * geom.sequence * geom.sequence * 2
            print(f"attention workspace factor {factor:>4}: "
                  f"{gib(factor * kv.kv_bytes):7.2f} GiB "
                  f"(dense score matrix would be {gib(dense_scores):10.1f} GiB)")
        return 0
    if args.json:
        print(json.dumps([s.row() for s in scenarios], indent=2))
    else:
        print(f"# R03-D memory model: {geom.width}x{geom.height} x "
              f"{geom.frames_requested} frames ({geom.frames} aligned), "
              f"video_t={geom.video_t}, audio_t={geom.audio_t}, "
              f"seq={geom.sequence}, chunks={geom.chunks}, ram={args.ram:g} GiB")
        print(f"# frame_rows={geom.frame_rows}, video_rows={geom.video_rows}, "
              f"audio_rows={geom.audio_rows}, text_rows={geom.text_rows}")
        print()
        print(format_table(scenarios))
        print()
        fitting = [item for item in scenarios if item.headroom_gib >= 0]
        overflow = [item for item in scenarios if item.headroom_gib < 0]
        if fitting:
            peak = max(fitting, key=lambda item: item.peak_gib)
            print(f"peak fitting row: {peak.name} = {peak.peak_gib:.2f} GiB "
                  f"(headroom {peak.headroom_gib:.2f} GiB on {args.ram:g} GiB)")
        if overflow:
            print("does not fit: " + ", ".join(
                f"{item.name} ({item.peak_gib:.2f} GiB)"
                for item in overflow))
    if args.csv:
        write_csv(args.csv, scenarios)
        print(f"wrote {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
