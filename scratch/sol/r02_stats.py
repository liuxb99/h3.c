#!/usr/bin/env python3
# R02 per-frame objective stats for one mp4: brightness/contrast/color/entropy/motion.
# usage: r02_stats.py <mp4>  -> prints CSV rows: frame,y_mean,y_std,y_entropy_bits,colorfulness,inter_frame_rmse
# Decode via ffmpeg -> raw rgb24 frames in numpy (no PIL/torch dep).
import subprocess, sys, json, math
import numpy as np

mp4 = sys.argv[1]
probe = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=width,height,nb_frames", "-of", "json", mp4]))
s = probe["streams"][0]
w, h, n = int(s["width"]), int(s["height"]), int(s.get("nb_frames") or 0)
raw = subprocess.check_output([
    "ffmpeg", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
exp = w * h * 3 * n
assert len(raw) >= exp, f"decoded {len(raw)} < expected {exp}"
frames = np.frombuffer(raw[:exp], np.uint8).reshape(n, h, w, 3).astype(np.float64)

rows = []
prev = None
for i, f in enumerate(frames):
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    hist = np.histogram(y, bins=256, range=(0, 256))[0]
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())          # bits, 0..8
    ymean, ystd = float(y.mean()), float(y.std())
    colorfulness = float(math.sqrt(np.mean(r - g) ** 2 + np.mean(r - b) ** 2 + np.mean(g - b) ** 2))
    motion = float(np.sqrt(np.mean((f - prev) ** 2))) if prev is not None else 0.0
    prev = f
    rows.append(dict(frame=i, y_mean=round(ymean, 2), y_std=round(ystd, 2),
                     y_entropy=round(entropy, 3), colorfulness=round(colorfulness, 2),
                     inter_rmse=round(motion, 2)))

hdr = "frame,y_mean,y_std,y_entropy,colorfulness,inter_rmse"
print(hdr)
for row in rows:
    print(",".join(str(row[k]) for k in hdr.split(",")))
vals = lambda k: np.array([row[k] for row in rows])
print("SUMMARY " + json.dumps({
    "n_frames": n, "w": w, "h": h,
    "y_mean_avg": round(float(vals("y_mean").mean()), 2),
    "y_std_avg": round(float(vals("y_std").mean()), 2),
    "y_entropy_avg": round(float(vals("y_entropy").mean()), 3),
    "colorfulness_avg": round(float(vals("colorfulness").mean()), 2),
    "inter_rmse_avg": round(float(vals("inter_rmse").mean()[1:] if n > 1 else [0]), 2),
    "bright_range": [round(float(vals("y_mean").min()), 2), round(float(vals("y_mean").max()), 2)]}))
