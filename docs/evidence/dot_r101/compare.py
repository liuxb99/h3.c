"""Compare actual CLI A/V runs, retaining per-stream fingerprints and guard checks."""
import hashlib
import json
import pathlib
import re
import subprocess
import sys

def get(*args):
    return subprocess.check_output(args)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def decoded(clip, kind):
    return get("ffmpeg", "-nostdin", "-v", "error", "-i", str(clip), "-map",
               {"rgb": "0:v:0", "pcm": "0:a:0"}[kind],
               *({"rgb": ("-pix_fmt", "rgb24", "-f", "rawvideo"),
                  "pcm": ("-c:a", "pcm_s16le", "-f", "s16le")}[kind]), "-")

def run(directory, flag):
    d = directory / f"rgb-{flag}"
    log = (d / "engine.log").read_text(errors="replace").replace("\r","\n")
    clip = d / "matched.mp4"
    streams = json.loads(get("ffprobe", "-v", "error", "-count_frames",
                             "-show_streams", "-of", "json", str(clip)))["streams"]
    v, a = streams
    assert (v["codec_name"], v["width"], v["height"], v["avg_frame_rate"],
            v["nb_read_frames"], a["codec_name"]) == ("h264", 256, 256, "24/1", "22", "aac")
    assert ("streaming RGB directly to MP4 (22 frames)" in log) == bool(flag)
    assert (d / "health.before.json").read_bytes() == (d / "health.after.json").read_bytes()
    mem = re.search(r"(\d+)\s+maximum resident set size", log)
    time = re.search(r"(\d+\.\d+) real\s+\d+\.\d+ user", log)
    footprint = re.search(r"(\d+)\s+peak memory footprint", log)
    resources = (d / "resource.log").read_text()
    samples = re.findall(r"free=(\d+) health=([01]) rss_kib=(\d+)", resources)
    assert samples and all(h == "1" for _, h, _ in samples)
    window = re.search(r"streamed RGB24 window peak (\d+) bytes", log)
    rgb, pcm = decoded(clip, "rgb"), decoded(clip, "pcm")
    assert len(rgb) == 256 * 256 * 22 * 3 and len(pcm) > 0
    return rgb, pcm, {
        "sha256": sha(clip.read_bytes()), "rgb_sha256": sha(rgb), "pcm_sha256": sha(pcm),
        "audio_sample_rate": int(a["sample_rate"]), "audio_channels": a["channels"],
        "audio_decoded_bytes_s16": len(pcm), "wall_seconds": float(time[1]),
        "peak_rss_bytes": int(mem[1]),
        "peak_footprint_bytes": int(footprint[1]),
        "minimum_reported_free_pct": min(int(f) for f, _, _ in samples),
        "rgb24_window_bytes": int(window[1]) if window else None,
        "full_clip_rgb24_bytes_if_buffered": len(rgb),
        "health_sha256": sha((d / "health.after.json").read_bytes()),
        "swap_unchanged": (d / "swap.before.txt").read_bytes() == (d / "swap.after.txt").read_bytes(),
    }

dirpath = pathlib.Path(sys.argv[1])
rgb_st, aud_st, st = run(dirpath, 1)
rgb_bf, aud_bf, bf = run(dirpath, 0)
print(json.dumps({"stream": st, "buffered": bf, "exact_rgb": rgb_st == rgb_bf,
                  "exact_pcm": aud_st == aud_bf,
                  "decoded_rgb_mae_255": sum(abs(a-b) for a,b in zip(rgb_st, rgb_bf))/len(rgb_st),
                  "full_length_target_tested": False, "visual_quality": "FAIL"}, indent=2))
