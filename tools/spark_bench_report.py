#!/usr/bin/env python3
"""Assemble and validate a Spark R03 unified-benchmark report.

The Mac-only part of the benchmark is ``h3`` itself.  This tool is the
portable half: it reads the artifacts a run leaves behind (the ``--profile``
stderr log, the produced MP4, an optional reference MP4), validates every
required metric, and writes ``spark-bench/v1`` JSON.  It never guesses a
metric: anything it cannot measure is listed in ``missing_metrics`` and the
process exits non-zero.

Usage:
    spark_bench_report.py --manifest MANIFEST --report REPORT \
        [--ffprobe PATH] [--ffmpeg PATH] [--quiet]

Exit codes:
    0  every required metric is present and valid
    1  at least one h3 run exited non-zero
    2  usage error
    3  a required metric is missing or failed validation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
from datetime import datetime, timezone

SCHEMA_REPORT = "spark-bench/v1"
SCHEMA_MANIFEST = "spark-bench-manifest/v1"

# A profile line looks like:
# h3 profile: Metal context            total          wall=  12.345s encode= ...
# The label field is %-24s and may contain spaces ("Metal context"), and so
# may the phase ("GPU Euler denoise"), so the prefix is split by known phases.
_PROFILE_RE = re.compile(
    r"^h3 profile:\s+(?P<prefix>.+?)\s+"
    r"wall=\s*(?P<wall>[0-9.]+)s\s+"
    r"encode=\s*(?P<encode>[0-9.]+)s\s+"
    r"wait=\s*(?P<wait>[0-9.]+)s\s+"
    r"root-gpu=\s*(?P<gpu>[0-9.]+)s\s+"
    r"peak=\s*(?P<peak>[0-9.]+)GiB\s+"
    r"alloc=\s*(?P<alloc>[0-9.]+)GiB"
)
# Longest first: "GPU Euler denoise" also ends with "Euler denoise".
_KNOWN_PHASES = ("GPU Euler denoise", "RES denoise", "Euler denoise",
                 "total", "load")
# BSD /usr/bin/time -l prints bytes; GNU time -v prints kbytes.
_RSS_BSD_RE = re.compile(r"^\s*(?P<bytes>[0-9]+)\s+maximum resident set size", re.M)
_RSS_GNU_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(?P<kib>[0-9]+)")


def _finite_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _split_label_phase(prefix):
    """Split the padded '<label> <phase>' prefix of a profile line."""
    prefix = prefix.rstrip()
    for phase in _KNOWN_PHASES:
        if prefix.endswith(phase):
            label = prefix[:-len(phase)].rstrip()
            if label:
                return label, phase
    # Fallback for an unknown phase: printf %-24s guarantees at least 24
    # characters for the label field.
    if len(prefix) > 24:
        return prefix[:24].rstrip(), prefix[24:].strip()
    return prefix.strip(), ""


def parse_profile(text):
    """Return (peak_gib or None, [phase dicts]) from an h3 --profile log."""
    phases = []
    peak = None
    for line in (text or "").splitlines():
        match = _PROFILE_RE.match(line)
        if not match:
            continue
        label, phase = _split_label_phase(match.group("prefix"))
        row = {
            "label": label,
            "phase": phase,
            "wall_seconds": _finite_float(match.group("wall")),
            "encode_seconds": _finite_float(match.group("encode")),
            "wait_seconds": _finite_float(match.group("wait")),
            "gpu_seconds": _finite_float(match.group("gpu")),
            "peak_gib": _finite_float(match.group("peak")),
            "alloc_gib": _finite_float(match.group("alloc")),
        }
        phases.append(row)
        if row["peak_gib"] is not None and (peak is None or row["peak_gib"] > peak):
            peak = row["peak_gib"]
    return peak, phases


def parse_peak_rss_kib(text):
    """Peak RSS in KiB from BSD ``time -l`` or GNU ``time -v`` output."""
    match = _RSS_GNU_RE.search(text or "")
    if match:
        return int(match.group("kib")), "gnu-time-v"
    match = _RSS_BSD_RE.search(text or "")
    if match:
        return int(match.group("bytes")) // 1024, "bsd-time-l"
    return None, None


def _ratio(value):
    if not value:
        return None
    if "/" in value:
        num, den = value.split("/", 1)
        num_f = _finite_float(num)
        den_f = _finite_float(den)
        if not num_f or not den_f:
            return None
        return num_f / den_f
    return _finite_float(value)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_media(ffprobe, path):
    """Run ffprobe and normalise the streams we care about."""
    result = {"status": "error", "error": None, "raw": None,
              "video": None, "audio": None, "format": None}
    if not path or not os.path.isfile(path):
        result["error"] = "output file does not exist: %s" % (path,)
        return result
    command = [ffprobe, "-v", "error", "-show_streams", "-show_format",
               "-of", "json", path]
    try:
        proc = subprocess.run(command, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:
        result["error"] = "cannot run ffprobe: %s" % (exc,)
        return result
    if proc.returncode != 0:
        result["error"] = "ffprobe exit %d: %s" % (
            proc.returncode,
            proc.stderr.decode("utf-8", "replace").strip()[:500])
        return result
    try:
        raw = json.loads(proc.stdout.decode("utf-8", "replace"))
    except ValueError as exc:
        result["error"] = "ffprobe output is not JSON: %s" % (exc,)
        return result
    result["raw"] = raw
    result["status"] = "ok"
    streams = raw.get("streams") or []
    for stream in streams:
        kind = stream.get("codec_type")
        if kind == "video" and result["video"] is None:
            fps = _ratio(stream.get("avg_frame_rate")) or _ratio(
                stream.get("r_frame_rate"))
            duration = _finite_float(stream.get("duration"))
            result["video"] = {
                "codec": stream.get("codec_name"),
                "width": stream.get("width"),
                "height": stream.get("height"),
                "fps": fps,
                "nb_frames": stream.get("nb_frames"),
                "duration_seconds": duration,
            }
        elif kind == "audio" and result["audio"] is None:
            result["audio"] = {
                "codec": stream.get("codec_name"),
                "sample_rate": stream.get("sample_rate"),
                "channels": stream.get("channels"),
                "duration_seconds": _finite_float(stream.get("duration")),
            }
    fmt = raw.get("format") or {}
    result["format"] = {
        "duration_seconds": _finite_float(fmt.get("duration")),
        "size_bytes": _finite_float(fmt.get("size")),
        "format_name": fmt.get("format_name"),
    }
    return result


def measure_quality(ffmpeg, output, reference):
    """PSNR/SSIM of output against reference; 'not_tested' without one."""
    if not reference:
        return {"status": "not_tested", "reason": "no --reference given",
                "psnr_db": None, "psnr_infinite": False, "ssim": None}
    if not os.path.isfile(reference):
        return {"status": "error", "reason": "reference does not exist: %s"
                % (reference,), "psnr_db": None, "psnr_infinite": False,
                "ssim": None}
    quality = {"status": "error", "reason": None, "psnr_db": None,
               "psnr_infinite": False, "ssim": None}

    def _run(filter_expr):
        command = [ffmpeg, "-hide_banner", "-nostats", "-i", output,
                   "-i", reference, "-lavfi", filter_expr, "-f", "null", "-"]
        try:
            proc = subprocess.run(command, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, timeout=1800)
        except (OSError, subprocess.SubprocessError) as exc:
            return 127, "cannot run ffmpeg: %s" % (exc,)
        return proc.returncode, proc.stderr.decode("utf-8", "replace")

    psnr_code, psnr_text = _run("[0:v][1:v]psnr")
    ssim_code, ssim_text = _run("[0:v][1:v]ssim")
    psnr_match = re.search(r"average:([0-9.]+|inf)", psnr_text)
    ssim_match = re.search(r"All:([0-9.]+)", ssim_text)
    if psnr_code == 0 and psnr_match:
        if psnr_match.group(1) == "inf":
            quality["psnr_infinite"] = True
        else:
            quality["psnr_db"] = _finite_float(psnr_match.group(1))
    if ssim_code == 0 and ssim_match:
        quality["ssim"] = _finite_float(ssim_match.group(1))
    if quality["psnr_db"] is None and not quality["psnr_infinite"]:
        quality["reason"] = "ffmpeg psnr failed: %s" % (psnr_text.strip()[-300:],)
        return quality
    if quality["ssim"] is None:
        quality["reason"] = "ffmpeg ssim failed: %s" % (ssim_text.strip()[-300:],)
        return quality
    quality["status"] = "pass"
    return quality


def _frame_count(video, fps):
    if video is None:
        return None, None
    nb_frames = video.get("nb_frames")
    if nb_frames is not None:
        try:
            return int(nb_frames), "nb_frames"
        except (TypeError, ValueError):
            pass
    duration = video.get("duration_seconds")
    if duration is not None and fps:
        return int(round(duration * fps)), "duration*fps"
    return None, None


def _load_quality(path):
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return {"status": "error", "reason": "unreadable quality json: %s"
                % (path,), "psnr_db": None, "psnr_infinite": False,
                "ssim": None}


def _run_report(index, run, manifest, ffprobe, ffmpeg):
    expect = manifest.get("expect") or {}
    failures = []
    missing = []
    warnings = []
    entry = {
        "index": index,
        "exit_code": run.get("exit_code"),
        "wall_seconds": _finite_float(run.get("wall_seconds")),
        "peak_metal_gib": None,
        "peak_rss_kib": run.get("peak_rss_kib"),
        "peak_rss_source": run.get("peak_rss_source"),
        "profile_phases": [],
        "output": None,
        "quality": None,
        "failures": failures,
        "missing_metrics": missing,
        "warnings": warnings,
    }
    if entry["exit_code"] != 0:
        failures.append("h3 exited with code %s" % (entry["exit_code"],))
    if entry["wall_seconds"] is None:
        missing.append("wall_seconds")

    profile_path = run.get("profile_log")
    profile_text = ""
    if profile_path and os.path.isfile(profile_path):
        with open(profile_path, "r", encoding="utf-8", errors="replace") as handle:
            profile_text = handle.read()
        peak, phases = parse_profile(profile_text)
        entry["peak_metal_gib"] = peak
        entry["profile_phases"] = phases
        if peak is None:
            missing.append("peak_metal_gib")
        if entry["peak_rss_kib"] is None:
            rss, source = parse_peak_rss_kib(profile_text)
            if rss is not None:
                entry["peak_rss_kib"] = rss
                entry["peak_rss_source"] = source
    else:
        missing.append("peak_metal_gib")
        warnings.append("profile log is absent; --profile was not captured")

    output_path = run.get("output_path")
    if not output_path or not os.path.isfile(output_path):
        missing.append("output_mp4")
        entry["output"] = {"path": output_path, "status": "missing"}
        return entry

    media = probe_media(ffprobe, output_path)
    output = {
        "path": output_path,
        "bytes": os.path.getsize(output_path),
        "sha256": _sha256(output_path),
        "ffprobe_status": media["status"],
        "video": media["video"],
        "audio": media["audio"],
        "format": media["format"],
        "av_sync": None,
    }
    entry["output"] = output
    if media["status"] != "ok":
        missing.append("ffprobe")
        warnings.append(media["error"] or "ffprobe failed")
        return entry

    video = media["video"]
    audio = media["audio"]
    if video is None:
        missing.append("video_stream")
    if audio is None:
        missing.append("audio_stream")

    # Canvas / frame-count validation against the unified benchmark.
    exp_w = expect.get("width")
    exp_h = expect.get("height")
    if video is not None:
        if exp_w is not None and video.get("width") != exp_w:
            failures.append("video width %s != expected %s"
                            % (video.get("width"), exp_w))
        if exp_h is not None and video.get("height") != exp_h:
            failures.append("video height %s != expected %s"
                            % (video.get("height"), exp_h))
        fps = video.get("fps") or expect.get("fps")
        frames, frames_source = _frame_count(video, fps)
        output["frame_count"] = frames
        output["frame_count_source"] = frames_source
        exp_frames = expect.get("frames")
        if frames is None:
            missing.append("frame_count")
        elif exp_frames is not None and frames != exp_frames:
            failures.append("frame count %s != expected %s"
                            % (frames, exp_frames))

    tolerance = _finite_float(expect.get("av_tolerance_seconds"))
    if video is not None and audio is not None:
        video_duration = video.get("duration_seconds")
        if video_duration is None:
            video_duration = (media["format"] or {}).get("duration_seconds")
        audio_duration = audio.get("duration_seconds")
        if audio_duration is None:
            audio_duration = (media["format"] or {}).get("duration_seconds")
        if video_duration is None or audio_duration is None:
            missing.append("av_sync")
        else:
            delta = audio_duration - video_duration
            status = "pass"
            if tolerance is not None and abs(delta) > tolerance:
                status = "fail"
                failures.append(
                    "audio/video duration delta %.6fs exceeds %.6fs"
                    % (delta, tolerance))
            output["av_sync"] = {
                "video_duration_seconds": video_duration,
                "audio_duration_seconds": audio_duration,
                "delta_seconds": delta,
                "tolerance_seconds": tolerance,
                "status": status,
            }
    else:
        missing.append("av_sync")

    quality = _load_quality(run.get("quality_json"))
    if quality is None:
        quality = measure_quality(ffmpeg, output_path, run.get("reference"))
    entry["quality"] = quality
    if manifest.get("quality_required"):
        if quality.get("status") != "pass":
            failures.append("quality required but status is %s"
                            % (quality.get("status"),))
    return entry


def build_report(manifest, ffprobe, ffmpeg):
    runs = manifest.get("runs") or []
    entries = [_run_report(index, run, manifest, ffprobe, ffmpeg)
               for index, run in enumerate(runs)]
    walls = [entry["wall_seconds"] for entry in entries
             if entry["wall_seconds"] is not None]
    peaks = [entry["peak_metal_gib"] for entry in entries
             if entry["peak_metal_gib"] is not None]
    missing = []
    failures = []
    warnings = []
    for entry in entries:
        for name in entry["missing_metrics"]:
            if name not in missing:
                missing.append(name)
        failures.extend("run %d: %s" % (entry["index"], item)
                        for item in entry["failures"])
        warnings.extend("run %d: %s" % (entry["index"], item)
                        for item in entry["warnings"])
    if not runs:
        missing.append("runs")

    if any((run.get("exit_code") or 0) != 0 for run in runs):
        exit_code = 1
    elif missing or failures:
        exit_code = 3
    else:
        exit_code = 0
    status = "pass" if exit_code == 0 else "fail"

    required = {
        "wall_seconds": {"status": "missing" if "wall_seconds" in missing
                         else "present",
                         "value": statistics.median(walls) if walls else None},
        "peak_metal_gib": {"status": "missing" if "peak_metal_gib" in missing
                           else "present",
                           "value": max(peaks) if peaks else None},
        "video_stream": {"status": "missing" if "video_stream" in missing
                         else "present"},
        "audio_stream": {"status": "missing" if "audio_stream" in missing
                         else "present"},
        "frame_count": {"status": "missing" if "frame_count" in missing
                        else "present"},
        "av_sync": {"status": "missing" if "av_sync" in missing else "present"},
    }

    report = {
        "schema": SCHEMA_REPORT,
        "status": status,
        "generated_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "host": manifest.get("host"),
        "benchmark": manifest.get("benchmark"),
        "expect": manifest.get("expect"),
        "quality_required": bool(manifest.get("quality_required")),
        "runs": entries,
        "summary": {
            "runs_requested": len(runs),
            "runs_completed": sum(1 for run in runs
                                 if (run.get("exit_code") or 0) == 0),
            "wall_seconds_median": statistics.median(walls) if walls else None,
            "peak_metal_gib_max": max(peaks) if peaks else None,
        },
        "required_metrics": required,
        "missing_metrics": missing,
        "failures": failures,
        "warnings": warnings,
    }
    return report, exit_code


def _read_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_capture_env(path):
    values = {}
    notes = []
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key == "BENCH_NOTE":
                notes.append(value)
            else:
                values[key] = value
    values["_notes"] = notes
    return values


def _num(values, key):
    return _finite_float(values.get(key))


def _int(values, key):
    number = _finite_float(values.get(key))
    if number is None:
        return None
    return int(number) if number == int(number) else number


def _manifest_from_capture(capture_dir):
    """Rebuild the run manifest from the flat capture files."""
    env = _read_capture_env(os.path.join(capture_dir, "capture.env"))
    argv = []
    argv_path = os.path.join(capture_dir, "h3-argv.nul")
    if os.path.isfile(argv_path):
        with open(argv_path, "rb") as handle:
            raw = handle.read().decode("utf-8", "replace")
        argv = raw.split("\0")
        if argv and argv[-1] == "":
            argv.pop()
    runs = []
    tsv_path = os.path.join(capture_dir, "runs.tsv")
    if os.path.isfile(tsv_path):
        with open(tsv_path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line:
                    continue
                fields = line.split("\t")
                while len(fields) < 6:
                    fields.append("")
                index, exit_code, wall, output, profile, quality = fields[:6]
                try:
                    exit_code = int(exit_code)
                except ValueError:
                    exit_code = None
                runs.append({
                    "index": int(index) if index.isdigit() else index,
                    "exit_code": exit_code,
                    "wall_seconds": _finite_float(wall),
                    "output_path": output or None,
                    "profile_log": profile or None,
                    "quality_json": quality or None,
                    "peak_rss_kib": None,
                    "peak_rss_source": None,
                    "reference": env.get("BENCH_REFERENCE") or None,
                })
    manifest = {
        "schema": SCHEMA_MANIFEST,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "uname": env.get("HOST_UNAME"),
            "node": env.get("HOST_NODE"),
            "product": env.get("HOST_PRODUCT"),
            "chip": env.get("HOST_CHIP"),
        },
        "benchmark": {
            "name": "unified-h3",
            "preset": env.get("BENCH_PRESET"),
            "variant": env.get("BENCH_VARIANT"),
            "steps": _int(env, "BENCH_STEPS"),
            "width": _int(env, "BENCH_WIDTH"),
            "height": _int(env, "BENCH_HEIGHT"),
            "frames": _int(env, "BENCH_FRAMES"),
            "fps": _int(env, "BENCH_FPS"),
            "seed": _int(env, "BENCH_SEED"),
            "model_dir": env.get("BENCH_MODEL_DIR"),
            "prompt_sha256": env.get("BENCH_PROMPT_SHA256"),
            "h3_argv": argv,
            "notes": env.get("_notes") or [],
            "swap_before": env.get("SWAP_BEFORE") or None,
            "swap_after": env.get("SWAP_AFTER") or None,
            "strata_probe_before": env.get("STRATA_BEFORE") or None,
            "strata_probe_after": env.get("STRATA_AFTER") or None,
        },
        "expect": {
            "width": _int(env, "EXPECT_WIDTH"),
            "height": _int(env, "EXPECT_HEIGHT"),
            "frames": _int(env, "EXPECT_FRAMES"),
            "fps": _int(env, "EXPECT_FPS"),
            "av_tolerance_seconds": _num(env, "AV_TOLERANCE"),
        },
        "quality_required": env.get("QUALITY_REQUIRED") == "1",
        "runs": runs,
    }
    return manifest


def _summarise(report, report_path, exit_code):
    lines = []
    lines.append("spark-bench: %s (exit %d)" % (report["status"].upper(),
                                                exit_code))
    summary = report["summary"]
    if summary.get("wall_seconds_median") is not None:
        lines.append("  wall median      : %.3f s"
                     % summary["wall_seconds_median"])
    if summary.get("peak_metal_gib_max") is not None:
        lines.append("  peak Metal memory: %.3f GiB"
                     % summary["peak_metal_gib_max"])
    if report.get("missing_metrics"):
        lines.append("  MISSING          : %s"
                     % ", ".join(report["missing_metrics"]))
    for failure in report.get("failures") or []:
        lines.append("  FAIL             : %s" % (failure,))
    for warning in report.get("warnings") or []:
        lines.append("  warn             : %s" % (warning,))
    lines.append("  report           : %s" % (report_path,))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build and validate a Spark R03 unified-benchmark report")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest",
                        help="manifest JSON written by tools/spark_bench.sh")
    source.add_argument("--capture-dir",
                        help="run directory with capture.env, h3-argv.nul, runs.tsv")
    parser.add_argument("--report", required=True, help="output JSON path")
    parser.add_argument("--ffprobe", default=os.environ.get("FFPROBE", "ffprobe"))
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    try:
        if args.capture_dir:
            manifest = _manifest_from_capture(args.capture_dir)
        else:
            manifest = _read_json(args.manifest)
    except (OSError, ValueError) as exc:
        print("spark-bench: cannot read benchmark input: %s" % (exc,),
              file=sys.stderr)
        return 2
    if manifest.get("schema") != SCHEMA_MANIFEST:
        print("spark-bench: manifest schema %r is not %r"
              % (manifest.get("schema"), SCHEMA_MANIFEST), file=sys.stderr)
        return 2

    report, exit_code = build_report(manifest, args.ffprobe, args.ffmpeg)
    report_dir = os.path.dirname(os.path.abspath(args.report))
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)
    with open(args.report, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")
    if not args.quiet:
        print(_summarise(report, args.report, exit_code))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
