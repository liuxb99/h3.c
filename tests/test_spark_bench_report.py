#!/usr/bin/env python3
"""Unit tests for tools/spark_bench_report.py (portable, no Mac needed).

Run: python3 tests/test_spark_bench_report.py
"""

import json
import os
import stat
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import spark_bench_report as sbr  # noqa: E402

PROFILE_LINE = (
    "h3 profile: Metal context            total          wall=   1.234s "
    "encode=  0.100s wait=   0.200s root-gpu=  0.300s peak=  12.345GiB "
    "alloc=   1.000GiB submissions=10 direct=1 linear=2 conv=0 attention=3"
)
PROFILE_LINE_DIT = (
    "h3 profile: H3 DiT                   GPU Euler denoise wall=   0.500s "
    "encode=  0.050s wait=   0.100s root-gpu=  0.150s peak=  10.000GiB "
    "alloc=   0.500GiB submissions=5 direct=0 linear=1 conv=0 attention=2"
)

FFPROBE_OK = {
    "streams": [
        {"codec_type": "video", "codec_name": "h264", "width": 1344,
         "height": 768, "avg_frame_rate": "24/1", "nb_frames": "124",
         "duration": "5.166667"},
        {"codec_type": "audio", "codec_name": "aac", "sample_rate": "32000",
         "channels": 2, "duration": "5.170000"},
    ],
    "format": {"duration": "5.170000", "size": "12345",
               "format_name": "mov,mp4,m4a,3gp,3g2,mj2"},
}


def write_executable(path, text):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR | stat.S_IXGRP)


def fake_ffprobe(directory, payload):
    path = os.path.join(directory, "ffprobe-fake")
    write_executable(path, "#!/bin/sh\ncat <<'JSON'\n%s\nJSON\n"
                     % json.dumps(payload))
    return path


def base_manifest(tmp, ffprobe, **overrides):
    output = os.path.join(tmp, "out.mp4")
    if not os.path.exists(output):
        with open(output, "wb") as handle:
            handle.write(b"not really an mp4")
    profile = os.path.join(tmp, "run-0.stderr.log")
    with open(profile, "w", encoding="utf-8") as handle:
        handle.write(PROFILE_LINE + "\n" + PROFILE_LINE_DIT + "\n")
    manifest = {
        "schema": sbr.SCHEMA_MANIFEST,
        "host": {"uname": "Darwin arm64", "node": "mac-studio",
                 "product": "macOS test", "chip": "Apple M-test"},
        "benchmark": {"name": "unified-h3", "preset": "anyflow2",
                      "variant": "baseline", "steps": 4, "width": 1344,
                      "height": 768, "frames": 124, "fps": 24, "seed": 42,
                      "model_dir": "/models/h3", "prompt_sha256": "deadbeef",
                      "h3_argv": ["h3", "-d", "/models/h3"], "notes": []},
        "expect": {"width": 1344, "height": 768, "frames": 124, "fps": 24,
                   "av_tolerance_seconds": 1.0 / 24.0},
        "quality_required": False,
        "runs": [{"index": 0, "exit_code": 0, "wall_seconds": 123.5,
                  "output_path": output, "profile_log": profile,
                  "quality_json": None, "peak_rss_kib": None,
                  "reference": None}],
    }
    manifest.update(overrides)
    return manifest


class ParseProfileTest(unittest.TestCase):
    def test_peak_is_max_and_phases_parsed(self):
        peak, phases = sbr.parse_profile(PROFILE_LINE + "\n" + PROFILE_LINE_DIT)
        self.assertAlmostEqual(peak, 12.345)
        self.assertEqual(len(phases), 2)
        self.assertEqual(phases[0]["label"], "Metal context")
        self.assertEqual(phases[0]["phase"], "total")
        self.assertEqual(phases[1]["label"], "H3 DiT")
        self.assertEqual(phases[1]["phase"], "GPU Euler denoise")
        self.assertAlmostEqual(phases[1]["wall_seconds"], 0.5)

    def test_no_profile_lines_means_no_peak(self):
        peak, phases = sbr.parse_profile("h3: wrote out.mp4\n")
        self.assertIsNone(peak)
        self.assertEqual(phases, [])


class ParseRssTest(unittest.TestCase):
    def test_bsd_time_l_bytes(self):
        text = "    123456789  maximum resident set size\n"
        kib, source = sbr.parse_peak_rss_kib(text)
        self.assertEqual(kib, 123456789 // 1024)
        self.assertEqual(source, "bsd-time-l")

    def test_gnu_time_v_kib(self):
        text = "\tMaximum resident set size (kbytes): 4242\n"
        kib, source = sbr.parse_peak_rss_kib(text)
        self.assertEqual(kib, 4242)
        self.assertEqual(source, "gnu-time-v")

    def test_absent(self):
        self.assertEqual(sbr.parse_peak_rss_kib("nothing"), (None, None))


class BuildReportTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = self.tmpdir.name
        self.ffprobe = fake_ffprobe(self.tmp, FFPROBE_OK)

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_valid_run_passes(self):
        report, code = sbr.build_report(
            base_manifest(self.tmp, self.ffprobe), self.ffprobe, "ffmpeg")
        self.assertEqual(code, 0)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["missing_metrics"], [])
        self.assertEqual(report["required_metrics"]["peak_metal_gib"]["value"],
                         12.345)
        run = report["runs"][0]
        self.assertEqual(run["output"]["video"]["codec"], "h264")
        self.assertEqual(run["output"]["frame_count"], 124)
        self.assertEqual(run["output"]["av_sync"]["status"], "pass")
        self.assertEqual(run["quality"]["status"], "not_tested")

    def test_missing_peak_fails_honestly(self):
        manifest = base_manifest(self.tmp, self.ffprobe)
        with open(manifest["runs"][0]["profile_log"], "w") as handle:
            handle.write("h3: wrote out.mp4\n")
        report, code = sbr.build_report(manifest, self.ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        self.assertEqual(report["status"], "fail")
        self.assertIn("peak_metal_gib", report["missing_metrics"])

    def test_av_sync_out_of_tolerance(self):
        payload = json.loads(json.dumps(FFPROBE_OK))
        payload["streams"][1]["duration"] = "6.0"
        ffprobe = fake_ffprobe(self.tmp, payload)
        report, code = sbr.build_report(
            base_manifest(self.tmp, ffprobe, quality_required=False),
            ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        av = report["runs"][0]["output"]["av_sync"]
        self.assertEqual(av["status"], "fail")
        self.assertAlmostEqual(av["delta_seconds"], 6.0 - 5.166667, places=5)

    def test_wrong_resolution_and_frames(self):
        payload = json.loads(json.dumps(FFPROBE_OK))
        payload["streams"][0]["width"] = 864
        payload["streams"][0]["nb_frames"] = "56"
        ffprobe = fake_ffprobe(self.tmp, payload)
        report, code = sbr.build_report(base_manifest(self.tmp, ffprobe),
                                        ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        joined = " ".join(report["failures"])
        self.assertIn("width", joined)
        self.assertIn("frame count", joined)

    def test_missing_audio_stream(self):
        payload = json.loads(json.dumps(FFPROBE_OK))
        payload["streams"] = [payload["streams"][0]]
        ffprobe = fake_ffprobe(self.tmp, payload)
        report, code = sbr.build_report(base_manifest(self.tmp, ffprobe),
                                        ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        self.assertIn("audio_stream", report["missing_metrics"])
        self.assertIn("av_sync", report["missing_metrics"])

    def test_h3_exit_nonzero(self):
        manifest = base_manifest(self.tmp, self.ffprobe)
        manifest["runs"][0]["exit_code"] = 1
        report, code = sbr.build_report(manifest, self.ffprobe, "ffmpeg")
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")

    def test_quality_required_without_reference_fails(self):
        manifest = base_manifest(self.tmp, self.ffprobe, quality_required=True)
        report, code = sbr.build_report(manifest, self.ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        self.assertEqual(report["runs"][0]["quality"]["status"], "not_tested")
        self.assertIn("quality required", " ".join(report["failures"]))

    def test_missing_output_mp4(self):
        manifest = base_manifest(self.tmp, self.ffprobe)
        manifest["runs"][0]["output_path"] = os.path.join(self.tmp, "nope.mp4")
        report, code = sbr.build_report(manifest, self.ffprobe, "ffmpeg")
        self.assertEqual(code, 3)
        self.assertIn("output_mp4", report["missing_metrics"])


class CaptureManifestTest(unittest.TestCase):
    def test_capture_dir_is_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "capture.env"), "w") as handle:
                handle.write("HOST_UNAME=Darwin arm64\n"
                             "BENCH_PRESET=pika-flex\n"
                             "BENCH_VARIANT=ab-reuse2\n"
                             "BENCH_STEPS=6\n"
                             "BENCH_WIDTH=1344\n"
                             "BENCH_HEIGHT=768\n"
                             "BENCH_FRAMES=124\n"
                             "BENCH_FPS=24\n"
                             "BENCH_SEED=7\n"
                             "BENCH_MODEL_DIR=/models/h3\n"
                             "BENCH_PROMPT_SHA256=abc\n"
                             "EXPECT_WIDTH=1344\nEXPECT_HEIGHT=768\n"
                             "EXPECT_FRAMES=124\nEXPECT_FPS=24\n"
                             "AV_TOLERANCE=0.041666667\n"
                             "QUALITY_REQUIRED=1\n"
                             "BENCH_NOTE=first note\n")
            with open(os.path.join(tmp, "h3-argv.nul"), "wb") as handle:
                handle.write(b"-d\0/models/h3\0--steps\0" + b"6\0")
            with open(os.path.join(tmp, "runs.tsv"), "w") as handle:
                handle.write("0\t0\t42.5\t/out/run-0.mp4\t/out/run-0.log\t\n")
            manifest = sbr._manifest_from_capture(tmp)
            self.assertEqual(manifest["benchmark"]["preset"], "pika-flex")
            self.assertEqual(manifest["benchmark"]["steps"], 6)
            self.assertEqual(manifest["benchmark"]["h3_argv"],
                             ["-d", "/models/h3", "--steps", "6"])
            self.assertEqual(manifest["benchmark"]["notes"], ["first note"])
            self.assertTrue(manifest["quality_required"])
            self.assertEqual(manifest["runs"][0]["wall_seconds"], 42.5)
            self.assertEqual(manifest["runs"][0]["exit_code"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
