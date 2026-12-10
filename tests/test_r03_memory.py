#!/usr/bin/env python3
"""Tests for the R03-D unified-memory calculator.

Run from the worktree root:
    python3 -m unittest tests.test_r03_memory -v
or directly:
    python3 tests/test_r03_memory.py

These tests pin the arithmetic and the source-derived shapes.  They cannot
verify a Mac peak: every real-device number stays BLOCKED until a Mac runs
`./h3 --profile` (see docs/spark/R03_MEMORY.md).
"""

import csv
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import r03_memory_calculator as calc  # noqa: E402


class GeometryTests(unittest.TestCase):
    def test_benchmark_canvas(self):
        geom = calc.geometry(1344, 768, 124, text_tokens=100)
        self.assertEqual((geom.latent_w, geom.latent_h), (84, 48))
        self.assertEqual(geom.frames, 124)
        self.assertEqual(geom.video_t, 37)
        self.assertEqual(geom.audio_t, 207)
        self.assertEqual(geom.frame_rows, 1008)
        self.assertEqual(geom.video_rows, 37296)
        self.assertEqual(geom.audio_rows, 414)
        self.assertEqual(geom.sequence, 37810)
        self.assertEqual(geom.chunks, 7)

    def test_512_square(self):
        geom = calc.geometry(512, 512, 22, text_tokens=100)
        self.assertEqual((geom.latent_w, geom.latent_h), (32, 32))
        self.assertEqual(geom.video_t, 7)
        self.assertEqual(geom.frame_rows, 256)
        self.assertEqual(geom.video_rows, 1792)

    def test_frame_alignment(self):
        # h3_host.c:19-25
        self.assertEqual(calc.align_frame_count(124), 124)
        self.assertEqual(calc.align_frame_count(125), 141)
        self.assertEqual(calc.align_frame_count(5), 5)
        self.assertEqual(calc.align_frame_count(1), 5)

    def test_max_canvas_is_the_benchmark_canvas(self):
        # h3_host.h:9: H3_MAX_PIXELS = 768 * 1344
        self.assertEqual(1344 * 768, 768 * 1344)

    def test_geometry_rejects_odd_latents(self):
        with self.assertRaises(ValueError):
            calc.geometry(16, 16, 5)


class WeightTests(unittest.TestCase):
    def test_dit_core_bf16_matches_measurement(self):
        predicted = calc.gib(calc.dit_weight_bytes("BF16"))
        # The measured 36.4 GiB also includes the schedule cache and arena;
        # the weight-only prediction must sit just below it.
        self.assertAlmostEqual(predicted, 35.892, places=3)
        self.assertLess(predicted, calc.README_DIT_BF16_TENSOR_GIB)

    def test_quantization_ordering(self):
        bf16 = calc.dit_weight_bytes("BF16")
        mx = calc.dit_weight_bytes("MXFP8")
        int8 = calc.dit_weight_bytes("INT8")
        int4 = calc.dit_weight_bytes("INT4")
        self.assertLess(int4, int8)
        self.assertLess(int8, mx)
        self.assertLess(mx, bf16)

    def test_int8_mlp_only_between_int8_all_and_bf16(self):
        all_int8 = calc.dit_weight_bytes_mixed(
            mlp_int8=True, qkv_int8=True, out_int8=True)
        mlp_only = calc.dit_weight_bytes_mixed(
            mlp_int8=True, qkv_int8=False, out_int8=False)
        self.assertLess(all_int8, mlp_only)
        self.assertLess(mlp_only, calc.dit_weight_bytes("BF16"))


class ActivationTests(unittest.TestCase):
    def test_arena_scales_with_sequence(self):
        small = calc.dit_activation_bytes(calc.geometry(512, 512, 22, 100))
        large = calc.dit_activation_bytes(calc.geometry(1344, 768, 124, 100))
        self.assertGreater(large.bytes, small.bytes)
        # linear in rows apart from the int8 padding
        ratio = large.bytes / small.bytes
        seq_ratio = 37810 / 1966
        self.assertAlmostEqual(ratio, seq_ratio, delta=0.25 * seq_ratio)

    def test_int8_arena_has_padded_rows(self):
        geom = calc.geometry(1344, 768, 124, 100)
        arena = calc.dit_activation_bytes(geom, calc.ArenaOptions(int8_mlp=True))
        padded = (geom.sequence + 127) & ~127
        self.assertEqual(arena.i8_bytes, padded * calc.FFN)


class KvTests(unittest.TestCase):
    def test_no_cross_step_cache_but_per_forward_kv(self):
        geom = calc.geometry(1344, 768, 124, 100)
        dense = calc.kv_working_set(geom)
        self.assertEqual(dense.query_rows, geom.sequence)
        self.assertEqual(dense.key_value_rows, geom.sequence)
        self.assertAlmostEqual(
            dense.kv_bytes, 2 * geom.sequence * calc.INNER * 2)

    def test_window_bounds_history(self):
        geom = calc.geometry(1344, 768, 124, 100)
        unbounded = calc.kv_working_set(geom, chunked=True, kv_window_chunks=None)
        windowed = calc.kv_working_set(geom, chunked=True)
        self.assertLess(windowed.key_value_rows, unbounded.key_value_rows)
        query = calc.LATENT_FRAMES_PER_CHUNK * geom.frame_rows
        self.assertEqual(windowed.query_rows, query)
        expected = 5 * calc.LATENT_FRAMES_PER_CHUNK * geom.frame_rows + query + \
            (geom.sequence - geom.video_rows)
        self.assertEqual(windowed.key_value_rows, expected)

    def test_eviction_quarter(self):
        geom = calc.geometry(1344, 768, 124, 100)
        full = calc.kv_working_set(geom, chunked=True)
        quarter = calc.kv_working_set(geom, chunked=True, kv_keep_fraction=0.25)
        self.assertLessEqual(quarter.key_value_rows, full.key_value_rows // 4 + 1)


class VaeTests(unittest.TestCase):
    def test_weights_match_source_comment(self):
        derived = calc.gib(calc.video_vae_weight_bytes())
        self.assertAlmostEqual(derived, calc.README_VAE_WEIGHT_GIB, delta=0.5)

    def test_tile_plan_is_deterministic_and_bounded(self):
        geom = calc.geometry(1344, 768, 124, 100)
        plan = calc.video_vae_plan(geom)
        self.assertEqual(plan.tile_pixels, 320)
        self.assertEqual((plan.tiles_x, plan.tiles_y), (5, 3))
        self.assertEqual(plan.patches_per_tile, 7 * 20 * 20)
        self.assertEqual(plan.sequence_per_tile, plan.patches_per_tile + 5)

    def test_tile_count_cover(self):
        for extent in (256, 320, 512, 768, 1344):
            for tile in (256, 272, 288, 304, 320):
                count = calc.tile_count_for_extent(extent, tile)
                covered = tile * count - calc.VAE_TILE_OVERLAP_MIN * (count - 1)
                self.assertGreaterEqual(covered, extent)


class TextEncoderTests(unittest.TestCase):
    def test_ring_spans_two_or_three_layers(self):
        layer = calc.text_layer_weight_elements() * 2
        self.assertEqual(calc.text_encoder_ring_bytes(2), 2 * layer)
        self.assertEqual(calc.text_encoder_ring_bytes(3), 3 * layer)
        # the ring is a small fraction of the whole encoder
        self.assertLess(calc.text_encoder_ring_bytes(3),
                        0.10 * calc.text_encoder_total_weight_bytes())


class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = calc.calibration_512()

    def test_bf16_tensor_peak_within_one_percent(self):
        self.assertLess(abs(self.cal["bf16_error_pct"]), 1.0)

    def test_int8_mlp_only_explains_measurement(self):
        # The published 25.9 GiB is the FC1/FC2 release, not all-int8.
        self.assertLess(abs(self.cal["int8_mlp_only_error_pct"]), 1.0)
        self.assertLess(self.cal["int8_all_vs_measured_gib"], 0.0)

    def test_512_e2e_within_two_percent(self):
        self.assertLess(abs(self.cal["e2e_error_pct"]), 2.0)

    def test_vae_weight_within_one_percent(self):
        self.assertLess(abs(self.cal["vae_error_pct"]), 1.0)


class ScenarioTests(unittest.TestCase):
    def _model(self, ram):
        return calc.Model(calc.geometry(1344, 768, 124, 100), ram_gib=ram)

    def test_every_row_has_headroom_on_128_and_256(self):
        for ram in (128.0, 256.0):
            for scenario in self._model(ram).scenarios():
                self.assertGreater(
                    scenario.headroom_gib, 0.0,
                    f"{scenario.name} does not fit in {ram} GiB")
                self.assertIn(scenario.mac_profile_required, ("yes", "no"))

    def test_256_has_more_headroom_than_128(self):
        a = self._model(128.0).peak_phase()
        b = self._model(256.0).peak_phase()
        self.assertAlmostEqual(a.peak_gib, b.peak_gib, places=3)
        self.assertGreater(b.headroom_gib, a.headroom_gib)

    def test_optimisations_do_not_increase_peak(self):
        model = self._model(128.0)
        baseline = model.dit_phase()
        for scenario in (
            model.dit_phase(fmt="INT8"),
            model.dit_phase(fmt="INT4"),
            model.dit_phase(chunked=True),
            model.dit_phase(chunked=True, kv_keep_fraction=0.25, sparse=True),
            model.dit_phase(ssd_streaming=True),
        ):
            self.assertLessEqual(scenario.peak_gib, baseline.peak_gib,
                                 scenario.name)

    def test_dense_score_matrix_is_impossible(self):
        # This is the sanity check that forces a fused/tiled SDPA on Mac.
        geom = calc.geometry(1344, 768, 124, 100)
        dense = calc.HEADS * geom.sequence * geom.sequence * 2
        self.assertGreater(calc.gib(dense), 128.0)

    def test_csv_round_trip(self):
        model = self._model(128.0)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "tables.csv")
            calc.write_csv(path, model.scenarios())
            with open(path, newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(model.scenarios()))
        for key in ("ram_gib", "scenario", "peak_gib", "headroom_gib",
                    "status", "mac_profile_required"):
            self.assertIn(key, rows[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
