#!/usr/bin/env python3
"""Tests for the R04 memory additions: SDPA workspace bounds, RoLA block
budgets, W4A8, VAE decode compute and the refreshed tables.

Run from the worktree root:
    python3 -m unittest tests.test_r04_memory -v
"""

import csv
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import r03_memory_calculator as calc  # noqa: E402


class WorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = calc.geometry(1344, 768, 124, 100)

    def test_modes_are_ordered(self):
        ordered = ["fused_headmajor", "fused_rowmajor", "tiled128",
                   "tiled512", "tiled1024", "dense"]
        values = [calc.sdpa_workspace_bytes(self.geom, mode)
                  for mode in ordered]
        self.assertEqual(values, sorted(values))
        self.assertLess(values[0], values[1])

    def test_dense_is_the_exact_score_matrix(self):
        expected = calc.HEADS * self.geom.sequence ** 2 * 2
        self.assertEqual(calc.dense_score_bytes(self.geom), expected)
        self.assertEqual(
            calc.sdpa_workspace_bytes(self.geom, "dense"), expected)
        self.assertGreater(calc.gib(expected), 128.0)

    def test_head_major_floor(self):
        # One output tensor, no transposes.
        floor = calc.geometry(1344, 768, 124, 100).sequence * calc.INNER * 2
        self.assertEqual(
            calc.sdpa_workspace_bytes(self.geom, "fused_headmajor"), floor)

    def test_row_major_adds_transposes(self):
        head = calc.sdpa_workspace_bytes(self.geom, "fused_headmajor")
        row = calc.sdpa_workspace_bytes(self.geom, "fused_rowmajor")
        self.assertEqual(row, 4 * head)

    def test_rola_caps_workspace(self):
        dense = calc.sdpa_workspace_bytes(self.geom, "dense")
        capped = calc.sdpa_workspace_bytes(
            self.geom, "dense", rola_keep_fraction=0.127)
        self.assertAlmostEqual(capped, dense * 0.127, places=3)

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            calc.sdpa_workspace_bytes(self.geom, "magic")


class RolaBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = calc.geometry(1344, 768, 124, 100)

    def test_topk_ratio_monotonic(self):
        ten = calc.rola_blocks(self.geom, topk_ratio=0.1)
        twenty = calc.rola_blocks(self.geom, topk_ratio=0.2)
        self.assertLess(ten["kept_blocks"], twenty["kept_blocks"])
        self.assertGreater(ten["kept_fraction"], 0.0)
        self.assertLess(ten["kept_fraction"], twenty["kept_fraction"])
        self.assertLess(twenty["kept_fraction"], 0.5)

    def test_block_counts_cover_sequence(self):
        blocks = calc.rola_blocks(self.geom)
        self.assertEqual(blocks["sequence_blocks"],
                         calc.ceil_div(self.geom.sequence, 64))
        self.assertEqual(blocks["video_blocks"],
                         calc.ceil_div(self.geom.video_rows, 64))
        self.assertEqual(blocks["block_map_bytes"],
                         calc.HEADS * blocks["sequence_blocks"] ** 2)

    def test_current_block_forced(self):
        blocks = calc.rola_blocks(self.geom, topk_ratio=0.001)
        self.assertGreaterEqual(blocks["selected_video_blocks"], 1)


class W4A8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = calc.geometry(1344, 768, 124, 100)

    def test_weight_bytes_match_int4(self):
        self.assertEqual(calc.dit_weight_bytes("W4A8"),
                         calc.dit_weight_bytes("INT4"))

    def test_bf16_activations_are_smaller_than_int8_path(self):
        model = calc.Model(self.geom)
        w4a8 = model.dit_phase(fmt="W4A8")
        int8 = model.dit_phase(fmt="INT8")
        self.assertLess(w4a8.activations_gib, int8.activations_gib)
        self.assertLess(w4a8.peak_gib, int8.peak_gib)

    def test_w4a8_does_not_add_dequant_staging_by_default(self):
        # The fused kernel dequantises into threadgroup memory
        # (docs/spark/R03_METAL_BACKENDS.md §6.2); no full BF16 block is kept.
        model = calc.Model(self.geom)
        w4a8 = model.dit_phase(fmt="W4A8")
        int4 = model.dit_phase(fmt="INT4")
        self.assertLess(w4a8.activations_gib, int4.activations_gib)


class VaeComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geom = calc.geometry(1344, 768, 124, 100)

    def test_flops(self):
        flops = calc.video_vae_flops(self.geom)
        self.assertAlmostEqual(flops / 1e12, 1666.7, delta=1.0)

    def test_eighty_seconds_implies_about_21_tflops(self):
        self.assertAlmostEqual(calc.vae_decode_seconds(self.geom, 21.0),
                               79.4, delta=0.5)

    def test_seconds_are_monotonic_in_throughput(self):
        slow = calc.vae_decode_seconds(self.geom, 5.0)
        fast = calc.vae_decode_seconds(self.geom, 45.0)
        self.assertGreater(slow, fast)
        self.assertAlmostEqual(fast, 37.0, delta=0.5)

    def test_tile_plan_is_the_same_as_the_r03_model(self):
        plan = calc.video_vae_plan(self.geom)
        self.assertEqual((plan.tiles_x, plan.tiles_y), (5, 3))
        self.assertEqual(plan.tile_pixels, 320)


class R04ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = calc.Model(calc.geometry(1344, 768, 124, 100), ram_gib=128)
        cls.rows = cls.model.r04_scenarios()

    def test_dense_does_not_fit_but_everything_else_does(self):
        overflow = [row.name for row in self.rows if row.headroom_gib < 0]
        self.assertEqual(overflow, ["ws_dense_scores"])
        for row in self.rows:
            if row.name != "ws_dense_scores":
                self.assertGreater(row.headroom_gib, 0.0, row.name)

    def test_every_row_explains_what_would_change_it(self):
        for row in self.rows:
            self.assertTrue(row.what_would_change, row.name)

    def test_256_holds_dense_raw_but_not_recommended(self):
        # At 256 GiB the fully materialised scores fit in raw RAM (196 GiB
        # peak) but exceed Metal's ~75% recommended working set, and the Mac
        # also hosts Strata (~27 GiB). So it is a bound, not a viable mode.
        model = calc.Model(calc.geometry(1344, 768, 124, 100), ram_gib=256)
        dense = [row for row in model.r04_scenarios()
                 if row.name == "ws_dense_scores"][0]
        self.assertGreater(dense.headroom_gib, 0.0)
        self.assertLess(dense.headroom_vs_recommended_gib, 0.0)

    def test_best_combined_beats_baseline(self):
        by_name = {row.name: row for row in self.rows}
        self.assertLess(by_name["best_combined_w4a8"].peak_gib,
                        by_name["ws_fused_rowmajor"].peak_gib)
        self.assertLess(by_name["best_combined_w4a8_ssd"].peak_gib,
                        by_name["best_combined_w4a8"].peak_gib)

    def test_vae_share_row_is_labelled_estimate(self):
        vae = [row for row in self.rows
               if row.name == "phase:video_vae_flops"][0]
        self.assertEqual(vae.status, "ESTIMATE")
        self.assertIn("TFLOP", vae.description)
        self.assertIn("80 s implies", vae.what_would_change)

    def test_csv_has_what_would_change(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "r04.csv")
            calc.write_csv(path, self.rows)
            with open(path, newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), len(self.rows))
        self.assertIn("what_would_change", rows[0])
        self.assertTrue(all(row["what_would_change"] for row in rows))


class CalibrationUnchangedTests(unittest.TestCase):
    def test_r03_calibration_still_holds(self):
        cal = calc.calibration_512()
        self.assertLess(abs(cal["bf16_error_pct"]), 1.0)
        self.assertLess(abs(cal["int8_mlp_only_error_pct"]), 1.0)
        self.assertLess(abs(cal["e2e_error_pct"]), 2.0)
        self.assertLess(abs(cal["vae_error_pct"]), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
