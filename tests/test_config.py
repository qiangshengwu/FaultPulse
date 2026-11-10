"""配置与参数校验测试。"""

from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError

from bearing_diag.config import (
    DEFAULT_BEARING_THRESHOLDS,
    DEFAULT_ROTOR_THRESHOLD,
    DetectorConfig,
)


class TestDefaults(unittest.TestCase):
    def test_default_thresholds_are_locked(self):
        """阈值是准确率基线的一部分，改动必须同步更新 docs/准确率基线.md。"""
        self.assertEqual(
            DEFAULT_BEARING_THRESHOLDS,
            {"outer_race": 0.338, "inner_race": 0.280, "rolling_element": 0.241},
        )
        self.assertAlmostEqual(DEFAULT_ROTOR_THRESHOLD, 0.60)

    def test_default_config_carries_production_values(self):
        cfg = DetectorConfig(fs=48000.0)
        self.assertEqual(cfg.hp_cutoff, 800.0)
        self.assertEqual(cfg.lp_cutoff_env, 1000.0)
        self.assertEqual(cfg.band_aggregation, "max_high")
        self.assertEqual(cfg.ball_scoring, "balanced")
        self.assertTrue(cfg.ball_half_harmonic)
        # 0.05：闸值 0.07 会误杀 12k 风扇端 288.mat（真实滚珠故障），见 docs/滚珠专项.md
        self.assertEqual(cfg.precheck_threshold, 0.05)
        self.assertEqual(cfg.precheck_band_spec, "full")

    def test_adaptive_band_min_high(self):
        """None → 0.1×fs（48k→4800、12k→1200）；旧注释写的 9600/2400 是 0.2×fs。"""
        self.assertAlmostEqual(DetectorConfig(fs=48000.0).effective_band_min_high_hz, 4800.0)
        self.assertAlmostEqual(DetectorConfig(fs=12000.0).effective_band_min_high_hz, 1200.0)
        self.assertAlmostEqual(
            DetectorConfig(fs=48000.0, band_min_high_hz=10000.0).effective_band_min_high_hz,
            10000.0,
        )

    def test_config_is_immutable(self):
        cfg = DetectorConfig(fs=48000.0)
        with self.assertRaises(FrozenInstanceError):
            cfg.fs = 12000.0  # type: ignore[misc]

    def test_thresholds_default_is_copied_per_instance(self):
        """每个实例拿到独立的 dict，避免一个实例改阈值污染另一个。"""
        a = DetectorConfig(fs=48000.0)
        b = DetectorConfig(fs=48000.0)
        self.assertIsNot(a.bearing_thresholds, b.bearing_thresholds)


class TestValidation(unittest.TestCase):
    def test_rejects_bad_fs(self):
        for fs in (0.0, -1.0, float("nan")):
            with self.assertRaises(ValueError):
                DetectorConfig(fs=fs)

    def test_rejects_cutoffs_out_of_range(self):
        with self.assertRaises(ValueError):
            DetectorConfig(fs=12000.0, hp_cutoff=6000.0)
        with self.assertRaises(ValueError):
            DetectorConfig(fs=12000.0, lp_cutoff_env=6000.0)

    def test_rejects_bad_enums(self):
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, band_aggregation="median")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, ball_scoring="legacy2")  # type: ignore[arg-type]

    def test_rejects_bad_precheck_band(self):
        for band in ((1000.0, 900.0), (0.0, 1000.0), (100.0, 24000.0)):
            with self.assertRaises(ValueError):
                DetectorConfig(fs=48000.0, precheck_band=band)

    def test_rejects_incomplete_thresholds(self):
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, bearing_thresholds={"outer_race": 0.3})

    def test_rejects_out_of_range_ratio(self):
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, tol_ratio=0.0)
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, prom_ratio=1.2)
        with self.assertRaises(ValueError):
            DetectorConfig(fs=48000.0, band_min_high_hz=-1.0)


if __name__ == "__main__":
    unittest.main()
