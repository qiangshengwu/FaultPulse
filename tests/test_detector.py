"""检测器端到端行为测试（合成信号，不依赖真实数据）。"""

from __future__ import annotations

import unittest

import numpy as np

from bearing_diag.characteristics import (
    CWRU_DRIVE_END_6205,
    CWRU_FAN_END_6203,
    characteristic_frequencies,
)
from bearing_diag.config import DetectorConfig
from bearing_diag.detector import VibrationFaultDetector

FS = 48000.0
RPM = 1480.0


def _fault_signal(freqs, seconds=2.0, carrier=8000.0, noise=0.10, seed=42):
    """注入 BPFI 重复率冲击调幅信号。"""
    t = np.arange(int(FS * seconds)) / FS
    rng = np.random.default_rng(seed)
    phase = (t * freqs.bpfi) % 1.0
    pulses = np.exp(-0.5 * ((phase - 0.15) / 0.04) ** 2)
    wave = 0.02 * np.sin(2 * np.pi * freqs.fr * t)
    wave += (1.0 + 2.0 * pulses) * 0.8 * np.sin(2 * np.pi * carrier * t)
    wave += noise * rng.standard_normal(t.size)
    return wave


def _clean_rotor(freqs, seconds=2.0):
    """只有 1×/2×/3× 转频的干净转子信号（无高频冲击）。"""
    t = np.arange(int(FS * seconds)) / FS
    return (
        0.5 * np.sin(2 * np.pi * freqs.fr * t)
        + 0.2 * np.sin(2 * np.pi * 2.0 * freqs.fr * t)
        + 0.1 * np.sin(2 * np.pi * 3.0 * freqs.fr * t)
    )


class TestDetectBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, RPM)
        cls.detector = VibrationFaultDetector(fs=FS)

    def test_detects_injected_inner_race(self):
        """注入 BPFI 冲击后，三类分里内圈应最高且超过阈值。"""
        result = self.detector.detect(_fault_signal(self.freqs), self.freqs)
        self.assertGreaterEqual(
            result.scores["inner_race"],
            self.detector.config.bearing_thresholds["inner_race"],
        )
        self.assertEqual(result.max_bearing.name, "inner_race")
        self.assertIn("轴承", result.fault_result)
        self.assertFalse(result.precheck_skipped)

    def test_precheck_blocks_clean_rotor(self):
        """无高频冲击的健康信号应被 Level-0 拦截，且不进入频带扫描。"""
        result = self.detector.detect(_clean_rotor(self.freqs), self.freqs)
        self.assertTrue(result.precheck.enabled)
        self.assertFalse(result.precheck.passed)
        self.assertTrue(result.precheck_skipped)
        self.assertLess(result.precheck.max_score, self.detector.config.precheck_threshold)
        # 干净转子信号可能触发转子类指标（1× 很强），但不应报轴承故障
        self.assertNotIn("轴承", result.fault_result)

    def test_precheck_disabled_runs_full_analysis(self):
        detector = VibrationFaultDetector(fs=FS, precheck_band=None)
        result = detector.detect(_clean_rotor(self.freqs), self.freqs)
        self.assertFalse(result.precheck.enabled)
        self.assertFalse(result.precheck_skipped)
        self.assertGreater(len(result.resonance_bands), 0)

    def test_half_harmonic_guard(self):
        de = VibrationFaultDetector(fs=FS)
        fe = VibrationFaultDetector(fs=FS, ball_half_harmonic=False)
        self.assertTrue(de.half_harmonic_enabled(characteristic_frequencies(CWRU_DRIVE_END_6205, RPM)))
        # 6203 的 BSF/2 贴住转频 → 自动停用
        self.assertFalse(de.half_harmonic_enabled(characteristic_frequencies(CWRU_FAN_END_6203, RPM)))
        self.assertFalse(fe.half_harmonic_enabled(characteristic_frequencies(CWRU_DRIVE_END_6205, RPM)))

    def test_thresholds_drive_fault_result(self):
        """P1-1 回归：`fault_result` 必须与逐类阈值一致，不能再用内部硬编码 0.30。"""
        wave = _fault_signal(self.freqs)
        strict = VibrationFaultDetector(
            fs=FS, bearing_thresholds={"outer_race": 0.99, "inner_race": 0.99, "rolling_element": 0.99}
        )
        result = strict.detect(wave, self.freqs)
        self.assertNotIn("轴承", result.fault_result)

        loose = VibrationFaultDetector(
            fs=FS, bearing_thresholds={"outer_race": 0.0, "inner_race": 0.0, "rolling_element": 0.0}
        )
        self.assertIn("轴承", loose.detect(wave, self.freqs).fault_result)

    def test_precheck_band_is_envelope_bandwidth(self):
        """P2-2 回归：前置校验记录的是包络有效带宽 (0, lp_cutoff_env)，不是原始带通范围。"""
        result = self.detector.detect(_clean_rotor(self.freqs), self.freqs)
        self.assertEqual(result.precheck.band_hz, (0.0, self.detector.config.lp_cutoff_env))

    def test_aggregation_reported(self):
        """P2-1 回归：结果里报告实际聚合口径，而不是旧的固定字符串。"""
        result = self.detector.detect(_clean_rotor(self.freqs), self.freqs)
        self.assertEqual(result.aggregation, self.detector.config.band_aggregation)

    def test_five_argument_call_matches_object_call(self):
        result_a = self.detector.detect(_fault_signal(self.freqs), self.freqs)
        result_b = self.detector.detect(
            _fault_signal(self.freqs),
            RPM,
            self.freqs.bpfo,
            self.freqs.bpfi,
            self.freqs.bsf,
            self.freqs.ftf,
        )
        self.assertAlmostEqual(result_a.fr, result_b.fr, places=12)
        self.assertAlmostEqual(result_a.tol, result_b.tol, places=12)

    def test_legacy_dict_keys(self):
        result = self.detector.detect(_fault_signal(self.freqs), self.freqs)
        legacy = result.to_legacy_dict()
        expected = {
            "fr", "tol", "frequency_resolution", "scores", "max_rotor", "max_bearing",
            "max_key", "max_confidence", "fault_result", "diagnoses", "details",
            "resonance_band_analysis", "peaks_full", "peaks_env", "precheck",
            "score_semantics", "resonance_band_selection",
        }
        self.assertEqual(set(legacy), expected)
        self.assertEqual(
            legacy["scores"],
            {**result.scores},
        )

    def test_score_semantics_is_explicit(self):
        result = self.detector.detect(_fault_signal(self.freqs), self.freqs)
        self.assertEqual(result.score_semantics, "heuristic_score_not_calibrated_probability")

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            self.detector.detect(np.zeros(10), self.freqs)
        with self.assertRaises(ValueError):
            self.detector.detect(
                np.zeros(int(FS)), 0.0, 100.0, 150.0, 60.0, 10.0
            )

    def test_detector_is_reusable_from_config(self):
        config = DetectorConfig(fs=FS, band_aggregation="max_all")
        detector = VibrationFaultDetector(config)
        self.assertEqual(detector.config.band_aggregation, "max_all")
        self.assertGreater(len(detector.bands), 0)


if __name__ == "__main__":
    unittest.main()
