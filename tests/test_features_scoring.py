"""特征提取与评分公式的纯函数测试（不依赖真实数据）。"""

from __future__ import annotations

import unittest

import numpy as np

from bearing_diag.bands import aggregate_value, build_default_bands, excludes_any_band
from bearing_diag.characteristics import characteristic_frequencies, CWRU_DRIVE_END_6205
from bearing_diag.config import DetectorConfig
from bearing_diag.features import (
    SpectralPeak,
    amplitude_spectrum,
    as_valid_signal,
    harmonic_score_weights,
    is_valid_signal,
    peak_is_significant,
)
from bearing_diag.scoring import match_harmonic_series, match_sideband, score_band

FS = 48000.0
FREQS = characteristic_frequencies(CWRU_DRIVE_END_6205, 1797.0)


def peak(freq, amp, prominence=None, floor=0.01):
    """构造一个测试峰（突出度默认取幅值的 40%，保证能过 0.25 的因子门槛）。"""
    return SpectralPeak(
        freq=float(freq),
        amp=float(amp),
        prominence=float(amp * 0.4 if prominence is None else prominence),
        noise_floor=float(floor),
    )


class TestSignalValidation(unittest.TestCase):
    def test_rejects_non_array_and_bad_shape(self):
        self.assertFalse(is_valid_signal([1.0] * 100))
        self.assertFalse(is_valid_signal(np.zeros((10, 10))))
        self.assertFalse(is_valid_signal(np.zeros(10)))

    def test_rejects_non_finite_and_complex(self):
        bad = np.zeros(100)
        bad[5] = np.nan
        self.assertFalse(is_valid_signal(bad))
        self.assertFalse(is_valid_signal(np.zeros(100, dtype=complex)))

    def test_accepts_valid_and_casts(self):
        self.assertTrue(is_valid_signal(np.zeros(100, dtype=np.float32)))
        self.assertEqual(as_valid_signal(np.zeros(100, dtype=np.float32), "test").dtype, np.float64)

    def test_as_valid_signal_raises(self):
        with self.assertRaises(ValueError):
            as_valid_signal(np.zeros(3), "detect")

    def test_amplitude_spectrum_scaling(self):
        """1.0 幅值正弦（落在 FFT 频点上）应读到 1.0（便于与阈值对照）。"""
        cfg = DetectorConfig(fs=FS)
        n = 4800  # df = 10 Hz，1000 Hz 正好落在第 100 个 bin
        t = np.arange(n) / FS
        freq, amp = amplitude_spectrum(cfg, np.sin(2 * np.pi * 1000.0 * t))
        index = int(np.argmin(np.abs(freq - 1000.0)))
        self.assertAlmostEqual(float(amp[index]), 1.0, places=2)


class TestHarmonicScoring(unittest.TestCase):
    def test_weights(self):
        self.assertEqual(harmonic_score_weights(3), [1.0, 1 / 2 ** 0.75, 1 / 3 ** 0.75])

    def test_no_peaks_scores_zero(self):
        self.assertEqual(match_harmonic_series([], 100.0, 1.0, 3, 0.15).score, 0.0)

    def test_full_series_scores_high(self):
        """1..3 阶谐波都是全谱最强峰 → 分数接近 1。"""
        bpfo = FREQS.bpfo
        peaks = [peak(bpfo * k, 1.0) for k in (1, 2, 3)]
        result = match_harmonic_series(peaks, bpfo, 0.5, 3, 0.15)
        self.assertEqual(result.hit, 3)
        self.assertGreater(result.score, 0.99)

    def test_only_first_harmonic_scores_partial(self):
        bpfo = FREQS.bpfo
        peaks = [peak(bpfo, 1.0)] + [peak(bpfo * k, 0.0) for k in (2, 3)]
        result = match_harmonic_series(peaks, bpfo, 0.5, 3, 0.15)
        self.assertEqual(result.hit, 1)
        # 权重归一后只有基频贡献：1 / (1 + 1/2^0.75 + 1/3^0.75)
        self.assertAlmostEqual(result.score, 1.0 / sum(harmonic_score_weights(3)), places=6)

    def test_relative_amplitude_not_absolute(self):
        """分数只看「相对谱内最大峰」的幅值：整谱等比缩放不影响分数。"""
        bpfo = FREQS.bpfo
        base = [peak(bpfo, 1.0), peak(bpfo * 2, 0.5)]
        scaled = [peak(bpfo, 2.0), peak(bpfo * 2, 1.0)]
        self.assertAlmostEqual(
            match_harmonic_series(base, bpfo, 0.5, 2, 0.15).score,
            match_harmonic_series(scaled, bpfo, 0.5, 2, 0.15).score,
            places=12,
        )

    def test_weaker_harmonic_lowers_score_continuously(self):
        """2 阶谐波相对幅值从 0.5 降到 0.25 → 分数按权重线性下降（连续而非布尔）。"""
        bpfo = FREQS.bpfo
        strong = [peak(bpfo, 1.0), peak(bpfo * 2, 0.5)]
        weak = [peak(bpfo, 1.0), peak(bpfo * 2, 0.25)]
        s = match_harmonic_series(strong, bpfo, 0.5, 2, 0.15).score
        w = match_harmonic_series(weak, bpfo, 0.5, 2, 0.15).score
        weights = harmonic_score_weights(2)
        expected_gap = weights[1] * 0.25 / sum(weights)
        self.assertGreater(w, 0.0)
        self.assertAlmostEqual(s - w, expected_gap, places=12)

    def test_peak_is_significant_is_redundant_below_half(self):
        """prom_ratio <= 0.5 时阈值总是 1.5×噪声底，与寻峰判据一致 → 恒为真。"""
        p = peak(100.0, 1.0, prominence=0.02, floor=0.01)  # 突出度 = 2×底
        self.assertTrue(peak_is_significant(p, 0.15))
        strict = peak(100.0, 1.0, prominence=0.02, floor=0.01)
        self.assertFalse(peak_is_significant(strict, 5.0))  # 显式调大仍可生效


class TestSidebandScoring(unittest.TestCase):
    def test_requires_both_sides(self):
        """只出现左侧边带 → 0 分（单侧命中视为偶然峰）。"""
        center, step = FREQS.bpfi, FREQS.fr
        only_left = [peak(center, 1.0), peak(center - step, 0.6)]
        self.assertEqual(match_sideband(only_left, center, step, 0.5, 0.15).score, 0.0)

    def test_pair_scores(self):
        center, step = FREQS.bpfi, FREQS.fr
        peaks = [peak(center, 1.0), peak(center - step, 0.6), peak(center + step, 0.6)]
        result = match_sideband(peaks, center, step, 0.5, 0.15)
        self.assertEqual(result.hit, 1)
        self.assertGreater(result.score, 0.0)

    def test_uses_weaker_side(self):
        """强左弱右 → 取较小幅值，不因单侧强而虚高。"""
        center, step = FREQS.bpfi, FREQS.fr
        peaks = [peak(center, 1.0), peak(center - step, 1.0), peak(center + step, 0.1)]
        score = match_sideband(peaks, center, step, 0.5, 0.15).score
        self.assertLess(score, 0.2)


class TestScoreBand(unittest.TestCase):
    def test_outer_equals_harmonic(self):
        scores = score_band([peak(FREQS.bpfo, 1.0)], FREQS, 0.5)
        self.assertAlmostEqual(
            scores.outer_race,
            match_harmonic_series([peak(FREQS.bpfo, 1.0)], FREQS.bpfo, 0.5, 3, 0.15).score,
            places=12,
        )

    def test_inner_is_mean_of_harmonic_and_sideband(self):
        scores = score_band([peak(FREQS.bpfi, 1.0)], FREQS, 0.5)
        self.assertAlmostEqual(scores.inner_race, scores.bpfi_harmonic / 2.0, places=12)

    def test_ball_balanced_formula(self):
        peaks = [peak(FREQS.bsf, 1.0)]
        scores = score_band(peaks, FREQS, 0.5, ball_scoring="balanced")
        expected = 0.60 * scores.bsf_harmonic + 0.40 * max(
            scores.bsf_side_ftf, scores.bsf_side_fr
        )
        self.assertAlmostEqual(scores.rolling_element, expected, places=12)

    def test_ball_legacy_formula(self):
        peaks = [peak(FREQS.bsf, 1.0)]
        scores = score_band(peaks, FREQS, 0.5, ball_scoring="legacy")
        expected = 0.5 * scores.bsf_harmonic + 0.25 * scores.bsf_side_ftf + 0.25 * scores.bsf_side_fr
        self.assertAlmostEqual(scores.rolling_element, expected, places=12)

    def test_half_harmonic_zero_when_disabled(self):
        scores = score_band([peak(FREQS.bsf, 1.0)], FREQS, 0.5, half_harmonic_enabled=False)
        self.assertEqual(scores.bsf_half_harmonic, 0.0)

    def test_as_dict_keeps_legacy_keys(self):
        keys = set(score_band([], FREQS, 0.5).as_dict())
        self.assertEqual(
            keys,
            {
                "outer_race", "inner_race", "rolling_element",
                "score_bpfi_harm", "score_bpfi_side",
                "score_bsf_harm", "score_bsf_half",
                "score_bsf_side_ftf", "score_bsf_side_fr",
            },
        )


class TestBands(unittest.TestCase):
    def test_48k_band_layout(self):
        bands = build_default_bands(48000.0)
        self.assertEqual(len(bands), 6)
        self.assertEqual(bands[0], (960.0, 6000.0))
        self.assertEqual(bands[-1], (18000.0, 22800.0))
        for low, high in bands:
            self.assertGreaterEqual(low, 100.0)
            self.assertLess(high, 24000.0)

    def test_12k_band_layout(self):
        bands = build_default_bands(12000.0)
        self.assertEqual(bands[0], (240.0, 1500.0))
        self.assertEqual(bands[-1], (4500.0, 5700.0))

    def test_max_high_has_no_effect_with_default_threshold(self):
        """0.1×fs 的排除线低于所有候选带上沿 → max_high 等价 max_all（已知问题，仅告警）。"""
        cfg = DetectorConfig(fs=48000.0)
        self.assertFalse(excludes_any_band(cfg, build_default_bands(48000.0)))
        self.assertTrue(
            excludes_any_band(
                DetectorConfig(fs=48000.0, band_min_high_hz=10000.0),
                build_default_bands(48000.0),
            )
        )

    def test_aggregation(self):
        values = [0.1, 0.5, 0.3]
        self.assertEqual(aggregate_value(values, "max_all"), 0.5)
        self.assertEqual(aggregate_value(values, "median_topk"), 0.3)
        self.assertEqual(aggregate_value([], "max_all"), 0.0)


if __name__ == "__main__":
    unittest.main()
