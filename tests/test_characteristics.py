"""轴承运动学（特征频率）测试。"""

from __future__ import annotations

import unittest

from bearing_diag.characteristics import (
    BEARING_REGISTRY,
    BearingFrequencies,
    BearingGeometry,
    CWRU_DRIVE_END_6205,
    CWRU_FAN_END_6203,
    calculate_fault_frequencies,
    characteristic_frequencies,
)


class TestGeometry(unittest.TestCase):
    def test_cwru_constants(self):
        self.assertEqual(CWRU_DRIVE_END_6205, BearingGeometry(7.94, 39.04, 9, 0.0))
        self.assertEqual(CWRU_FAN_END_6203, BearingGeometry(6.746, 28.50, 8, 0.0))
        self.assertEqual(BEARING_REGISTRY["de"], CWRU_DRIVE_END_6205)
        self.assertEqual(BEARING_REGISTRY["fe"], CWRU_FAN_END_6203)

    def test_rejects_illegal_geometry(self):
        with self.assertRaises(ValueError):
            BearingGeometry(40.0, 39.0, 9)     # d >= D
        with self.assertRaises(ValueError):
            BearingGeometry(7.94, 39.04, 0)    # n < 1
        with self.assertRaises(ValueError):
            BearingGeometry(7.94, 39.04, 9.5)  # n 非整数

    def test_mapping_roundtrip(self):
        mapping = CWRU_DRIVE_END_6205.to_mapping()
        self.assertEqual(BearingGeometry.from_mapping(mapping), CWRU_DRIVE_END_6205)


class TestFrequencies(unittest.TestCase):
    def test_6205_multipliers_at_1797rpm(self):
        """BPFO 3.585×fr / BPFI 5.415×fr / BSF 2.357×fr / FTF 0.398×fr（CWRU 官方口径）。"""
        freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, 1797.0)
        self.assertAlmostEqual(freqs.fr, 29.95, places=2)
        self.assertAlmostEqual(freqs.bpfo_ratio, 3.585, places=3)
        self.assertAlmostEqual(freqs.bpfi_ratio, 5.415, places=3)
        self.assertAlmostEqual(freqs.bsf_ratio, 2.357, places=3)
        self.assertAlmostEqual(freqs.ftf_ratio, 0.398, places=3)

    def test_6203_half_harmonic_guard_disables(self):
        """6203 的 BSF/2 ≈ 0.997×fr，几乎贴住转频 → 守卫值远小于 0.15。"""
        freqs = characteristic_frequencies(CWRU_FAN_END_6203, 1797.0)
        self.assertAlmostEqual(freqs.bsf / 2.0 / freqs.fr, 0.997, places=3)
        self.assertLess(freqs.bsf_half_guard_value(), 0.15)

    def test_6205_half_harmonic_guard_enables(self):
        freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, 1797.0)
        self.assertAlmostEqual(freqs.bsf_half_guard_value(), 0.1784, places=4)
        self.assertGreaterEqual(freqs.bsf_half_guard_value(), 0.15)

    def test_guard_value_formula(self):
        freqs = BearingFrequencies(fr=10.0, bpfo=35.0, bpfi=54.0, bsf=20.0, ftf=4.0)
        self.assertAlmostEqual(freqs.bsf_half_guard_value(), abs(10.0 - 10.0) / 10.0)

    def test_rejects_bad_rpm(self):
        for rpm in (0.0, -5.0, float("inf")):
            with self.assertRaises(ValueError):
                characteristic_frequencies(CWRU_DRIVE_END_6205, rpm)

    def test_legacy_calculate_fault_frequencies(self):
        """旧接口 ``dict + rpm`` → ``(BPFO, BPFI, BSF, FTF)`` 元组，数值与新接口一致。"""
        params = CWRU_DRIVE_END_6205.to_mapping()
        legacy = calculate_fault_frequencies(params, 1797.0)
        new = characteristic_frequencies(CWRU_DRIVE_END_6205, 1797.0).as_tuple()
        self.assertEqual(len(legacy), 4)
        for a, b in zip(legacy, new):
            self.assertAlmostEqual(a, b, places=12)


if __name__ == "__main__":
    unittest.main()
