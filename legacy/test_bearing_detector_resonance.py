"""VibrationFaultDetector_optimized.py 的基础回归测试。
运行：python -m unittest -v test_vibration_fault_detector.py
这些测试验证基础行为，不代表真实故障分类准确率。
"""
import unittest
import numpy as np
from bearing_detector_resonance import VibrationFaultDetector


class TestVibrationFaultDetector(unittest.TestCase):
    def test_fft_amplitude_even_length(self):
        fs, n, f0 = 1000.0, 1000, 50.0
        t = np.arange(n) / fs
        detector = VibrationFaultDetector(fs=fs, hp_cutoff=100, lp_cutoff_env=80)
        freq, amp = detector.fft_spectrum(np.sin(2 * np.pi * f0 * t))
        self.assertAlmostEqual(float(amp[np.argmin(abs(freq - f0))]), 1.0, places=6)

    def test_fft_amplitude_odd_length(self):
        fs, n, f0 = 1001.0, 1001, 100.0
        t = np.arange(n) / fs
        detector = VibrationFaultDetector(fs=fs, hp_cutoff=100, lp_cutoff_env=80)
        freq, amp = detector.fft_spectrum(np.sin(2 * np.pi * f0 * t))
        self.assertAlmostEqual(float(amp[np.argmin(abs(freq - f0))]), 1.0, places=2)

    def test_rejects_invalid_fs(self):
        with self.assertRaises(ValueError):
            VibrationFaultDetector(fs=0)

    def test_rejects_nonfinite_signal(self):
        detector = VibrationFaultDetector(fs=10000, hp_cutoff=800, lp_cutoff_env=1000)
        signal = np.ones(128)
        signal[10] = np.nan
        with self.assertRaises(ValueError):
            detector.detect(signal, 1480, 89, 133, 57, 9.9)

    def test_detect_returns_legacy_and_diagnostic_fields(self):
        fs, n = 10000.0, 20000
        t = np.arange(n) / fs
        rpm = 1480.0
        fr = rpm / 60.0
        bpfo, bpfi, bsf, ftf = 89.0, 133.0, 57.0, 9.9
        rng = np.random.default_rng(42)
        phase = (t * bpfi) % 1.0
        pulse_train = np.exp(-0.5 * ((phase - 0.15) / 0.04) ** 2)
        wave = 0.02 * np.sin(2 * np.pi * fr * t)
        wave += (1 + 2 * pulse_train) * 0.8 * np.sin(2 * np.pi * 2500 * t)
        wave += 0.1 * rng.standard_normal(n)
        detector = VibrationFaultDetector(fs=fs, hp_cutoff=800, lp_cutoff_env=1000, tol_ratio=0.03)
        result = detector.detect(wave, rpm, bpfo, bpfi, bsf, ftf)
        for key in ("fr", "tol", "scores", "max_rotor", "max_bearing", "fault_result", "max_confidence", "peaks_full", "peaks_env"):
            self.assertIn(key, result)
        self.assertIn("frequency_resolution", result)
        self.assertEqual(set(result["scores"]), {"unbalance", "misalignment", "looseness", "outer_race", "inner_race", "rolling_element"})


if __name__ == "__main__":
    unittest.main()
