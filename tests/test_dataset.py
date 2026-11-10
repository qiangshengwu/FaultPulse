"""数据集加载、标签解析与指标汇总测试。"""

from __future__ import annotations

import unittest
from pathlib import Path

from bearing_diag.characteristics import CWRU_DRIVE_END_6205, characteristic_frequencies
from bearing_diag.config import DEFAULT_BEARING_THRESHOLDS, DetectorConfig
from bearing_diag.dataset import (
    SampleEvaluation,
    label_from_path,
    predict_bearing_class,
    summarize,
    write_csv,
)
from bearing_diag.detector import VibrationFaultDetector


class TestLabelParsing(unittest.TestCase):
    def test_outer_race_nested_path(self):
        path = Path(
            r"48k Drive End Bearking Fault Data/12k_DE_data/0.007_Outer Race Position "
            r"Relative to Load Zone/centered6.00/130.mat"
        )
        self.assertEqual(label_from_path(path), "outer_race")

    def test_inner_race(self):
        path = Path(r"12k Drive End Bearking Fault Data/Inner Race/007/1HP_1730/105.mat")
        self.assertEqual(label_from_path(path), "inner_race")

    def test_rolling_element_dir_names(self):
        for name in ("Ball", "Balls", "Rolling", "Rolling Element"):
            path = Path("data") / name / "007" / "x.mat"
            self.assertEqual(label_from_path(path), "rolling_element", msg=name)

    def test_normal(self):
        path = Path(r"Normal Baseline Data/1HP_1772/normal/97.mat")
        self.assertEqual(label_from_path(path), "normal")

    def test_unknown(self):
        self.assertEqual(label_from_path(Path(r"misc/whatever/1.mat")), "unknown")


class TestPrediction(unittest.TestCase):
    def test_below_thresholds_is_normal(self):
        scores = {"outer_race": 0.1, "inner_race": 0.1, "rolling_element": 0.1}
        self.assertEqual(predict_bearing_class(scores, DEFAULT_BEARING_THRESHOLDS), "normal")

    def test_highest_of_qualified_classes_wins(self):
        scores = {"outer_race": 0.35, "inner_race": 0.45, "rolling_element": 0.0}
        self.assertEqual(predict_bearing_class(scores, DEFAULT_BEARING_THRESHOLDS), "inner_race")

    def test_threshold_boundary_is_inclusive(self):
        scores = {"outer_race": 0.338, "inner_race": 0.0, "rolling_element": 0.0}
        self.assertEqual(predict_bearing_class(scores, DEFAULT_BEARING_THRESHOLDS), "outer_race")


def _row(label, prediction):
    return SampleEvaluation(path=f"{label}/{prediction}.mat", label=label, prediction=prediction)


class TestSummary(unittest.TestCase):
    def test_accuracy_and_recall(self):
        rows = [
            _row("outer_race", "outer_race"),
            _row("outer_race", "inner_race"),
            _row("inner_race", "inner_race"),
            _row("normal", "normal"),
        ]
        summary = summarize(rows)
        self.assertEqual(summary.evaluated, 4)
        self.assertAlmostEqual(summary.accuracy, 0.75)
        self.assertAlmostEqual(summary.per_class_recall["outer_race"], 0.5)
        self.assertAlmostEqual(summary.per_class_recall["inner_race"], 1.0)

    def test_unknown_and_error_excluded(self):
        rows = [
            _row("unknown", "outer_race"),
            SampleEvaluation(path="bad.mat", label="inner_race", prediction="error"),
            _row("inner_race", "inner_race"),
        ]
        summary = summarize(rows)
        self.assertEqual(summary.evaluated, 1)
        self.assertAlmostEqual(summary.accuracy, 1.0)

    def test_confusion_matrix_counts(self):
        rows = [
            _row("outer_race", "outer_race"),
            _row("outer_race", "rolling_element"),
        ]
        summary = summarize(rows)
        self.assertEqual(summary.confusion["outer_race"]["outer_race"], 1)
        self.assertEqual(summary.confusion["outer_race"]["rolling_element"], 1)


class TestCsvOutput(unittest.TestCase):
    def test_csv_roundtrip(self):
        import csv
        import tempfile

        rows = [_row("outer_race", "outer_race")]
        with tempfile.TemporaryDirectory() as tmp:
            out = write_csv(rows, Path(tmp) / "out.csv")
            self.assertTrue(out.exists())
            with out.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                self.assertIn("score_outer_race", reader.fieldnames or [])
                self.assertEqual(len(list(reader)), 1)


class TestOnRealDataIfPresent(unittest.TestCase):
    """真实数据存在时做一次最小交叉验证（缺失则跳过，保证测试可移植）。"""

    ROOT = Path(__file__).resolve().parent.parent

    def test_load_and_detect_one_normal_sample(self):
        mat = self.ROOT / "Normal Baseline Data" / "0HP_1797" / "normal" / "97.mat"
        if not mat.exists():
            self.skipTest("本机没有 CWRU 正常基线数据")

        from bearing_diag.dataset import load_cwru_sample

        sample = load_cwru_sample(mat, channel="DE")
        detector = VibrationFaultDetector(DetectorConfig(fs=48000.0))
        freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, sample.rpm)
        result = detector.detect(sample.wave, freqs)
        self.assertTrue(result.precheck.passed is False)  # 正常样本应被闸门拦截
        self.assertGreater(result.precheck.max_score, 0.0)


if __name__ == "__main__":
    unittest.main()
