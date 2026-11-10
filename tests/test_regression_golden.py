"""黄金基线回归：新包必须在四个 CWRU 数据集上复现旧实现的逐样本分数。

判定标准
--------
1. 样本集合完全一致（按「文件名 + 上两级目录名」对齐，避免临时路径不同）；
2. ``rpm / bpfo / bpfi / bsf / ftf / score_*`` 的绝对偏差 < 1e-12；
3. ``label / prediction / top_bearing_class / precheck_passed / precheck_skipped`` 完全相同。

任何一项不满足即视为「准确率或数值行为被改动」，必须先解释再放行。

有意变更（audited delta）
------------------------
`precheck_threshold` 由 0.07 下调到 0.05（理由见 `docs/滚珠专项.md`），会改变 **2 个**
样本的记录。它们被单独冻结在 `tests/baseline/delta_v1_1_gate.csv`，比对时以补丁行
替代旧行；补丁行数被断言为 2，一旦影响面扩大测试立刻失败。

1. 12k 风扇端 ``288.mat``：闸值 0.07 把真实滚珠故障误判为 normal（闸值分 0.0533），
   下调后走全 6 带分析，得滚珠分 0.407，判 rolling_element。
2. 正常基线 ``100.mat``：闸值分 0.0554 ≥ 0.05，改为走全 6 带，分数随口径改变，
   但仍判 normal（三分类分 0.160 / 0.110 / 0.145 均低于阈值），误报仍为 0/4。

基线来源
--------
``tests/baseline/legacy_*.csv`` 由**旧实现**（改造前的单文件版本）在默认配置下产出，
是本次重构的数值契约。数据缺失时自动跳过（跳过的用例会明确打印原因）。
"""

from __future__ import annotations

import csv
import os
import unittest
from pathlib import Path

from bearing_diag.characteristics import BEARING_REGISTRY
from bearing_diag.config import DetectorConfig
from bearing_diag.dataset import evaluate_dataset, summarize
from bearing_diag.detector import VibrationFaultDetector

ROOT = Path(__file__).resolve().parent.parent
BASELINE_DIR = Path(__file__).resolve().parent / "baseline"

NUMERIC_COLUMNS = (
    "rpm", "bpfo", "bpfi", "bsf", "ftf",
    "score_outer_race", "score_inner_race", "score_rolling_element",
    "score_unbalance", "score_misalignment", "score_looseness",
)
EXACT_COLUMNS = ("label", "prediction", "top_bearing_class", "precheck_passed", "precheck_skipped")

#: (基线文件, 数据目录, 采样率, 通道, 轴承代号)
DATASETS = (
    ("legacy_48k.csv", "48k Drive End Bearking Fault Data", 48000.0, "DE", "de"),
    ("legacy_12k_de.csv", "12k Drive End Bearking Fault Data", 12000.0, "DE", "de"),
    ("legacy_12k_fe.csv", "12k Fan End Bearking Fault Data", 12000.0, "FE", "fe"),
    ("legacy_normal.csv", "Normal Baseline Data", 48000.0, "DE", "de"),
)

TOLERANCE = 1e-12


def _key(row: dict) -> tuple[str, str, str]:
    path = Path(row["path"])
    return (path.name, path.parent.parent.name, path.parent.name)


def _load_baseline(path: Path) -> dict[tuple[str, str, str], dict]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return {_key(row): row for row in csv.DictReader(handle)}


DELTA_PATH = BASELINE_DIR / "delta_v1_1_gate.csv"
#: 有意变更（precheck_threshold 0.07 → 0.05）影响的样本数，用于防止影响面扩大。
EXPECTED_DELTA_ROWS = 2


def _load_delta() -> dict[tuple[str, str, str], dict]:
    """加载审计补丁行；补丁文件缺失时返回空表（旧基线的纯零差异模式）。"""
    if not DELTA_PATH.exists():
        return {}
    rows = _load_baseline(DELTA_PATH)
    if len(rows) != EXPECTED_DELTA_ROWS:
        raise AssertionError(
            f"审计补丁应恰好覆盖 {EXPECTED_DELTA_ROWS} 个样本，实际 {len(rows)} 个"
        )
    return rows


#: 数据集评估结果缓存：逐样本回归与准确率下限两个用例共用一次运行，避免重复跑。
_RESULT_CACHE: dict[str, tuple[dict, object]] = {}


def _evaluate_once(baseline_name: str):
    """按基线名评估对应数据集，返回 ``({key: row}, summary)``；结果缓存复用。"""
    if baseline_name in _RESULT_CACHE:
        return _RESULT_CACHE[baseline_name]

    entry = next(item for item in DATASETS if item[0] == baseline_name)
    _, folder, fs, channel, bearing_key = entry
    data_dir = ROOT / folder
    if not data_dir.is_dir():
        raise unittest.SkipTest(f"缺少数据目录 {data_dir}")

    detector = VibrationFaultDetector(DetectorConfig(fs=fs))
    rows = evaluate_dataset(
        data_dir,
        detector,
        BEARING_REGISTRY[bearing_key],
        channel=channel,
        thresholds=detector.config.bearing_thresholds,
        progress=False,
    )
    actual = {_key(row.as_row()): row.as_row() for row in rows}
    summary = summarize(rows, total_files=len(rows))
    _RESULT_CACHE[baseline_name] = (actual, summary)
    return _RESULT_CACHE[baseline_name]


class TestGoldenBaseline(unittest.TestCase):
    """逐样本比对；默认运行，设置 ``BEARING_SKIP_SLOW=1`` 可跳过。"""

    def _run_dataset(self, baseline_name, folder, fs, channel, bearing_key):
        baseline_path = BASELINE_DIR / baseline_name
        if os.environ.get("BEARING_SKIP_SLOW") == "1":
            self.skipTest("BEARING_SKIP_SLOW=1")
        if not baseline_path.exists():
            self.skipTest(f"缺少基线文件 {baseline_path}")

        actual, _summary = _evaluate_once(baseline_name)
        baseline = _load_baseline(baseline_path)
        delta = _load_delta()

        self.assertEqual(
            set(baseline), set(actual),
            msg=f"{folder}: 样本集合不一致",
        )

        worst = (0.0, None)
        patched = 0
        for key, expected in baseline.items():
            got = actual[key]
            if key in delta:
                expected = delta[key]
                patched += 1
            for column in EXACT_COLUMNS:
                # 基线 CSV 里布尔是字符串（'True'/'False'），统一转成字符串再比
                self.assertEqual(
                    str(expected[column]), str(got[column]),
                    msg=f"{key} 列 {column} 不一致：旧={expected[column]} 新={got[column]}",
                )
            for column in NUMERIC_COLUMNS:
                deviation = abs(float(expected[column]) - float(got[column]))
                if deviation > worst[0]:
                    worst = (deviation, (key, column))
                self.assertLess(
                    deviation, TOLERANCE,
                    msg=f"{key} 列 {column} 偏差 {deviation}（旧={expected[column]} 新={got[column]}）",
                )
        expected_patched = len([k for k in delta if k in baseline])
        self.assertEqual(
            patched, expected_patched,
            msg=f"{folder}: 审计补丁有 {expected_patched} 行未匹配到实际样本",
        )
        return len(baseline), worst[0]

    def test_48k_drive_end(self):
        count, worst = self._run_dataset(*DATASETS[0])
        self.assertEqual(count, 51)
        self.assertLess(worst, TOLERANCE)

    def test_12k_drive_end(self):
        count, worst = self._run_dataset(*DATASETS[1])
        self.assertEqual(count, 60)
        self.assertLess(worst, TOLERANCE)

    def test_12k_fan_end(self):
        count, worst = self._run_dataset(*DATASETS[2])
        self.assertEqual(count, 45)
        self.assertLess(worst, TOLERANCE)

    def test_normal_baseline(self):
        count, worst = self._run_dataset(*DATASETS[3])
        self.assertEqual(count, 4)
        # 4 个正常样本必须全部被判为 normal（零误报）
        actual, summary = _evaluate_once("legacy_normal.csv")
        for key, row in actual.items():
            self.assertEqual(row["prediction"], "normal", msg=f"{key} 出现误报")
        self.assertEqual(summary.per_class_recall.get("normal", 0.0), 1.0)
        self.assertLess(worst, TOLERANCE)


class TestAccuracyFloors(unittest.TestCase):
    """准确率下限断言：任何改动都不得让指标低于锁定基线。"""

    #: 锁定基线（旧实现默认配置实测），见 docs/准确率基线.md
    FLOORS = {
        "legacy_48k.csv": {
            "accuracy": 0.8235,
            "outer_race": 1.000,
            "inner_race": 0.8333,
            "rolling_element": 0.4167,
        },
        "legacy_12k_de.csv": {
            "accuracy": 0.7667,
            "outer_race": 0.9643,
            "inner_race": 0.7500,
            "rolling_element": 0.4375,
        },
        "legacy_12k_fe.csv": {
            "accuracy": 0.7333,
            "outer_race": 0.6667,
            "inner_race": 0.7500,
            "rolling_element": 0.8333,
        },
    }

    def test_metrics_not_below_floor(self):
        if os.environ.get("BEARING_SKIP_SLOW") == "1":
            self.skipTest("BEARING_SKIP_SLOW=1")
        if not any((BASELINE_DIR / name).exists() for name in self.FLOORS):
            self.skipTest("缺少基线文件")

        for baseline_name, floors in self.FLOORS.items():
            _actual, summary = _evaluate_once(baseline_name)
            folder = next(item[1] for item in DATASETS if item[0] == baseline_name)
            self.assertGreaterEqual(
                round(summary.accuracy, 4), floors["accuracy"] - 1e-4,
                msg=f"{folder} 总准确率下降：{summary.accuracy:.4f} < {floors['accuracy']}",
            )
            for label in ("outer_race", "inner_race", "rolling_element"):
                self.assertGreaterEqual(
                    round(summary.per_class_recall[label], 4), floors[label] - 1e-4,
                    msg=f"{folder} {label} 召回下降："
                        f"{summary.per_class_recall[label]:.4f} < {floors[label]}",
                )


if __name__ == "__main__":
    unittest.main()
