"""CWRU 数据集加载、标签解析、批量评估与指标汇总。

数据组织约定（CWRU Bearing Data Center）
---------------------------------------
``<root>/Fault Diameter_xxx/motor load/xHP_rpm/<故障位>/[<负载方位>/]<编号>.mat``
``<root>/Normal Baseline Data/xHP_rpm/normal/<编号>.mat``

- 故障特征通道：驱动端 ``*DE_time``、风扇端 ``*FE_time``；
- 转速：优先取 MAT 内 ``*RPM*`` 标量，缺失时回退到路径中的 ``xHP_1730`` 形式；
- 标签：从文件所在目录**向上逐级**匹配 `LABEL_ALIASES`，识别不了的记为 ``unknown``
  并从分类指标中排除（但仍会写入 CSV，便于排查）。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.io import loadmat

from .characteristics import BearingGeometry, BearingFrequencies, characteristic_frequencies
from .config import DetectorConfig
from .detector import DetectionResult

#: 目录名 → 规范标签。键为标签，值为可接受的目录名（规整为小写字母数字后比较）。
LABEL_ALIASES: dict[str, set[str]] = {
    "outer_race": {"outer", "outerrace", "outer_race", "or", "outerracepositionrelativetoloadzone"},
    "inner_race": {"inner", "innerrace", "inner_race", "ir"},
    "rolling_element": {"ball", "balls", "rolling", "rollingelement", "rolling_element", "bearingball"},
    "normal": {"normal", "normaldata", "baseline", "healthy", "good"},
}

#: 关键字规则（按优先级），用于处理 CWRU 实际目录名带前缀/后缀的情况，例如
#: ``0.007_Outer Race Position Relative to Load Zone``、``0.021_Ball``。
LABEL_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("outer_race", ("outer",)),
    ("inner_race", ("inner",)),
    ("rolling_element", ("ball", "rolling")),
    ("normal", ("normal", "baseline", "healthy")),
)

#: 三类轴承故障的规范类别（判定与指标统计的固定顺序）。
BEARING_CLASSES: tuple[str, ...] = ("outer_race", "inner_race", "rolling_element")

#: CSV 列顺序（与历史输出保持一致，便于直接比对旧结果）。
CSV_COLUMNS: tuple[str, ...] = (
    "path",
    "label",
    "prediction",
    "top_bearing_class",
    "top_bearing_score",
    "correct",
    "precheck_passed",
    "precheck_skipped",
    "rpm",
    "rpm_source",
    "samples",
    "duration_s",
    "bpfo",
    "bpfi",
    "bsf",
    "ftf",
    "score_outer_race",
    "score_inner_race",
    "score_rolling_element",
    "score_unbalance",
    "score_misalignment",
    "score_looseness",
    "resonance_bands",
    "error",
)


@dataclass(frozen=True)
class SignalSample:
    """一段可送入检测器的样本。

    Attributes
    ----------
    wave : np.ndarray
        一维振动信号（float64）。
    rpm : float
        轴转速（转/分）。
    signal_key : str
        MAT 中被采用的变量名（如 ``X112_DE_time``），用于溯源。
    rpm_source : str
        转速来源说明（``MAT:X112RPM`` 或 ``path:3HP_1730``）。
    path : Path
        原始文件路径。
    """

    wave: np.ndarray
    rpm: float
    signal_key: str
    rpm_source: str
    path: Path

    @property
    def source(self) -> str:
        """``信号来源;转速来源`` 的合并描述（写入 CSV 的 ``rpm_source`` 列）。"""
        return f"{self.signal_key};{self.rpm_source}"


def label_from_path(path: Path) -> str:
    """从路径推断规范标签，无法识别返回 ``"unknown"``。

    规则：从文件所在目录开始**逐级向上**，把目录名规整为小写字母数字串，先与
    `LABEL_ALIASES` 精确比对，再按 `LABEL_KEYWORDS` 做包含匹配。向上查找是必需的，
    因为 CWRU 的故障标注常常嵌在更上层目录里，形如
    ``0.007_Outer Race Position Relative to Load Zone/centered6.00/130.mat``。
    """
    for part in reversed(path.parts[:-1]):
        token = re.sub(r"[^a-z0-9]+", "", part.lower())
        if not token:
            continue
        for label, aliases in LABEL_ALIASES.items():
            if token in aliases:
                return label
        for label, keywords in LABEL_KEYWORDS:
            if any(keyword in token for keyword in keywords):
                return label
    return "unknown"


def _mat_signal_keys(channel: str) -> str:
    """返回 MAT 变量名需匹配的后缀（``DE`` → ``DE_TIME``）。"""
    return f"{channel.upper()}_TIME"


def load_cwru_sample(path: Path | str, channel: str = "DE") -> SignalSample:
    """加载单个 CWRU MAT 文件。

    Parameters
    ----------
    path : Path | str
        MAT 文件路径。
    channel : {"DE", "FE"}
        ``DE`` 读取驱动端 ``*DE_time``；``FE`` 读取风扇端 ``*FE_time``。

    Returns
    -------
    SignalSample
        含信号、转速与来源信息。

    Raises
    ------
    ValueError
        找不到符合条件的通道信号，或既无 RPM 标量也无法从路径推断转速。
    """
    path = Path(path)
    suffix = _mat_signal_keys(channel)
    mat = loadmat(str(path))

    signal_key: str | None = None
    signal: np.ndarray | None = None
    for key, value in mat.items():
        if key.startswith("__") or not key.upper().endswith(suffix):
            continue
        arr = np.asarray(value).squeeze()
        if arr.ndim == 1 and arr.size >= 32 and np.issubdtype(arr.dtype, np.number):
            # 同一文件可能出现多个候选变量，取最长的那条。
            if signal is None or arr.size > signal.size:
                signal_key, signal = key, arr

    if signal is None or signal_key is None:
        raise ValueError(f"找不到有效的 {suffix} 一维信号")

    rpm: float | None = None
    rpm_source = ""
    for key, value in mat.items():
        if key.startswith("__") or "RPM" not in key.upper():
            continue
        arr = np.asarray(value).squeeze()
        if arr.size != 1:
            continue
        try:
            candidate = float(arr)
        except (TypeError, ValueError):
            continue
        if np.isfinite(candidate) and candidate > 0:
            rpm, rpm_source = candidate, f"MAT:{key}"
            break

    if rpm is None:
        # 回退：路径中形如 3HP_1730 的载荷目录携带名义转速。
        for part in reversed(path.parts[:-1]):
            match = re.search(r"(?:^|_)(\d{3,4})(?:$|_)", part)
            if match:
                rpm = float(match.group(1))
                rpm_source = f"path:{part}"
                break
    if rpm is None:
        raise ValueError("MAT 中无有效 RPM 标量，路径也未包含类似 3HP_1730 的目录")

    return SignalSample(
        wave=np.asarray(signal, dtype=np.float64),
        rpm=float(rpm),
        signal_key=signal_key,
        rpm_source=rpm_source,
        path=path,
    )


def predict_bearing_class(scores: dict[str, float], thresholds: dict[str, float]) -> str:
    """按逐类阈值给出单标签预测。

    规则：候选 = 自身分数 >= 本类阈值的类别；无候选 → ``normal``；
    多候选取分数最高者（工程约定，非统计最优）。

    Parameters
    ----------
    scores : dict[str, float]
        至少包含 `BEARING_CLASSES` 三个键。
    thresholds : dict[str, float]
        逐类阈值，通常取自 `DetectorConfig.bearing_thresholds`。
    """
    candidates = [c for c in BEARING_CLASSES if float(scores[c]) >= thresholds[c]]
    if not candidates:
        return "normal"
    return max(candidates, key=lambda c: float(scores[c]))


def _round_band_report(result: DetectionResult) -> str:
    """把每个频带明细压成一列（与历史 CSV 的 ``repr`` 格式一致）。"""
    return repr(
        [
            {
                "band_hz": list(band.band_hz),
                "kurtosis": round(float(band.kurtosis), 4),
                "selected_for_aggregation": band.selected_for_aggregation,
                "scores": band.scores.as_dict(),
            }
            for band in result.resonance_bands
        ]
    )


@dataclass
class SampleEvaluation:
    """单个样本的评估记录（一个字段对应 CSV 的一列）。"""

    path: str
    label: str
    prediction: str = "error"
    top_bearing_class: str = ""
    top_bearing_score: float = float("nan")
    correct: int = 0
    precheck_passed: bool = True
    precheck_skipped: bool = False
    rpm: float = float("nan")
    rpm_source: str = ""
    samples: int = 0
    duration_s: float = float("nan")
    bpfo: float = float("nan")
    bpfi: float = float("nan")
    bsf: float = float("nan")
    ftf: float = float("nan")
    score_outer_race: float = float("nan")
    score_inner_race: float = float("nan")
    score_rolling_element: float = float("nan")
    score_unbalance: float = float("nan")
    score_misalignment: float = float("nan")
    score_looseness: float = float("nan")
    resonance_bands: str = ""
    error: str = ""

    def as_row(self) -> dict[str, Any]:
        """导出为 CSV 行（列顺序由 `CSV_COLUMNS` 决定）。"""
        data = {
            "path": self.path,
            "label": self.label,
            "prediction": self.prediction,
            "top_bearing_class": self.top_bearing_class,
            "top_bearing_score": self.top_bearing_score,
            "correct": self.correct,
            "precheck_passed": self.precheck_passed,
            "precheck_skipped": self.precheck_skipped,
            "rpm": self.rpm,
            "rpm_source": self.rpm_source,
            "samples": self.samples,
            "duration_s": self.duration_s,
            "bpfo": self.bpfo,
            "bpfi": self.bpfi,
            "bsf": self.bsf,
            "ftf": self.ftf,
            "score_outer_race": self.score_outer_race,
            "score_inner_race": self.score_inner_race,
            "score_rolling_element": self.score_rolling_element,
            "score_unbalance": self.score_unbalance,
            "score_misalignment": self.score_misalignment,
            "score_looseness": self.score_looseness,
            "resonance_bands": self.resonance_bands,
            "error": self.error,
        }
        return {key: data[key] for key in CSV_COLUMNS}


def evaluate_sample(
    path: Path | str,
    detector,
    geometry: BearingGeometry,
    channel: str = "DE",
    thresholds: dict[str, float] | None = None,
) -> SampleEvaluation:
    """评估单个样本，异常被捕获并写入 ``error`` 字段（不中断批量任务）。

    Parameters
    ----------
    path : Path | str
        MAT 文件路径。
    detector : VibrationFaultDetector
        已实例化的检测器（配置中的所有阈值均从这里取）。
    geometry : BearingGeometry
        该端轴承的几何参数。
    channel : {"DE", "FE"}
        读取的通道。
    thresholds : dict[str, float] | None
        覆盖逐类判定阈值，默认用 ``detector.config.bearing_thresholds``。
    """
    path = Path(path)
    label = label_from_path(path)
    thresholds = thresholds or detector.config.bearing_thresholds
    row = SampleEvaluation(path=str(path), label=label)
    try:
        sample = load_cwru_sample(path, channel=channel)
        freqs: BearingFrequencies = characteristic_frequencies(geometry, sample.rpm)
        result = detector.detect(sample.wave, freqs)

        row.rpm = sample.rpm
        row.rpm_source = sample.source
        row.samples = int(sample.wave.size)
        row.duration_s = float(sample.wave.size / detector.config.fs)
        row.bpfo, row.bpfi, row.bsf, row.ftf = freqs.as_tuple()

        row.prediction = predict_bearing_class(result.scores, thresholds)
        row.top_bearing_class = result.max_bearing.name
        row.top_bearing_score = float(result.max_bearing.score)
        row.correct = int(label != "unknown" and label == row.prediction)
        row.precheck_passed = bool(result.precheck.passed)
        row.precheck_skipped = bool(result.precheck.enabled and not result.precheck.passed)

        row.score_outer_race = float(result.scores["outer_race"])
        row.score_inner_race = float(result.scores["inner_race"])
        row.score_rolling_element = float(result.scores["rolling_element"])
        row.score_unbalance = float(result.scores["unbalance"])
        row.score_misalignment = float(result.scores["misalignment"])
        row.score_looseness = float(result.scores["looseness"])
        row.resonance_bands = _round_band_report(result)
    except Exception as exc:  # noqa: BLE001 - 批量评估必须容错，错误写入 CSV
        row.prediction = "error"
        row.correct = 0
        row.error = f"{type(exc).__name__}: {exc}"
    return row


def iter_mat_files(root: Path | str, max_files: int = 0) -> list[Path]:
    """递归列出 root 下的 ``*.mat``（按路径排序，便于结果可复现）。"""
    files = sorted(Path(root).rglob("*.mat"))
    if max_files > 0:
        files = files[:max_files]
    return files


def evaluate_dataset(
    root: Path | str,
    detector,
    geometry: BearingGeometry,
    channel: str = "DE",
    thresholds: dict[str, float] | None = None,
    max_files: int = 0,
    progress: bool = True,
) -> list[SampleEvaluation]:
    """批量评估整个数据集目录。

    Parameters
    ----------
    root : Path | str
        数据根目录（会被递归遍历 ``*.mat``）。
    detector : VibrationFaultDetector
        检测器实例。
    geometry : BearingGeometry
        轴承几何参数（驱动端 6205 / 风扇端 6203）。
    channel : {"DE", "FE"}
        读取通道，必须与传感器端一致。
    thresholds : dict[str, float] | None
        逐类阈值覆盖。
    max_files : int, default 0
        仅处理前 N 个文件（0 表示全部），用于快速调试。
    progress : bool, default True
        是否打印 ``处理进度``。

    Returns
    -------
    list[SampleEvaluation]
        逐样本结果（顺序与文件列表一致）。
    """
    files = iter_mat_files(root, max_files=max_files)
    rows: list[SampleEvaluation] = []
    for index, path in enumerate(files, start=1):
        rows.append(evaluate_sample(path, detector, geometry, channel=channel, thresholds=thresholds))
        if progress and (index % 25 == 0 or index == len(files)):
            print(f"处理进度：{index}/{len(files)}", flush=True)
    return rows


@dataclass
class EvaluationSummary:
    """批量评估的汇总指标。

    Attributes
    ----------
    total_files : int
        扫描到的 MAT 数。
    evaluated : int
        进入分类指标统计的样本数（排除 ``unknown`` 标签与 ``error``）。
    accuracy : float
        单标签准确率（``correct / evaluated``）。
    per_class_recall : dict[str, float]
        各真实类别的召回率。
    confusion : dict[str, dict[str, int]]
        混淆矩阵：``真实标签 → 预测标签 → 计数``。
    labels : list[str]
        混淆矩阵使用的标签集合（有序）。
    """

    total_files: int
    evaluated: int
    accuracy: float
    per_class_recall: dict[str, float]
    confusion: dict[str, dict[str, int]]
    labels: list[str] = field(default_factory=list)


def summarize(rows: Sequence[SampleEvaluation], total_files: int | None = None) -> EvaluationSummary:
    """汇总评估记录，计算准确率、逐类召回与混淆矩阵。"""
    evaluated = [
        r for r in rows if r.label != "unknown" and r.prediction not in {"error", "unknown"}
    ]
    labels = sorted({r.label for r in evaluated} | {r.prediction for r in evaluated})
    confusion = {
        true_label: {
            pred: sum(1 for r in evaluated if r.label == true_label and r.prediction == pred)
            for pred in labels
        }
        for true_label in labels
    }
    per_class: dict[str, float] = {}
    for label in sorted({r.label for r in evaluated}):
        subset = [r for r in evaluated if r.label == label]
        hit = sum(1 for r in subset if r.label == r.prediction)
        per_class[label] = hit / len(subset) if subset else 0.0

    accuracy = (
        sum(1 for r in evaluated if r.label == r.prediction) / len(evaluated) if evaluated else 0.0
    )
    return EvaluationSummary(
        total_files=len(rows) if total_files is None else int(total_files),
        evaluated=len(evaluated),
        accuracy=float(accuracy),
        per_class_recall=per_class,
        confusion=confusion,
        labels=labels,
    )


def write_csv(rows: Iterable[SampleEvaluation], out_path: Path | str) -> Path:
    """把评估记录写成 UTF-8-BOM CSV（Excel 直接打开不乱码）。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(row.as_row() for row in rows)
    return out


def format_confusion(summary: EvaluationSummary) -> str:
    """把混淆矩阵与逐类召回格式化成可直接打印的文本块。"""
    lines: list[str] = []
    lines.append("混淆矩阵（行=真实标签，列=预测标签）")
    lines.append("真实\\预测," + ",".join(summary.labels))
    for true_label in summary.labels:
        counts = [str(summary.confusion[true_label].get(pred, 0)) for pred in summary.labels]
        lines.append(true_label + "," + ",".join(counts))
    lines.append("")
    lines.append("各真实类别样本数：")
    for label, recall in summary.per_class_recall.items():
        count = sum(summary.confusion[label].values())
        lines.append(f"  {label:16s} n={count:4d}, recall={recall:.3%}")
    return "\n".join(lines)
