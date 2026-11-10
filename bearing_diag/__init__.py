"""bearing_diag —— 滚动轴承振动故障诊断（启发式共振解调 + 多频带包络谱匹配）。

公开 API
--------
- :class:`~bearing_diag.config.DetectorConfig`：全部参数与默认值。
- :class:`~bearing_diag.detector.VibrationFaultDetector`：检测器（`detect()` 主入口）。
- :class:`~bearing_diag.detector.DetectionResult`：结构化结果（`to_legacy_dict()` 兼容旧版）。
- :class:`~bearing_diag.characteristics.BearingGeometry` /
  :func:`~bearing_diag.characteristics.characteristic_frequencies`：轴承几何与特征频率。

快速开始
--------
::

    from bearing_diag import VibrationFaultDetector, CWRU_DRIVE_END_6205, characteristic_frequencies

    freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, rpm=1797)
    detector = VibrationFaultDetector(fs=48000.0)
    result = detector.detect(wave, freqs)      # wave: 一维振动信号
    print(result.scores, result.fault_result)

分数语义
--------
所有分数都是**启发式指标（0~1）**，不是概率；详见 `docs/算法说明.md`。

边界声明
--------
本包只做「离线诊断 + 批量评估」，不包含在线采集、报警推送与阈值自动学习。
"""

from .characteristics import (
    BearingFrequencies,
    BearingGeometry,
    CWRU_DRIVE_END_6205,
    CWRU_FAN_END_6203,
    calculate_fault_frequencies,
    characteristic_frequencies,
)
from .config import DEFAULT_BEARING_THRESHOLDS, DEFAULT_ROTOR_THRESHOLD, DetectorConfig
from .detector import BandAnalysis, DetectionResult, PrecheckInfo, TopScore, VibrationFaultDetector
from .scoring import BandScores, MatchResult, match_harmonic_series, match_sideband, score_band

__version__ = "1.1.0"

__all__ = [
    # 配置
    "DetectorConfig",
    "DEFAULT_BEARING_THRESHOLDS",
    "DEFAULT_ROTOR_THRESHOLD",
    # 检测
    "VibrationFaultDetector",
    "DetectionResult",
    "BandAnalysis",
    "PrecheckInfo",
    "TopScore",
    # 特征频率
    "BearingGeometry",
    "BearingFrequencies",
    "characteristic_frequencies",
    "calculate_fault_frequencies",
    "CWRU_DRIVE_END_6205",
    "CWRU_FAN_END_6203",
    # 评分
    "score_band",
    "match_harmonic_series",
    "match_sideband",
    "BandScores",
    "MatchResult",
]
