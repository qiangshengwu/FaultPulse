"""共振候选频带的生成、单带记录与多频带聚合口径。

为什么扫描多个频带
------------------
轴承缺陷冲击会激发结构共振，但**共振区不固定**：取决于传感器安装位置、轴承座
结构、转速与载荷。单一固定频带的包络谱在换设备/换工况后可能完全失效，因此这里
按 Nyquist 的固定比例生成 6 个 50% 重叠候选带，逐带独立解调，再在聚合阶段合并。

为什么「峭度只用于排序、不用于选类」
------------------------------------
峭度高的频带**倾向于**含冲击，但：
① 滚珠/内圈的故障能量分散，承载它的频带峭度往往偏低；
② 用「哪类故障得分高就选哪条带」会让评分自我循环。
所以峭度只作为候选标记（`median_topk` 口径使用），类别分数本身在每条带上都算，
聚合时按类独立取最大。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .config import DEFAULT_BAND_FRACTIONS, Band, DetectorConfig
from .features import SpectralPeak
from .scoring import BandScores

#: 最低候选带上沿的下限（Hz），避免极窄的低频带在低采样率下退化。
MIN_BAND_LOW_HZ = 100.0


@dataclass
class BandRecord:
    """单个候选频带的完整解调记录。

    Attributes
    ----------
    band_hz : (float, float)
        带通范围（Hz）。
    kurtosis : float
        带通信号的峭度（fisher=False，高斯噪声 ≈ 3）。仅作排序线索。
    freq, amp : np.ndarray
        该带包络谱的频率轴与幅值谱。
    peaks : list[SpectralPeak]
        该带包络谱的峰列表。
    scores : BandScores | None
        该带的三类故障分（前置校验产生的单带记录可能没有完整评分）。
    """

    band_hz: Band
    kurtosis: float
    freq: np.ndarray
    amp: np.ndarray
    peaks: list[SpectralPeak]
    scores: BandScores | None = None


def build_default_bands(
    fs: float,
    fractions: Sequence[Band] = DEFAULT_BAND_FRACTIONS,
) -> tuple[Band, ...]:
    """按 Nyquist 比例生成默认候选共振带。

    Parameters
    ----------
    fs : float
        采样率（Hz）。
    fractions : Sequence[(float, float)], optional
        ``(lo_ratio, hi_ratio)`` 列表，默认由 :data:`config.DEFAULT_BAND_FRACTIONS` 提供。

    Returns
    -------
    tuple[(float, float), ...]
        频带清单（Hz）。规则：``lo = max(100, lo_ratio × Nyquist)``，
        ``hi = hi_ratio × Nyquist``，并要求 ``lo < hi < Nyquist``。

    Examples
    --------
    48 kHz → ``(960,6000) (3600,9600) (7200,13200) (10800,16800) (14400,20400) (18000,22800)``
    12 kHz → ``(240,1500) (900,2400) (1800,3300) (2700,4200) (3600,5100) (4500,5700)``
    """
    nyquist = fs / 2.0
    bands: list[Band] = []
    for lo_ratio, hi_ratio in fractions:
        low = max(MIN_BAND_LOW_HZ, lo_ratio * nyquist)
        high = hi_ratio * nyquist
        if low < high < nyquist:
            bands.append((float(low), float(high)))
    return tuple(bands)


def resolve_bands(cfg: DetectorConfig) -> tuple[Band, ...]:
    """取配置中的候选带；未显式指定时按 fs 自适应生成。"""
    if cfg.resonance_bands is None:
        return build_default_bands(cfg.fs)
    return tuple((float(lo), float(hi)) for lo, hi in cfg.resonance_bands)


def aggregation_pool(
    records: Sequence[BandRecord],
    selected_keys: set[Band],
    aggregation: str,
    min_high_hz: float,
) -> list[BandRecord]:
    """按聚合口径挑出参与打分的频带集合。

    Parameters
    ----------
    records : Sequence[BandRecord]
        全部候选带（已按峭度降序排列）。
    selected_keys : set[(float, float)]
        按峭度入选 top-k 的频带（供 `median_topk` 使用）。
    aggregation : {"median_topk", "max_all", "max_high"}
        聚合口径。
    min_high_hz : float
        `max_high` 的低频排除线（Hz）。

    Returns
    -------
    list[BandRecord]
        参与聚合的频带；`max_high` 若一条都不剩则回退到全部（避免空池导致全 0 分）。
    """
    if aggregation == "median_topk":
        return [r for r in records if r.band_hz in selected_keys]
    if aggregation == "max_all":
        return list(records)

    pool = [r for r in records if r.band_hz[1] >= min_high_hz]
    if not pool:
        # 排除线高于所有候选带上沿（例如采样率很低却把 min_high 设得很高）时，
        # 回退为全部频带，保证检测器仍有输出；该回退会记录在运行时警告里。
        return list(records)
    return pool


def aggregate_value(values: Sequence[float], aggregation: str) -> float:
    """对一组同类别分数做聚合：`median_topk` 取中位数，其余取最大值。"""
    if not values:
        return 0.0
    if aggregation == "median_topk":
        return float(np.median(values))
    return float(max(values))


def excludes_any_band(cfg: DetectorConfig, bands: Sequence[Band]) -> bool:
    """`max_high` 口径下是否真的排除了至少一条候选带。

    用于运行时健康检查：若一条都没排除，说明 ``max_high`` 实际等价于
    ``max_all``，低频污染带没有得到抑制（配置语义与预期不符）。
    """
    min_high = cfg.effective_band_min_high_hz
    return any(band[1] < min_high for band in bands)
