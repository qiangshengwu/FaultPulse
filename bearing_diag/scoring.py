"""谱证据匹配与三类故障评分（纯函数，可独立单测）。

三个匹配器
----------
`match_harmonic_series`：匹配某特征频率的 1..k 次谐波，按**相对谱幅 + 突出度**连续打分。
`match_sideband`：匹配中心频率两侧的对称调制边带，要求两侧同时存在。
`score_band`：把上面两者组合成外圈 / 内圈 / 滚珠三类分数。

为什么不是「命中即满分」
------------------------
早期实现只要在容差内找到峰就给满分，导致：① 强峰旁边的弱谐波被「全谱最大峰 × 比例」
门槛整体排除；② 命中一个偶然单峰就等于故障成立。当前实现把每个峰的贡献量化为
``相对幅值 × 突出度因子``，并对权重归一，输出 0~1 的连续分数。

分数语义
--------
所有分数都是**启发式指标**，不是经过概率校准的故障概率。跨类别分数不可直接
比较大小含义（外圈只看谐波，滚珠是谐波+边带的加权组合）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .characteristics import BearingFrequencies
from .features import SpectralPeak, harmonic_score_weights, peaks_within


@dataclass(frozen=True)
class MatchResult:
    """单条频率序列（谐波或边带）的匹配结果。

    Attributes
    ----------
    hit : int
        贡献量 >= 0.01 的命中条数（仅用于解释，不参与打分）。
    score : float
        归一化到 [0, 1] 的连续匹配分。
    """

    hit: int
    score: float


@dataclass(frozen=True)
class BandScores:
    """单个频带（或单张包络谱）的三类故障分与子项证据。

    三个 ``*_race`` / ``rolling_element`` 字段是最终分数；
    其余字段是构成它们的子项，保留用于诊断解释与聚合回溯。
    """

    outer_race: float
    inner_race: float
    rolling_element: float
    bpfi_harmonic: float
    bpfi_sideband: float
    bsf_harmonic: float
    bsf_half_harmonic: float
    bsf_side_ftf: float
    bsf_side_fr: float

    def as_dict(self) -> dict[str, float]:
        """导出为旧版键名（CSV / 兼容输出使用，键名保持不变以免破坏下游）。"""
        return {
            "outer_race": self.outer_race,
            "inner_race": self.inner_race,
            "rolling_element": self.rolling_element,
            "score_bpfi_harm": self.bpfi_harmonic,
            "score_bpfi_side": self.bpfi_sideband,
            "score_bsf_harm": self.bsf_harmonic,
            "score_bsf_half": self.bsf_half_harmonic,
            "score_bsf_side_ftf": self.bsf_side_ftf,
            "score_bsf_side_fr": self.bsf_side_fr,
        }

    #: 参与多频带聚合的键（与旧实现一致，顺序固定便于比对）。
    AGGREGATION_KEYS = (
        "outer_race",
        "inner_race",
        "rolling_element",
        "score_bpfi_harm",
        "score_bpfi_side",
        "score_bsf_harm",
        "score_bsf_half",
        "score_bsf_side_ftf",
        "score_bsf_side_fr",
    )


def _spectrum_peak(peaks: Sequence[SpectralPeak]) -> float:
    """同一张谱内最大峰幅值，作为所有相对幅值的归一化基准。"""
    if not peaks:
        return 0.0
    return max(float(p.amp) for p in peaks)


def match_harmonic_series(
    peaks: Sequence[SpectralPeak],
    target: float,
    tol: float,
    harmonic_max_k: int,
    prom_ratio: float,
) -> MatchResult:
    """匹配 ``target`` 的 1..k 次谐波序列。

    每个阶次的贡献量：

    ``contribution_k = (amp_k / amp_max) × clip((prom_k / amp_k) / 0.25, 0, 1)``

    总分 = ``Σ_k w_k · contribution_k / Σ_k w_k``，``w_k = 1/k^0.75``。

    Parameters
    ----------
    peaks : Sequence[SpectralPeak]
        该张谱的峰列表。
    target : float
        目标频率（Hz），通常是 BPFO / BPFI / BSF（或其一半）。
    tol : float
        匹配容差（Hz），由 `detect()` 按 ``max(tol_ratio × fr, 1.5 × df)`` 计算。
    harmonic_max_k : int
        匹配阶数上限。
    prom_ratio : float
        峰显著性比例（见 `features.peak_is_significant`）。

    Returns
    -------
    MatchResult
        ``hit`` 为贡献量 >= 0.01 的阶次数，``score`` 为归一化总分。

    Notes
    -----
    弱峰不会被判成「不存在」，但对总分的贡献显著小于强峰——这是本方法与
    「布尔命中」的关键区别，也是滚珠类弱故障仍能保留部分分值的原因。
    """
    if (
        not peaks
        or not np.isfinite(target)
        or target <= 0
        or not np.isfinite(tol)
        or tol < 0
    ):
        return MatchResult(0, 0.0)

    spectrum_peak = _spectrum_peak(peaks)
    if not np.isfinite(spectrum_peak) or spectrum_peak <= 0:
        return MatchResult(0, 0.0)

    weights = harmonic_score_weights(harmonic_max_k)
    total_weight = float(sum(weights))
    score_sum = 0.0
    hit = 0

    for k, weight in enumerate(weights, start=1):
        candidates = peaks_within(peaks, target * k, tol, prom_ratio)
        if not candidates:
            continue
        peak = max(candidates, key=lambda p: p.amp)
        amp = max(0.0, float(peak.amp))
        prominence = max(0.0, float(peak.prominence))
        relative_amp = float(np.clip(amp / spectrum_peak, 0.0, 1.0))
        prominence_ratio = prominence / max(amp, np.finfo(float).tiny)
        prominence_factor = float(np.clip(prominence_ratio / 0.25, 0.0, 1.0))
        contribution = relative_amp * prominence_factor
        score_sum += weight * contribution
        if contribution >= 0.01:
            hit += 1

    return MatchResult(hit, float(np.clip(score_sum / max(total_weight, 1e-12), 0.0, 1.0)))


def match_sideband(
    peaks: Sequence[SpectralPeak],
    center_f: float,
    side_step: float,
    tol: float,
    prom_ratio: float,
) -> MatchResult:
    """匹配 ``center_f ± order × side_step`` 的对称调制边带（order = 1, 2）。

    只有**两侧同时命中**才计分：真实调制边带成对出现，单侧命中更可能是偶然峰。
    单阶得分取两侧**较小**的相对幅值（防止一侧强、另一侧是噪声时虚高），
    再乘两侧较小突出度因子 ``min(prom/amp)/0.25`` 截断到 1；两阶取平均。

    Parameters
    ----------
    peaks : Sequence[SpectralPeak]
        该张谱的峰列表。
    center_f : float
        被调制的中心频率（如 BPFI、BSF）。
    side_step : float
        调制间隔（如 fr 表示轴转调制，FTF 表示保持架调制）。
    tol : float
        匹配容差（Hz）。
    prom_ratio : float
        峰显著性比例。

    Returns
    -------
    MatchResult
        ``hit`` 为得分 >= 0.01 的阶次数（0~2），``score`` 为两阶平均分。
    """
    if (
        not peaks
        or not np.isfinite(center_f)
        or not np.isfinite(side_step)
        or not np.isfinite(tol)
        or center_f <= 0
        or side_step <= 0
        or tol < 0
    ):
        return MatchResult(0, 0.0)

    spectrum_peak = _spectrum_peak(peaks)
    if not np.isfinite(spectrum_peak) or spectrum_peak <= 0:
        return MatchResult(0, 0.0)

    order_scores: list[float] = []
    hit = 0
    for order in (1, 2):
        targets = (center_f - order * side_step, center_f + order * side_step)
        matched: list[SpectralPeak] = []
        for target in targets:
            if target <= 0:
                continue
            candidates = peaks_within(peaks, target, tol, prom_ratio)
            if candidates:
                matched.append(max(candidates, key=lambda p: p.amp))
        if len(matched) == 2:
            rel = [max(0.0, p.amp) / spectrum_peak for p in matched]
            prominence = [
                max(0.0, p.prominence) / max(p.amp, np.finfo(float).tiny) for p in matched
            ]
            quality = min(1.0, min(prominence) / 0.25)
            order_score = float(min(rel) * quality)
            order_scores.append(order_score)
            if order_score >= 0.01:
                hit += 1
        else:
            order_scores.append(0.0)

    return MatchResult(hit, float(np.mean(order_scores)))


def score_band(
    peaks: Sequence[SpectralPeak],
    freqs: BearingFrequencies,
    tol: float,
    *,
    ball_scoring: str = "balanced",
    half_harmonic_enabled: bool = True,
    harmonic_max_k: int = 3,
    prom_ratio: float = 0.15,
) -> BandScores:
    """对单张包络谱计算三类故障分。

    组合公式
    --------
    ==================  ==========================================================
    外圈                 ``H(BPFO)``
    内圈                 ``( H(BPFI) + S(BPFI, fr) ) / 2``（内圈缺陷被轴转调制）
    滚珠 balanced        ``0.6 × max(H(BSF), H(BSF/2)) + 0.4 × max(S(BSF, FTF), S(BSF, fr))``
    滚珠 legacy          ``0.5 × H(BSF) + 0.25 × S(BSF, FTF) + 0.25 × S(BSF, fr)``
    ==================  ==========================================================

    其中 ``H`` = `match_harmonic_series`，``S`` = `match_sideband`。
    滚珠系数 0.6/0.4 的物理依据：滚动体缺陷交替撞击内外圈，能量被摊到
    BSF 谐波与 FTF/fr 边带两处，没有单一强谱线，故谐波与边带都必须计入。

    Parameters
    ----------
    peaks : Sequence[SpectralPeak]
        包络谱峰列表。
    freqs : BearingFrequencies
        当前转速下的四个特征频率。
    tol : float
        匹配容差（Hz）。
    ball_scoring : {"balanced", "legacy"}
        滚珠组合公式。
    half_harmonic_enabled : bool
        是否采纳 BSF/2 半谐波证据（由 `detect()` 的守卫决定，不是静态配置）。
    """
    outer = match_harmonic_series(peaks, freqs.bpfo, tol, harmonic_max_k, prom_ratio)
    inner_harm = match_harmonic_series(peaks, freqs.bpfi, tol, harmonic_max_k, prom_ratio)
    inner_side = match_sideband(peaks, freqs.bpfi, freqs.fr, tol, prom_ratio)
    ball_harm = match_harmonic_series(peaks, freqs.bsf, tol, harmonic_max_k, prom_ratio)
    ball_side_ftf = match_sideband(peaks, freqs.bsf, freqs.ftf, tol, prom_ratio)
    ball_side_fr = match_sideband(peaks, freqs.bsf, freqs.fr, tol, prom_ratio)

    ball_half = 0.0
    if half_harmonic_enabled and np.isfinite(freqs.bsf) and freqs.bsf > 0:
        ball_half = match_harmonic_series(
            peaks, freqs.bsf / 2.0, tol, harmonic_max_k, prom_ratio
        ).score

    ball_harm_effective = max(ball_harm.score, ball_half) if half_harmonic_enabled else ball_harm.score

    if ball_scoring == "balanced":
        rolling = 0.60 * ball_harm_effective + 0.40 * max(ball_side_ftf.score, ball_side_fr.score)
    else:  # legacy
        rolling = (
            0.50 * ball_harm_effective + 0.25 * ball_side_ftf.score + 0.25 * ball_side_fr.score
        )

    return BandScores(
        outer_race=float(outer.score),
        inner_race=float((inner_harm.score + inner_side.score) / 2.0),
        rolling_element=float(rolling),
        bpfi_harmonic=float(inner_harm.score),
        bpfi_sideband=float(inner_side.score),
        bsf_harmonic=float(ball_harm.score),
        bsf_half_harmonic=float(ball_half),
        bsf_side_ftf=float(ball_side_ftf.score),
        bsf_side_fr=float(ball_side_fr.score),
    )
