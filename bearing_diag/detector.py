"""检测器主流程：转子指标 + 轴承指标 + Level-0 门控 + 多频带聚合 + 判定。

流水线（详见 `docs/算法说明.md`）
--------------------------------
::

    detect(wave, rpm, frequencies)
    ├─ ① 校验与归一化        一维有限信号 + 5 个正数
    ├─ ② 尺度参数            fr = rpm/60, df = fs/N, tol = max(tol_ratio·fr, 1.5·df)
    ├─ ③ 半谐波守卫          |BSF/2 − fr| / fr < guard_ratio → 停用 BSF/2 证据
    ├─ ④ 转子指标            1×/2× 转频 SNR（对数压缩）+ fr 谐波（松动）
    ├─ ⑤ Level-0 前置校验    单包络谱三类分，max < precheck_threshold → 早退
    ├─ ⑥ Level-1 频带扫描    每带 带通→峭度→Hilbert→低通→谱→峰
    ├─ ⑦ 逐带评分 + 聚合     6 条带 × 三类分，按口径合并
    └─ ⑧ 判定                逐类阈值 → 中文诊断文本

分数语义
--------
全部字段都是**启发式指标（0~1）**，不是概率。`score_semantics` 字段显式标注这一点，
任何下游若要当概率用必须先做校准。
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.signal import hilbert
from scipy.stats import kurtosis

from .bands import (
    BandRecord,
    aggregation_pool,
    aggregate_value,
    excludes_any_band,
    resolve_bands,
)
from .characteristics import BearingFrequencies
from .config import Band, DetectorConfig
from .features import (
    SpectralPeak,
    amplitude_near,
    amplitude_spectrum,
    as_valid_signal,
    bandpass_filter,
    envelope_demodulate,
    find_spectrum_peaks,
    local_noise_floor,
    lowpass_filter,
)
from .scoring import BandScores, match_harmonic_series, score_band

SCORE_SEMANTICS = "heuristic_score_not_calibrated_probability"

#: 转子松动的谐波匹配与轴承共用 `harmonic_max_k`，但语义不同：松动表现为
#: 转频的整数倍谐波族，这里只取 0.60 的 rotor 阈值判定。
DETAIL_KEYS = (
    "amp_1x",
    "amp_2x",
    "noise_1x",
    "noise_2x",
    "snr_1x",
    "snr_2x",
    "score_bpfo",
    "score_bpfi_harm",
    "score_bpfi_side",
    "score_bsf_harm",
    "score_bsf_half",
    "score_bsf_side",
    "score_bsf_side_ftf",
    "score_bsf_side_fr",
    "score_rolling",
)


@dataclass(frozen=True)
class TopScore:
    """某一组（转子 / 轴承）内的最高分项。"""

    name: str
    score: float

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "score": self.score}


@dataclass(frozen=True)
class PrecheckInfo:
    """Level-0 前置校验的结果快照。

    Attributes
    ----------
    enabled : bool
        是否启用（`precheck_band=None` 时为 False）。
    threshold : float
        闸值。
    passed : bool
        是否放行到 Level-1；未过闸的样本会直接以本层的分数作为结论。
    max_score : float
        ``max(外圈, 内圈, 滚珠)``。
    scores : BandScores | None
        单包络谱的三类分（频带构建失败时为 None）。
    band_hz : (float, float) | None
        **实际参与解调的频带**：``"full"`` 模式下为 ``(0, lp_cutoff_env)``
        （包络谱有效带宽），指定频带模式下为原始带通范围。
    """

    enabled: bool
    threshold: float
    passed: bool
    max_score: float
    scores: BandScores | None
    band_hz: Band | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "threshold": self.threshold,
            "passed": self.passed,
            "max_score": self.max_score,
            "scores": self.scores.as_dict() if self.scores else {},
            "band_hz": list(self.band_hz) if self.band_hz else None,
        }


@dataclass(frozen=True)
class BandAnalysis:
    """单个候选频带的对外报告条目。"""

    band_hz: Band
    kurtosis: float
    selected_for_aggregation: bool
    scores: BandScores
    peaks_env: list[SpectralPeak]

    def as_dict(self) -> dict[str, Any]:
        return {
            "band_hz": [float(self.band_hz[0]), float(self.band_hz[1])],
            "kurtosis": float(self.kurtosis),
            "selected_for_aggregation": bool(self.selected_for_aggregation),
            "scores": self.scores.as_dict(),
            "peaks_env": self.peaks_env,
        }


@dataclass(frozen=True)
class DetectionResult:
    """一次诊断的完整结果。

    Attributes
    ----------
    fr : float
        转频（Hz）。
    tol : float
        本次使用的匹配容差（Hz）。
    frequency_resolution : float
        原始信号的频率分辨率 df（Hz），用于判断容差是否覆盖一个 bin。
    scores : dict[str, float]
        六个分数：``unbalance / misalignment / looseness / outer_race /
        inner_race / rolling_element``。
    max_rotor, max_bearing : TopScore
        转子组与轴承组各自的最高分项。
    max_key, max_confidence : str, float
        全部指标中的最高分项及其分数（兼容旧版单一结论字段）。
    fault_result : str
        人类可读结论（中文），由逐类阈值生成。
    diagnoses : list[str]
        命中的诊断条目列表。
    details : dict[str, float]
        1×/2× 幅值与 SNR、各子项分数等中间量。
    resonance_bands : list[BandAnalysis]
        每个候选带的明细（含未参与聚合的带）。
    peaks_full, peaks_env : list[SpectralPeak]
        原始谱与（峭度最高带 / 前置校验带）包络谱的峰列表。
    precheck : PrecheckInfo
        前置校验快照。
    aggregation : str
        实际使用的频带聚合口径。
    precheck_skipped : bool
        是否因未过闸而跳过了多频带分析。
    """

    fr: float
    tol: float
    frequency_resolution: float
    scores: dict[str, float]
    max_rotor: TopScore
    max_bearing: TopScore
    max_key: str
    max_confidence: float
    fault_result: str
    diagnoses: list[str]
    details: dict[str, float]
    resonance_bands: list[BandAnalysis]
    peaks_full: list[SpectralPeak]
    peaks_env: list[SpectralPeak]
    precheck: PrecheckInfo
    aggregation: str
    precheck_skipped: bool
    score_semantics: str = SCORE_SEMANTICS

    # ---- 兼容输出 ------------------------------------------------------------
    def to_legacy_dict(self) -> dict[str, Any]:
        """转换为旧版 `detect()` 的 dict 结构（键名完全保持不变）。

        供既有脚本/报表平滑迁移使用；新代码请直接使用本对象字段。
        """
        return {
            "fr": self.fr,
            "tol": self.tol,
            "frequency_resolution": self.frequency_resolution,
            "scores": dict(self.scores),
            "max_rotor": self.max_rotor.as_dict(),
            "max_bearing": self.max_bearing.as_dict(),
            "max_key": self.max_key,
            "max_confidence": self.max_confidence,
            "fault_result": self.fault_result,
            "diagnoses": list(self.diagnoses),
            "details": dict(self.details),
            "resonance_band_analysis": [b.as_dict() for b in self.resonance_bands],
            "peaks_full": self.peaks_full,
            "peaks_env": self.peaks_env,
            "precheck": self.precheck.as_dict(),
            "score_semantics": self.score_semantics,
            "resonance_band_selection": (
                "precheck_skipped_full_analysis" if self.precheck_skipped else
                f"aggregation={self.aggregation}"
            ),
        }


class VibrationFaultDetector:
    """滚动轴承与转子振动故障检测器（启发式，非学习模型）。

    Parameters
    ----------
    config : DetectorConfig | None
        完整配置。传 None 时必须通过关键字提供 ``fs``。
    **overrides
        对已有配置的字段覆盖（走 `dataclasses.replace`，仍然校验）。

    Examples
    --------
    >>> det = VibrationFaultDetector(fs=48000.0)
    >>> freqs = characteristic_frequencies(CWRU_DRIVE_END_6205, rpm=1797)
    >>> result = det.detect(wave, freqs)
    >>> result.scores["outer_race"]

    Notes
    ------
    检测器无内部状态（除一次性警告标记），可在多线程下对不同样本并发调用；
    滤波器在每次调用时按参数重新设计（SOS 设计相对滤波本身开销可忽略）。
    """

    def __init__(self, config: DetectorConfig | None = None, **overrides: Any) -> None:
        if config is None:
            if "fs" not in overrides:
                raise ValueError("必须提供 fs（或直接传入 DetectorConfig）")
            config = DetectorConfig(**overrides)
        elif overrides:
            config = replace(config, **overrides)
        self.config = config
        self.bands: tuple[Band, ...] = resolve_bands(config)
        self._warned: set[str] = set()
        self._check_configuration()

    # ------------------------------------------------------------------ 辅助
    def _warn_once(self, key: str, message: str) -> None:
        """同一实例同一类问题只提示一次，避免批量评估刷屏。"""
        if key in self._warned:
            return
        self._warned.add(key)
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    def _check_configuration(self) -> None:
        """启动时的配置健康检查（只告警，不改变任何数值行为）。"""
        cfg = self.config
        if cfg.band_aggregation == "max_high" and self.bands:
            if not excludes_any_band(cfg, self.bands):
                self._warn_once(
                    "max_high_no_effect",
                    f"band_min_high_hz={cfg.effective_band_min_high_hz:.0f} Hz 低于所有候选带上沿，"
                    f"max_high 未排除任何频带，实际等价于 max_all；"
                    f"如需排除低频污染带请显式提高该值（如 48k 用 9600）。",
                )
        if not self.bands:
            self._warn_once(
                "no_bands",
                "没有可用的候选共振带，检测器将回退到全带包络。",
            )

    @property
    def effective_band_min_high_hz(self) -> float:
        """`max_high` 实际生效的低频排除线（Hz）。"""
        return self.config.effective_band_min_high_hz

    # ------------------------------------------------------------------ 守卫
    def half_harmonic_enabled(self, freqs: BearingFrequencies) -> bool:
        """按几何判据决定本次是否采纳 BSF/2 半谐波证据。

        ``|BSF/2 − fr| / fr < half_harmonic_guard_ratio`` 时停用：
        此时「BSF/2」实际贴着转频，匹配到的是轴转速谐波，会把滚珠分虚高、
        同时压掉内圈分。实测 6205 守卫值 0.178（开启）、6203 0.003（关闭）。
        """
        cfg = self.config
        if not cfg.ball_half_harmonic:
            return False
        if cfg.half_harmonic_guard_ratio > 0:
            if freqs.bsf_half_guard_value() < cfg.half_harmonic_guard_ratio:
                return False
        return True

    def _check_frequency_coverage(self, freqs: BearingFrequencies, half_enabled: bool) -> None:
        """校验最高阶谐波是否落在包络谱有效带宽内（`lp_cutoff_env`）。"""
        highest = max(freqs.bpfo, freqs.bpfi, freqs.bsf / 2.0 if half_enabled else freqs.bsf)
        highest_order = highest * self.config.harmonic_max_k
        if highest_order > self.config.lp_cutoff_env:
            self._warn_once(
                "freq_coverage",
                f"{self.config.harmonic_max_k} 阶谐波最高约 {highest_order:.0f} Hz，"
                f"超过 lp_cutoff_env={self.config.lp_cutoff_env:.0f} Hz，"
                f"高阶谐波不会出现在包络谱中，相关证据会被静默丢弃。"
                f"请提高 lp_cutoff_env 或降低 harmonic_max_k。",
            )

    # ------------------------------------------------------------------ 前置校验
    def _envelope_record(self, x: np.ndarray, band: Band) -> BandRecord | None:
        """对指定频带做带通 + 包络 + 谱 + 峰；失败返回 None。"""
        cfg = self.config
        low, high = band
        if not (0 < low < high < cfg.nyquist):
            return None
        try:
            x_band = bandpass_filter(cfg, x, low, high)
            env_band = np.abs(hilbert(x_band))
            env_band = env_band - np.mean(env_band)
            env_band = lowpass_filter(cfg, env_band, cfg.lp_cutoff_env)
            freq, amp = amplitude_spectrum(cfg, env_band)
            return BandRecord(
                band_hz=(float(low), float(high)),
                kurtosis=0.0,
                freq=freq,
                amp=amp,
                peaks=find_spectrum_peaks(cfg, freq, amp),
            )
        except (ValueError, FloatingPointError):
            return None

    def precheck(
        self,
        x: np.ndarray,
        freqs: BearingFrequencies,
        tol: float,
        half_enabled: bool,
    ) -> tuple[PrecheckInfo, BandRecord | None]:
        """Level-0 前置校验：用一次解调的包络谱判断样本是否值得重型分析。

        Returns
        -------
        (PrecheckInfo, BandRecord | None)
            频带构建失败时返回 ``(enabled=True, passed=True, ...)``，即**不拦截**，
            交由 Level-1 决定（避免因数据异常把样本误判为健康）。
        """
        cfg = self.config
        spec = cfg.precheck_band_spec

        if spec is None:
            return (
                PrecheckInfo(
                    enabled=False,
                    threshold=cfg.precheck_threshold,
                    passed=True,
                    max_score=0.0,
                    scores=None,
                    band_hz=None,
                ),
                None,
            )

        if spec == "full":
            env = envelope_demodulate(cfg, x)
            freq, amp = amplitude_spectrum(cfg, env)
            record = BandRecord(
                # 记录「包络谱有效带宽」而不是原始信号频带：链路是
                # hp_cutoff → 包络 → lp_cutoff_env，最终谱只到 lp_cutoff_env。
                band_hz=(0.0, float(cfg.lp_cutoff_env)),
                kurtosis=0.0,
                freq=freq,
                amp=amp,
                peaks=find_spectrum_peaks(cfg, freq, amp),
            )
        else:
            record = self._envelope_record(x, spec)  # type: ignore[arg-type]

        if record is None:
            return (
                PrecheckInfo(
                    enabled=True,
                    threshold=cfg.precheck_threshold,
                    passed=True,
                    max_score=0.0,
                    scores=None,
                    band_hz=None,
                ),
                None,
            )

        scores = self._score_peaks(record.peaks, freqs, tol, half_enabled)
        max_score = float(
            max(scores.outer_race, scores.inner_race, scores.rolling_element)
        )
        info = PrecheckInfo(
            enabled=True,
            threshold=cfg.precheck_threshold,
            passed=bool(max_score >= cfg.precheck_threshold),
            max_score=max_score,
            scores=scores,
            band_hz=record.band_hz,
        )
        return info, record

    # ------------------------------------------------------------------ 评分
    def _score_peaks(
        self,
        peaks: list[SpectralPeak],
        freqs: BearingFrequencies,
        tol: float,
        half_enabled: bool,
    ) -> BandScores:
        """对一张包络谱的峰列表算三类分（薄封装，统一参数来源）。"""
        cfg = self.config
        return score_band(
            peaks,
            freqs,
            tol,
            ball_scoring=cfg.ball_scoring,
            half_harmonic_enabled=half_enabled,
            harmonic_max_k=cfg.harmonic_max_k,
            prom_ratio=cfg.prom_ratio,
        )

    def _rotor_scores(
        self,
        freq_full: np.ndarray,
        amp_full: np.ndarray,
        peaks_full: list[SpectralPeak],
        freqs: BearingFrequencies,
        tol: float,
    ) -> tuple[dict[str, float], dict[str, float]]:
        """计算转子类三项指标，返回 ``(分数, 中间量)``。"""
        cfg = self.config
        amp1 = amplitude_near(freq_full, amp_full, freqs.fr, tol)
        amp2 = amplitude_near(freq_full, amp_full, 2.0 * freqs.fr, tol)
        noise1 = local_noise_floor(freq_full, amp_full, freqs.fr, tol)
        noise2 = local_noise_floor(freq_full, amp_full, 2.0 * freqs.fr, tol)

        snr1 = amp1 / max(noise1, np.finfo(float).tiny)
        snr2 = amp2 / max(noise2, np.finfo(float).tiny)

        # 对数压缩：SNR=10 → 0.33，SNR=1000 → 1.0，避免普通谱峰直接饱和。
        score_unbalance = float(np.clip(np.log10(max(snr1, 1.0)) / 3.0, 0.0, 1.0))
        score_misalignment = float(np.clip(np.log10(max(snr2, 1.0)) / 3.0, 0.0, 1.0))
        score_looseness = float(
            match_harmonic_series(
                peaks_full, freqs.fr, tol, cfg.harmonic_max_k, cfg.prom_ratio
            ).score
        )

        scores = {
            "unbalance": score_unbalance,
            "misalignment": score_misalignment,
            "looseness": score_looseness,
        }
        details = {
            "amp_1x": float(amp1),
            "amp_2x": float(amp2),
            "noise_1x": float(noise1),
            "noise_2x": float(noise2),
            "snr_1x": float(snr1),
            "snr_2x": float(snr2),
        }
        return scores, details

    # ------------------------------------------------------------------ 判定
    def _diagnose(
        self,
        bearing_scores: dict[str, float],
        rotor_scores: dict[str, float],
    ) -> tuple[list[str], str, TopScore, TopScore]:
        """按逐类阈值生成诊断文本（与 CLI 的 predict 使用同一套阈值）。"""
        cfg = self.config
        max_bearing_key = max(bearing_scores, key=bearing_scores.get)
        max_bearing_score = float(bearing_scores[max_bearing_key])
        max_rotor_key = max(rotor_scores, key=rotor_scores.get)
        max_rotor_score = float(rotor_scores[max_rotor_key])

        diagnoses: list[str] = []
        if max_bearing_score >= cfg.bearing_thresholds[max_bearing_key]:
            diagnoses.append(f"疑似轴承故障：{max_bearing_key}")
        if max_rotor_score >= cfg.rotor_threshold:
            diagnoses.append(f"转子异常指标：{max_rotor_key}")

        fault_result = "；".join(diagnoses) if diagnoses else "未发现超过当前阈值的明显故障特征"
        return (
            diagnoses,
            fault_result,
            TopScore(max_rotor_key, max_rotor_score),
            TopScore(max_bearing_key, max_bearing_score),
        )

    # ------------------------------------------------------------------ 主流程
    def detect(
        self,
        wave: np.ndarray,
        rpm: float | BearingFrequencies,
        bpfo: float | None = None,
        bpfi: float | None = None,
        bsf: float | None = None,
        ftf: float | None = None,
    ) -> DetectionResult:
        """对一段振动信号做一次诊断。

        Parameters
        ----------
        wave : np.ndarray
            一维振动信号（有限值，长度 >= 32）。推荐使用从 `dataset` 加载的
            DE/FE 通道，但任何同量纲信号都可送入。
        rpm : float | BearingFrequencies
            轴转速（转/分）；若直接传 :class:`BearingFrequencies`，则忽略后续四个参数。
        bpfo, bpfi, bsf, ftf : float, optional
            四个特征频率（Hz），通常由
            ``characteristic_frequencies(geometry, rpm)`` 一次性得到。

        Returns
        -------
        DetectionResult
            诊断结果；`to_legacy_dict()` 可导出旧版 dict 结构。

        Raises
        ------
        ValueError
            信号非法、转速/特征频率非正，或配置不满足前置条件。

        Notes
        ------
        ``wave`` 的长度决定频率分辨率 ``df = fs/N``，从而决定匹配容差下限
        （``1.5 × df``）。太短的样本（例如 < 1 s @ 12 kHz）容差会变粗，
        容易把相邻谐波错配，建议每段至少 2 s。
        """
        cfg = self.config

        x = as_valid_signal(wave, "detect")
        x = np.asarray(x, dtype=np.float64)
        x = x - np.mean(x)

        # ---- 转速与特征频率（两种入参形态统一到 BearingFrequencies）--------
        if isinstance(rpm, BearingFrequencies):
            freqs = rpm
        else:
            values = {"rpm": rpm, "bpfo": bpfo, "bpfi": bpfi, "bsf": bsf, "ftf": ftf}
            normalized: dict[str, float] = {}
            for name, value in values.items():
                try:
                    number = float(value)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{name} 必须是有限的正数") from exc
                if not np.isfinite(number) or number <= 0:
                    raise ValueError(f"{name} 必须是有限的正数，当前值：{value}")
                normalized[name] = number
            freqs = BearingFrequencies(
                fr=normalized["rpm"] / 60.0,
                bpfo=normalized["bpfo"],
                bpfi=normalized["bpfi"],
                bsf=normalized["bsf"],
                ftf=normalized["ftf"],
            )

        fr = freqs.fr
        df = cfg.fs / x.size
        tol = max(fr * cfg.tol_ratio, 1.5 * df)

        half_enabled = self.half_harmonic_enabled(freqs)
        self._check_frequency_coverage(freqs, half_enabled)

        # ---- ④ 转子指标 -----------------------------------------------------
        freq_full, amp_full = amplitude_spectrum(cfg, x)
        peaks_full = find_spectrum_peaks(cfg, freq_full, amp_full)
        rotor_scores, rotor_details = self._rotor_scores(
            freq_full, amp_full, peaks_full, freqs, tol
        )

        # ---- ⑤ Level-0 前置校验 ---------------------------------------------
        precheck_info, precheck_record = self.precheck(x, freqs, tol, half_enabled)

        if precheck_info.enabled and not precheck_info.passed:
            return self._early_result(
                freqs, tol, df, rotor_scores, rotor_details, peaks_full,
                precheck_info, precheck_record,
            )

        # ---- ⑥ Level-1 频带扫描 ---------------------------------------------
        records = self._scan_bands(x)
        records.sort(key=lambda item: item.kurtosis, reverse=True)
        selected = records[: min(cfg.resonance_top_k, len(records))]
        selected_keys = {record.band_hz for record in selected}

        # 逐带评分（顺序沿用峭度降序，保证输出稳定）
        analyses: list[BandAnalysis] = []
        for record in records:
            if record.scores is None:
                record.scores = self._score_peaks(record.peaks, freqs, tol, half_enabled)
            analyses.append(
                BandAnalysis(
                    band_hz=record.band_hz,
                    kurtosis=float(record.kurtosis),
                    selected_for_aggregation=record.band_hz in selected_keys,
                    scores=record.scores,
                    peaks_env=record.peaks,
                )
            )

        pool = aggregation_pool(
            records, selected_keys, cfg.band_aggregation, cfg.effective_band_min_high_hz
        )

        def aggregate(key: str) -> float:
            return aggregate_value([getattr(r.scores, key) for r in pool], cfg.band_aggregation)

        score_bpfo = aggregate("outer_race")
        score_inner = aggregate("inner_race")
        score_rolling = aggregate("rolling_element")
        score_bpfi_harm = aggregate("bpfi_harmonic")
        score_bpfi_side = aggregate("bpfi_sideband")
        score_bsf_harm = aggregate("bsf_harmonic")
        score_bsf_half = aggregate("bsf_half_harmonic") if half_enabled else 0.0
        score_bsf_side_ftf = aggregate("bsf_side_ftf")
        score_bsf_side_fr = aggregate("bsf_side_fr")
        score_bsf_side = float((score_bsf_side_ftf + score_bsf_side_fr) / 2.0)

        # 兼容旧输出：用峭度最高的带作为 peaks_env 代表。
        peaks_env = selected[0].peaks if selected else []

        bearing_scores = {
            "outer_race": float(score_bpfo),
            "inner_race": float(score_inner),
            "rolling_element": float(score_rolling),
        }
        all_scores = {**rotor_scores, **bearing_scores}
        diagnoses, fault_result, max_rotor, max_bearing = self._diagnose(
            bearing_scores, rotor_scores
        )
        if max_rotor.score >= max_bearing.score:
            max_key, max_confidence = max_rotor.name, max_rotor.score
        else:
            max_key, max_confidence = max_bearing.name, max_bearing.score

        details = {
            **rotor_details,
            "score_bpfo": float(score_bpfo),
            "score_bpfi_harm": float(score_bpfi_harm),
            "score_bpfi_side": float(score_bpfi_side),
            "score_bsf_harm": float(score_bsf_harm),
            "score_bsf_half": float(score_bsf_half),
            "score_bsf_side": float(score_bsf_side),
            "score_bsf_side_ftf": float(score_bsf_side_ftf),
            "score_bsf_side_fr": float(score_bsf_side_fr),
            "score_rolling": float(score_rolling),
        }

        return DetectionResult(
            fr=float(fr),
            tol=float(tol),
            frequency_resolution=float(df),
            scores=all_scores,
            max_rotor=max_rotor,
            max_bearing=max_bearing,
            max_key=max_key,
            max_confidence=float(max_confidence),
            fault_result=fault_result,
            diagnoses=diagnoses,
            details=details,
            resonance_bands=analyses,
            peaks_full=peaks_full,
            peaks_env=peaks_env,
            precheck=precheck_info,
            aggregation=cfg.band_aggregation,
            precheck_skipped=False,
        )

    # ------------------------------------------------------------------ 内部步骤
    def _scan_bands(self, x: np.ndarray) -> list[BandRecord]:
        """对每条候选带做带通 + 峭度 + 包络 + 谱 + 峰。"""
        cfg = self.config
        records: list[BandRecord] = []
        for low, high in self.bands:
            if not (0 < low < high < cfg.nyquist):
                continue
            try:
                x_band = bandpass_filter(cfg, x, low, high)
                band_kurtosis = float(kurtosis(x_band, fisher=False, bias=False))
                if not np.isfinite(band_kurtosis):
                    band_kurtosis = 0.0
                env_band = np.abs(hilbert(x_band))
                env_band = env_band - np.mean(env_band)
                env_band = lowpass_filter(cfg, env_band, cfg.lp_cutoff_env)
                freq, amp = amplitude_spectrum(cfg, env_band)
                records.append(
                    BandRecord(
                        band_hz=(float(low), float(high)),
                        kurtosis=band_kurtosis,
                        freq=freq,
                        amp=amp,
                        peaks=find_spectrum_peaks(cfg, freq, amp),
                    )
                )
            except (ValueError, FloatingPointError):
                # 过窄/过短数据的候选带可能无法滤波，跳过该带即可。
                continue

        if not records:
            # 用户显式配置了非法频带，或 fs 极端导致所有带失效 → 回退全带包络。
            env = envelope_demodulate(cfg, x)
            freq, amp = amplitude_spectrum(cfg, env)
            records.append(
                BandRecord(
                    band_hz=(float(cfg.hp_cutoff), float(cfg.nyquist * 0.95)),
                    kurtosis=0.0,
                    freq=freq,
                    amp=amp,
                    peaks=find_spectrum_peaks(cfg, freq, amp),
                )
            )
        return records

    def _early_result(
        self,
        freqs: BearingFrequencies,
        tol: float,
        df: float,
        rotor_scores: dict[str, float],
        rotor_details: dict[str, float],
        peaks_full: list[SpectralPeak],
        precheck_info: PrecheckInfo,
        precheck_record: BandRecord | None,
    ) -> DetectionResult:
        """Level-0 未过闸时的轻量结果：只用单包络谱的分数 + 转子指标。"""
        scores = precheck_info.scores
        assert scores is not None  # record 构建成功时一定有分数

        bearing_scores = {
            "outer_race": float(scores.outer_race),
            "inner_race": float(scores.inner_race),
            "rolling_element": float(scores.rolling_element),
        }
        all_scores = {**rotor_scores, **bearing_scores}
        diagnoses, fault_result, max_rotor, max_bearing = self._diagnose(
            bearing_scores, rotor_scores
        )
        if max_rotor.score >= max_bearing.score:
            max_key, max_confidence = max_rotor.name, max_rotor.score
        else:
            max_key, max_confidence = max_bearing.name, max_bearing.score

        details = {
            **rotor_details,
            "score_bpfo": float(scores.outer_race),
            "score_bpfi_harm": float(scores.bpfi_harmonic),
            "score_bpfi_side": float(scores.bpfi_sideband),
            "score_bsf_harm": float(scores.bsf_harmonic),
            "score_bsf_half": float(scores.bsf_half_harmonic),
            "score_bsf_side": float((scores.bsf_side_ftf + scores.bsf_side_fr) / 2.0),
            "score_bsf_side_ftf": float(scores.bsf_side_ftf),
            "score_bsf_side_fr": float(scores.bsf_side_fr),
            "score_rolling": float(scores.rolling_element),
        }

        analyses: list[BandAnalysis] = []
        if precheck_record is not None:
            analyses.append(
                BandAnalysis(
                    band_hz=precheck_record.band_hz,
                    kurtosis=0.0,
                    selected_for_aggregation=True,
                    scores=scores,
                    peaks_env=precheck_record.peaks,
                )
            )

        return DetectionResult(
            fr=float(freqs.fr),
            tol=float(tol),
            frequency_resolution=float(df),
            scores=all_scores,
            max_rotor=max_rotor,
            max_bearing=max_bearing,
            max_key=max_key,
            max_confidence=float(max_confidence),
            fault_result=fault_result,
            diagnoses=diagnoses,
            details=details,
            resonance_bands=analyses,
            peaks_full=peaks_full,
            peaks_env=analyses[0].peaks_env if analyses else [],
            precheck=precheck_info,
            aggregation=self.config.band_aggregation,
            precheck_skipped=True,
        )
