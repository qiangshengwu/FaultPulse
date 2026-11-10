"""
离线振动故障检测器（统一自适应版）

设计原则：**不区分采样率/设备端**。检测器只依赖传入的采样率 fs、轴承几何参数
和转速，内部全部自适应，同一套默认参数对任意采样率统一输出。

自适应项（由 fs 自动推导，无需按 48k/12k 手动调）：
    - 共振候选频带：按 Nyquist 的固定分数比例生成（0.04~0.95 重叠带）
    - band_min_high_hz：默认 0.2×Nyquist（48k→9600、12k→2400），排除低频污染带
    - 前置校验（precheck_band）：默认 "full" 全带包络，与采样率无关
轴承几何参数（滚珠直径/节圆/球数/接触角）由调用方传入，无 de/fe 概念。

兼容接口：
    VibrationFaultDetector(fs, ...)
    detector.detect(wave, rpm, bpfo, bpfi, bsf, ftf)
    detector.calculate_fault_frequencies(bearing_params, rpm)

说明：
- scores 是启发式特征评分，不是经概率校准的故障概率。
- 转子组和轴承组分别判定，允许同时报告两类异常。
- 实际部署前应使用带标签的数据集验证阈值和滤波参数。
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Any

import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks, hilbert
from scipy.stats import kurtosis


Peak = Dict[str, float]


class VibrationFaultDetector:
    """滚动轴承与转子振动故障检测器。"""

    def __init__(
        self,
        fs: float,
        hp_cutoff: float = 800.0,
        lp_cutoff_env: float = 1000.0,
        harmonic_max_k: int = 3,
        peak_min_distance: int = 3,
        prom_ratio: float = 0.15,
        tol_ratio: float = 0.05,
        filter_order: int = 4,
        resonance_bands: List[Tuple[float, float]] | None = None,
        resonance_top_k: int = 2,
        band_aggregation: str = "max_high",
        ball_scoring: str = "balanced",
        band_min_high_hz: float | None = None,
        ball_half_harmonic: bool = False,
        half_harmonic_guard_ratio: float = 0.15,
        precheck_band: Tuple[float, float] | str | None = "full",
        precheck_threshold: float = 0.07,
    ) -> None:
        self.fs = float(fs)
        self.hp_cutoff = float(hp_cutoff)
        self.lp_cutoff_env = float(lp_cutoff_env)
        self.harmonic_max_k = int(harmonic_max_k)
        self.peak_min_distance = int(peak_min_distance)
        self.prom_ratio = float(prom_ratio)
        self.tol_ratio = float(tol_ratio)
        self.filter_order = int(filter_order)
        self.resonance_top_k = int(resonance_top_k)
        self.band_aggregation = str(band_aggregation)
        self.ball_scoring = str(ball_scoring)
        # band_min_high_hz 自适应：默认取 0.2×Nyquist，统一不同采样率行为
        # （48k→9600≈原 10000、12k→2400≈原 2000），无需按采样率手动区分。
        if band_min_high_hz is None:
            self.band_min_high_hz = 0.2 * (self.fs / 2.0)
        else:
            self.band_min_high_hz = float(band_min_high_hz)
        self.ball_half_harmonic = bool(ball_half_harmonic)
        self.half_harmonic_guard_ratio = float(half_harmonic_guard_ratio)
        if precheck_band is None or precheck_band == "full":
            self.precheck_band: Tuple[float, float] | str | None = precheck_band
        else:
            try:
                lo, hi = float(precheck_band[0]), float(precheck_band[1])
            except (TypeError, ValueError, IndexError) as exc:
                raise ValueError(
                    "precheck_band 必须是 None、'full' 或 (lo, hi) 频带"
                ) from exc
            self.precheck_band = (lo, hi)
        self.precheck_threshold = float(precheck_threshold)
        if not np.isfinite(self.half_harmonic_guard_ratio) or self.half_harmonic_guard_ratio < 0:
            raise ValueError("half_harmonic_guard_ratio 必须是非负有限值（0 表示禁用自动守卫）")
        if not np.isfinite(self.precheck_threshold) or self.precheck_threshold < 0:
            raise ValueError("precheck_threshold 必须是非负有限值")
        if isinstance(self.precheck_band, tuple):
            lo, hi = self.precheck_band
            if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi < self.fs / 2.0):
                raise ValueError("precheck_band 必须满足 0 < lo < hi < fs/2")
        if self.band_aggregation not in ("median_topk", "max_all", "max_high"):
            raise ValueError("band_aggregation 必须是 'median_topk' / 'max_all' / 'max_high'")
        if self.ball_scoring not in ("balanced", "legacy"):
            raise ValueError("ball_scoring 必须是 'balanced' 或 'legacy'")
        if not np.isfinite(self.band_min_high_hz) or self.band_min_high_hz <= 0:
            raise ValueError("band_min_high_hz 必须是有限正数")

        # 默认使用重叠共振候选带；真正采用哪些频带由原始信号的峭度排序，
        # 不根据哪一类故障得分最高来选带，避免标签泄漏/偏向某个类别。
        nyquist = self.fs / 2.0
        if resonance_bands is None:
            fractions = [(0.04, 0.25), (0.15, 0.40), (0.30, 0.55),
                         (0.45, 0.70), (0.60, 0.85), (0.75, 0.95)]
            resonance_bands = [
                (max(100.0, lo * nyquist), hi * nyquist)
                for lo, hi in fractions
                if max(100.0, lo * nyquist) < hi * nyquist < nyquist
            ]
        self.resonance_bands = [(float(lo), float(hi)) for lo, hi in resonance_bands]
        if self.resonance_top_k < 1:
            raise ValueError("resonance_top_k 必须 >= 1")

        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs 必须是有限的正数")

        nyquist = self.fs / 2.0
        if not (np.isfinite(self.hp_cutoff) and 0 < self.hp_cutoff < nyquist):
            raise ValueError("hp_cutoff 必须位于 0 与 fs/2 之间")
        if not (
            np.isfinite(self.lp_cutoff_env)
            and 0 < self.lp_cutoff_env < nyquist
        ):
            raise ValueError("lp_cutoff_env 必须位于 0 与 fs/2 之间")
        if self.harmonic_max_k < 1:
            raise ValueError("harmonic_max_k 必须 >= 1")
        if self.peak_min_distance < 1:
            raise ValueError("peak_min_distance 必须 >= 1")
        if not (0 <= self.prom_ratio <= 1):
            raise ValueError("prom_ratio 必须在 [0, 1] 范围内")
        if not (0 < self.tol_ratio <= 1):
            raise ValueError("tol_ratio 必须在 (0, 1] 范围内")
        if self.filter_order < 1:
            raise ValueError("filter_order 必须 >= 1")

    # ------------------------------------------------------------------
    # 轴承故障特征频率
    # ------------------------------------------------------------------
    @staticmethod
    def calculate_fault_frequencies(
        bearing_params: dict,
        rpm: float,
    ) -> Tuple[float, float, float, float]:
        """
        返回 (BPFO, BPFI, BSF, FTF)。

        参数：
            diameter: 滚动体直径 d
            pitch_diameter: 轴承节圆直径 D
            number_of_balls: 滚动体数量 n
            contact_angle: 接触角，单位为度

        理想运动学公式：
            BPFO = n/2 * fr * (1 - d/D*cos(alpha))
            BPFI = n/2 * fr * (1 + d/D*cos(alpha))
            BSF  = D/(2*d) * fr * (1 - (d/D*cos(alpha))**2)
            FTF  = 1/2 * fr * (1 - d/D*cos(alpha))

        注：不同资料可能对 BSF 的“自转频率”或“滚动体故障冲击频率”
        定义不同；这里使用常见的滚动体自转频率公式，不使用平方根项。
        """
        try:
            d = float(bearing_params["diameter"])
            D = float(bearing_params["pitch_diameter"])
            n_raw = float(bearing_params["number_of_balls"])
            alpha_deg = float(bearing_params["contact_angle"])
            rpm_value = float(rpm)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("轴承参数缺失或不是有效数值") from exc

        if not all(np.isfinite(v) for v in (d, D, n_raw, alpha_deg, rpm_value)):
            raise ValueError("轴承参数和转速必须是有限数值")
        if d <= 0 or D <= 0 or d >= D:
            raise ValueError("轴承几何参数必须满足 0 < diameter < pitch_diameter")
        if n_raw < 1 or not n_raw.is_integer():
            raise ValueError("number_of_balls 必须是正整数")
        if rpm_value <= 0:
            raise ValueError("rpm 必须是正数")

        n = int(n_raw)
        alpha = np.deg2rad(alpha_deg)
        fr = rpm_value / 60.0
        ratio = (d / D) * np.cos(alpha)

        # 避免浮点误差导致不合理的几何项。
        term = max(0.0, 1.0 - ratio**2)

        bpfo = (n / 2.0) * fr * (1.0 - ratio)
        bpfi = (n / 2.0) * fr * (1.0 + ratio)
        bsf = (D / (2.0 * d)) * fr * term
        ftf = 0.5 * fr * (1.0 - ratio)

        return float(bpfo), float(bpfi), float(bsf), float(ftf)

    # ------------------------------------------------------------------
    # 输入与滤波
    # ------------------------------------------------------------------
    @staticmethod
    def median(data: np.ndarray) -> float:
        arr = np.asarray(data)
        if arr.size == 0:
            return 0.0
        return float(np.median(arr))

    @staticmethod
    def _validate_signal(signal: Any) -> bool:
        if not isinstance(signal, np.ndarray):
            return False
        if signal.ndim != 1 or signal.size < 32:
            return False
        if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal):
            return False
        return bool(np.all(np.isfinite(signal)))

    def _as_valid_signal(self, signal: np.ndarray, method: str) -> np.ndarray:
        if not self._validate_signal(signal):
            raise ValueError(
                f"{method}: signal 必须是有限的一维数值 numpy 数组，长度至少为 32"
            )
        return np.asarray(signal, dtype=np.float64)

    def _design_sos(self, cutoff: Any, btype: str) -> np.ndarray:
        nyquist = self.fs / 2.0

        if btype == "bandpass":
            try:
                low, high = map(float, cutoff)
            except (TypeError, ValueError) as exc:
                raise ValueError("带通滤波器需要 (low, high) 两个截止频率") from exc
            if not (
                np.isfinite(low)
                and np.isfinite(high)
                and 0 < low < high < nyquist
            ):
                raise ValueError("带通截止频率必须满足 0 < low < high < fs/2")
            wn: Any = [low, high]
        else:
            value = float(cutoff)
            if not np.isfinite(value) or not (0 < value < nyquist):
                raise ValueError("截止频率必须位于 0 与 fs/2 之间")
            wn = value

        return butter(
            self.filter_order,
            wn,
            btype=btype,
            fs=self.fs,
            output="sos",
        )

    def _apply_sos(self, signal: np.ndarray, sos: np.ndarray, method: str) -> np.ndarray:
        x = self._as_valid_signal(signal, method)
        # 对极短数据，sosfiltfilt 可能因 padding 长度不足而失败；
        # 明确报出更容易理解的错误，不静默切换成因果滤波。
        try:
            return sosfiltfilt(sos, x)
        except ValueError as exc:
            raise ValueError(
                f"{method}: 信号长度不足以执行零相位滤波，或滤波参数不合法"
            ) from exc

    def bandpass_filter(
        self,
        signal: np.ndarray,
        low: float,
        high: float,
    ) -> np.ndarray:
        sos = self._design_sos((low, high), "bandpass")
        return self._apply_sos(signal, sos, "bandpass_filter")

    def highpass_filter(self, signal: np.ndarray, cutoff: float) -> np.ndarray:
        sos = self._design_sos(cutoff, "highpass")
        return self._apply_sos(signal, sos, "highpass_filter")

    def lowpass_filter(self, signal: np.ndarray, cutoff: float) -> np.ndarray:
        sos = self._design_sos(cutoff, "lowpass")
        return self._apply_sos(signal, sos, "lowpass_filter")

    def envelope_demodulation(self, signal: np.ndarray) -> np.ndarray:
        """
        高通滤波后进行 Hilbert 包络解调，再低通保留低频调制成分。

        hp_cutoff 应依据传感器安装、共振频带和数据谱图选择；
        它不是所有轴承数据通用的固定最优值。
        """
        x = self._as_valid_signal(signal, "envelope_demodulation")
        x = x - np.mean(x)

        x_hp = self.highpass_filter(x, self.hp_cutoff)
        envelope = np.abs(hilbert(x_hp))
        envelope -= np.mean(envelope)

        return self.lowpass_filter(envelope, self.lp_cutoff_env)

    # ------------------------------------------------------------------
    # 频谱与峰值
    # ------------------------------------------------------------------
    def fft_spectrum(
        self,
        signal: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        返回单边幅值谱。

        使用 Hann 窗降低频谱泄漏，并按窗函数幅值和校正单边谱。
        该处理适合峰值分析；幅值仍受频率是否落在 FFT 频点、
        窗函数及信号非平稳性影响。
        """
        x = self._as_valid_signal(signal, "fft_spectrum")
        x = x - np.mean(x)
        n = x.size

        window = np.hanning(n)
        window_sum = float(np.sum(window))
        if window_sum <= np.finfo(float).tiny:
            window = np.ones(n, dtype=np.float64)
            window_sum = float(n)

        amp = np.abs(np.fft.rfft(x * window)) / window_sum

        if amp.size > 1:
            if n % 2 == 0:
                amp[1:-1] *= 2.0
            else:
                amp[1:] *= 2.0

        freq = np.fft.rfftfreq(n, d=1.0 / self.fs)
        return freq, amp

    def find_spectrum_peaks(
        self,
        freq: np.ndarray,
        amp: np.ndarray,
    ) -> List[Peak]:
        freq = np.asarray(freq, dtype=float)
        amp = np.asarray(amp, dtype=float)

        if (
            freq.ndim != 1
            or amp.ndim != 1
            or freq.size != amp.size
            or amp.size < 3
        ):
            return []
        if not np.all(np.isfinite(freq)) or not np.all(np.isfinite(amp)):
            return []

        amp = np.maximum(amp, 0.0)
        noise_values = amp[1:] if amp.size > 1 else amp
        noise_floor = self.median(noise_values)

        max_amp = float(np.max(amp)) if amp.size else 0.0
        numerical_floor = max(
            max_amp * 1e-12,
            np.finfo(float).tiny,
        )
        noise_floor = max(float(noise_floor), numerical_floor)

        min_height = max(noise_floor * 2.0, numerical_floor)
        min_prominence = max(noise_floor * 1.5, numerical_floor)

        peak_indices, properties = find_peaks(
            amp,
            height=min_height,
            prominence=min_prominence,
            distance=self.peak_min_distance,
        )

        return [
            {
                "freq": float(freq[idx]),
                "amp": float(amp[idx]),
                "prominence": float(properties["prominences"][i]),
                "noise_floor": float(noise_floor),
            }
            for i, idx in enumerate(peak_indices)
        ]

    @staticmethod
    def _peak_is_significant(peak: Peak, prom_ratio: float) -> bool:
        """
        依据峰自身记录的噪声底判断峰是否显著。

        重要改进：不再用“全谱最大峰显著度 × prom_ratio”筛掉其他峰。
        否则一个特别强的 BPFI 峰可能把较弱的谐波和边带全部排除。
        """
        prominence = float(peak.get("prominence", 0.0))
        noise_floor = float(peak.get("noise_floor", 0.0))
        numerical_floor = np.finfo(float).tiny
        threshold = max(noise_floor * 1.5, numerical_floor)
        if prom_ratio > 0:
            threshold = max(threshold, noise_floor * (1.0 + prom_ratio))
        return prominence >= threshold

    def match_harmonic_series(
        self,
        peaks: List[Peak],
        f_target: float,
        tol: float,
    ) -> Tuple[int, float]:
        """匹配谐波并按相对谱幅值连续评分，避免“找到峰=满分”。"""
        if (
            not peaks
            or not np.isfinite(f_target)
            or f_target <= 0
            or not np.isfinite(tol)
            or tol < 0
        ):
            return 0, 0.0

        # 使用同一张谱中峰值幅度作为归一化参考；不把弱峰简单判成不存在，
        # 但弱峰对故障评分的贡献会小于强峰。该分数仍是启发式指标，不是概率。
        spectrum_peak = max(float(p.get("amp", 0.0)) for p in peaks)
        if not np.isfinite(spectrum_peak) or spectrum_peak <= 0:
            return 0, 0.0

        weights = [1.0 / (k ** 0.75) for k in range(1, self.harmonic_max_k + 1)]
        total_weight = float(sum(weights))
        score_sum = 0.0
        hit = 0

        for k, weight in enumerate(weights, start=1):
            target = f_target * k
            candidates = [
                p for p in peaks
                if abs(float(p.get("freq", np.inf)) - target) <= tol
                and self._peak_is_significant(p, self.prom_ratio)
            ]
            if not candidates:
                continue
            peak = max(candidates, key=lambda p: float(p.get("amp", 0.0)))
            amp = max(0.0, float(peak.get("amp", 0.0)))
            prominence = max(0.0, float(peak.get("prominence", 0.0)))
            # 幅值相对量 × 局部峰显著度因子；抑制仅仅擦边命中的微弱峰。
            relative_amp = np.clip(amp / spectrum_peak, 0.0, 1.0)
            prominence_ratio = prominence / max(amp, np.finfo(float).tiny)
            prominence_factor = np.clip(prominence_ratio / 0.25, 0.0, 1.0)
            contribution = float(relative_amp * prominence_factor)
            score_sum += weight * contribution
            if contribution >= 0.01:
                hit += 1

        return hit, float(np.clip(score_sum / max(total_weight, 1e-12), 0.0, 1.0))

    def match_sideband(
        self,
        peaks: List[Peak],
        center_f: float,
        side_step: float,
        tol: float,
    ) -> Tuple[int, float]:
        """匹配对称边带；按边带峰的相对幅值评分，而非仅按命中次数评分。"""
        if (
            not peaks
            or not np.isfinite(center_f)
            or not np.isfinite(side_step)
            or not np.isfinite(tol)
            or center_f <= 0
            or side_step <= 0
            or tol < 0
        ):
            return 0, 0.0

        spectrum_peak = max(float(p.get("amp", 0.0)) for p in peaks)
        if not np.isfinite(spectrum_peak) or spectrum_peak <= 0:
            return 0, 0.0

        order_scores: List[float] = []
        hit = 0
        for order in (1, 2):
            targets = (center_f - order * side_step, center_f + order * side_step)
            matched: List[Peak] = []
            for target in targets:
                candidates = [
                    p for p in peaks
                    if target > 0
                    and abs(float(p.get("freq", np.inf)) - target) <= tol
                    and self._peak_is_significant(p, self.prom_ratio)
                ]
                if candidates:
                    matched.append(max(candidates, key=lambda p: float(p.get("amp", 0.0))))
            if len(matched) == 2:
                rel = [max(0.0, float(p.get("amp", 0.0))) / spectrum_peak for p in matched]
                prominence = [
                    max(0.0, float(p.get("prominence", 0.0))) /
                    max(float(p.get("amp", 0.0)), np.finfo(float).tiny)
                    for p in matched
                ]
                quality = min(1.0, min(prominence) / 0.25)
                order_score = float(min(rel) * quality)
                order_scores.append(order_score)
                if order_score >= 0.01:
                    hit += 1
            else:
                order_scores.append(0.0)

        return hit, float(np.mean(order_scores))

    @staticmethod
    def _amplitude_near(
        freq: np.ndarray,
        amp: np.ndarray,
        target: float,
        tol: float,
    ) -> float:
        """返回目标频率容差窗内的最大谱幅值。"""
        if freq.size == 0 or amp.size == 0:
            return 0.0
        if target < freq[0] or target > freq[-1]:
            return 0.0

        mask = np.abs(freq - target) <= max(
            tol,
            np.finfo(float).eps,
        )
        if np.any(mask):
            return float(np.max(amp[mask]))

        idx = int(np.argmin(np.abs(freq - target)))
        return float(amp[idx])

    @staticmethod
    def _local_noise_floor(
        freq: np.ndarray,
        amp: np.ndarray,
        target: float,
        exclusion: float,
    ) -> float:
        """用目标峰两侧的频点估计局部噪声底，尽量排除目标峰。"""
        if freq.size == 0 or amp.size == 0:
            return np.finfo(float).tiny

        df = float(freq[1] - freq[0]) if freq.size > 1 else 0.0
        radius = max(10.0 * df, 5.0 * exclusion, df)

        mask = (
            (np.abs(freq - target) <= radius)
            & (np.abs(freq - target) > max(exclusion, df))
        )
        values = amp[mask]

        if values.size < 3:
            values = amp[1:] if amp.size > 1 else amp

        floor = float(np.median(values)) if values.size else 0.0
        max_amp = float(np.max(amp)) if amp.size else 0.0

        return max(
            floor,
            max_amp * 1e-12,
            np.finfo(float).tiny,
        )

    # ------------------------------------------------------------------
    # 前置校验（Level-0 门控）与单频带评分
    # ------------------------------------------------------------------
    def _score_one_band(
        self,
        peaks: List[Peak],
        bpfo: float,
        bpfi: float,
        bsf: float,
        ftf: float,
        fr: float,
        tol: float,
        half_enabled: bool,
    ) -> Dict[str, float]:
        """对单张包络谱峰值列表计算三类故障分（与 detect 内联逻辑一致）。"""
        _, outer = self.match_harmonic_series(peaks, bpfo, tol)
        _, inner_harm = self.match_harmonic_series(peaks, bpfi, tol)
        _, inner_side = self.match_sideband(peaks, bpfi, fr, tol)
        _, ball_harm = self.match_harmonic_series(peaks, bsf, tol)
        _, ball_side_ftf = self.match_sideband(peaks, bsf, ftf, tol)
        _, ball_side_fr = self.match_sideband(peaks, bsf, fr, tol)
        ball_half = 0.0
        if half_enabled and np.isfinite(bsf) and bsf > 0:
            _, ball_half = self.match_harmonic_series(peaks, bsf / 2.0, tol)
        ball_harm_eff = max(ball_harm, ball_half) if half_enabled else ball_harm
        return {
            "outer_race": float(outer),
            "inner_race": float((inner_harm + inner_side) / 2.0),
            "rolling_element": float(
                0.60 * ball_harm_eff + 0.40 * max(ball_side_ftf, ball_side_fr)
                if self.ball_scoring == "balanced"
                else 0.50 * ball_harm_eff + 0.25 * ball_side_ftf + 0.25 * ball_side_fr
            ),
            "score_bpfi_harm": float(inner_harm),
            "score_bpfi_side": float(inner_side),
            "score_bsf_harm": float(ball_harm),
            "score_bsf_half": float(ball_half),
            "score_bsf_side_ftf": float(ball_side_ftf),
            "score_bsf_side_fr": float(ball_side_fr),
        }

    def _envelope_band_record(
        self,
        x: np.ndarray,
        low: float,
        high: float,
    ) -> Dict[str, Any] | None:
        """对单个共振频带做带通→包络→谱→峰值，返回与 detect 内一致的记录。"""
        if not (0 < low < high < self.fs / 2.0):
            return None
        try:
            x_band = self.bandpass_filter(x, low, high)
            env_band = np.abs(hilbert(x_band))
            env_band -= np.mean(env_band)
            env_band = self.lowpass_filter(env_band, self.lp_cutoff_env)
            f_band, a_band = self.fft_spectrum(env_band)
            return {
                "band_hz": [float(low), float(high)],
                "freq": f_band,
                "amp": a_band,
                "peaks": self.find_spectrum_peaks(f_band, a_band),
            }
        except (ValueError, FloatingPointError):
            return None

    def precheck(
        self,
        x: np.ndarray,
        rpm: float,
        bpfo: float,
        bpfi: float,
        bsf: float,
        ftf: float,
        fr: float,
        tol: float,
        half_enabled: bool,
    ) -> Dict[str, Any]:
        """
        Level-0 前置校验：只用单个宽共振带的包络谱，计算三类故障分。

        返回：
            passed: bool —— max(外圈,内圈,滚珠) >= precheck_threshold 才为 True
            max_score, scores, record（供检测器决定是否跳过重型多频带分析）
        """
        if self.precheck_band is None:
            return {"enabled": False, "passed": True, "max_score": 0.0,
                    "scores": {}, "record": None}
        if self.precheck_band == "full":
            # 全带包络（hp_cutoff → 包络 → 低通），无需带通，最省。
            env = self.envelope_demodulation(x)
            f_env, a_env = self.fft_spectrum(env)
            record = {
                "band_hz": [float(self.hp_cutoff), float(self.fs / 2.0)],
                "freq": f_env,
                "amp": a_env,
                "peaks": self.find_spectrum_peaks(f_env, a_env),
            }
        else:
            lo, hi = self.precheck_band
            record = self._envelope_band_record(x, lo, hi)
        if record is None:
            # 前置频带无法构建（异常数据）→ 不拦截，交由重型分析决定。
            return {"enabled": True, "passed": True, "max_score": 0.0,
                    "scores": {}, "record": None}
        scores = self._score_one_band(
            record["peaks"], bpfo, bpfi, bsf, ftf, fr, tol, half_enabled
        )
        max_score = float(max(scores["outer_race"], scores["inner_race"],
                              scores["rolling_element"]))
        return {
            "enabled": True,
            "threshold": float(self.precheck_threshold),
            "passed": bool(max_score >= self.precheck_threshold),
            "max_score": float(max_score),
            "scores": scores,
            "record": record,
        }

    # ------------------------------------------------------------------
    # 诊断主流程
    # ------------------------------------------------------------------
    def detect(
        self,
        wave: np.ndarray,
        rpm: float,
        bpfo: float,
        bpfi: float,
        bsf: float,
        ftf: float,
    ) -> Dict[str, Any]:
        """
        检测转子和轴承故障特征。

        返回字段兼容旧版：
            fr, tol, frequency_resolution, scores, fault_result,
            max_confidence, peaks_full, peaks_env

        新增字段：
            max_rotor, max_bearing, max_key, diagnoses, details,
            score_semantics
        """
        x = self._as_valid_signal(wave, "detect")

        values = {
            "rpm": rpm,
            "bpfo": bpfo,
            "bpfi": bpfi,
            "bsf": bsf,
            "ftf": ftf,
        }
        normalized: Dict[str, float] = {}

        for name, value in values.items():
            try:
                number = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} 必须是有限的正数") from exc
            if not np.isfinite(number) or number <= 0:
                raise ValueError(f"{name} 必须是有限的正数，当前值：{value}")
            normalized[name] = number

        rpm = normalized["rpm"]
        bpfo = normalized["bpfo"]
        bpfi = normalized["bpfi"]
        bsf = normalized["bsf"]
        ftf = normalized["ftf"]

        x = np.asarray(x, dtype=np.float64)
        x = x - np.mean(x)

        fr = rpm / 60.0
        df = self.fs / x.size
        tol = max(fr * self.tol_ratio, 1.5 * df)

        # 半谐波自动守卫：BSF/2 若接近转频 fr（|bsf/2-fr|/fr < guard_ratio），
        # 则“BSF/2 半谐波”匹配实际是在抓轴转速谐波，会系统性抬高滚珠分、压掉内圈分，
        # 故自动停用半谐波证据。对 6205(BSF/2=1.18fr) 保持开启，对 6203(BSF/2≈0.997fr) 自动关闭。
        half_enabled = self.ball_half_harmonic
        if (half_enabled and self.half_harmonic_guard_ratio > 0
                and np.isfinite(fr) and fr > 0
                and np.isfinite(bsf) and bsf > 0):
            if abs(bsf / 2.0 - fr) / fr < self.half_harmonic_guard_ratio:
                half_enabled = False

        # 1) 原始频谱：转子相关指标
        freq_full, amp_full = self.fft_spectrum(x)
        peaks_full = self.find_spectrum_peaks(freq_full, amp_full)

        amp1 = self._amplitude_near(freq_full, amp_full, fr, tol)
        amp2 = self._amplitude_near(freq_full, amp_full, 2.0 * fr, tol)

        noise1 = self._local_noise_floor(freq_full, amp_full, fr, tol)
        noise2 = self._local_noise_floor(freq_full, amp_full, 2.0 * fr, tol)

        snr1 = amp1 / max(noise1, np.finfo(float).tiny)
        snr2 = amp2 / max(noise2, np.finfo(float).tiny)

        # 对数压缩，避免普通谱峰因 SNR 数值较大而直接饱和到 1.0。
        score_unbalance = float(np.clip(np.log10(max(snr1, 1.0)) / 3.0, 0.0, 1.0))
        score_misalignment = float(np.clip(np.log10(max(snr2, 1.0)) / 3.0, 0.0, 1.0))

        _, score_looseness = self.match_harmonic_series(
            peaks_full, fr, tol
        )
        score_looseness = float(np.clip(score_looseness, 0.0, 1.0))

        # 2.5) Level-0 前置校验：只有当单个宽共振带的包络谱出现故障特征频率谐波
        # （max 分 >= precheck_threshold）时，才值得进入下方重型多频带包络分析。
        # 否则直接以“转子指标 + 前置校验分数”返回，跳过昂贵的 6 频带解调。
        precheck_info = self.precheck(
            x, rpm, bpfo, bpfi, bsf, ftf, fr, tol, half_enabled
        )
        if precheck_info["enabled"] and not precheck_info["passed"]:
            p_scores = precheck_info["scores"]
            record = precheck_info["record"]
            bearing_early = {
                "outer_race": float(p_scores["outer_race"]),
                "inner_race": float(p_scores["inner_race"]),
                "rolling_element": float(p_scores["rolling_element"]),
            }
            rotor_early = {
                "unbalance": float(score_unbalance),
                "misalignment": float(score_misalignment),
                "looseness": float(score_looseness),
            }
            all_early = {**rotor_early, **bearing_early}
            m_rotor = max(rotor_early, key=rotor_early.get)
            m_bearing = max(bearing_early, key=bearing_early.get)
            s_rotor = float(rotor_early[m_rotor])
            s_bearing = float(bearing_early[m_bearing])
            if s_rotor >= s_bearing:
                max_key, max_score = m_rotor, s_rotor
            else:
                max_key, max_score = m_bearing, s_bearing
            diag: List[str] = []
            if s_bearing >= 0.30:
                diag.append(f"疑似轴承故障：{m_bearing}")
            if s_rotor >= 0.60:
                diag.append(f"转子异常指标：{m_rotor}")
            fault_early = "；".join(diag) if diag else "未发现超过当前阈值的明显故障特征"
            early_peaks = record["peaks"] if record is not None else []
            early_band_analysis = [] if record is None else [{
                "band_hz": record["band_hz"], "kurtosis": 0.0,
                "selected_for_aggregation": True,
                "scores": p_scores, "peaks_env": record["peaks"],
            }]
            return {
                "fr": float(fr),
                "tol": float(tol),
                "frequency_resolution": float(df),
                "scores": all_early,
                "max_rotor": {"name": m_rotor, "score": s_rotor},
                "max_bearing": {"name": m_bearing, "score": s_bearing},
                "max_key": max_key,
                "max_confidence": float(max_score),
                "fault_result": fault_early,
                "diagnoses": diag,
                "details": {
                    "amp_1x": float(amp1), "amp_2x": float(amp2),
                    "noise_1x": float(noise1), "noise_2x": float(noise2),
                    "snr_1x": float(snr1), "snr_2x": float(snr2),
                    "score_bpfo": float(p_scores["outer_race"]),
                    "score_bpfi_harm": float(p_scores["score_bpfi_harm"]),
                    "score_bpfi_side": float(p_scores["score_bpfi_side"]),
                    "score_bsf_harm": float(p_scores["score_bsf_harm"]),
                    "score_bsf_half": float(p_scores["score_bsf_half"]),
                    "score_bsf_side": float(
                        (p_scores["score_bsf_side_ftf"] + p_scores["score_bsf_side_fr"]) / 2.0),
                    "score_bsf_side_ftf": float(p_scores["score_bsf_side_ftf"]),
                    "score_bsf_side_fr": float(p_scores["score_bsf_side_fr"]),
                    "score_rolling": float(p_scores["rolling_element"]),
                },
                "resonance_band_analysis": early_band_analysis,
                "peaks_full": peaks_full,
                "peaks_env": early_peaks,
                "precheck": precheck_info,
                "score_semantics": "heuristic_score_not_calibrated_probability",
                "resonance_band_selection": "precheck_skipped_full_analysis",
            }

        # 2) 共振频带扫描 + 包络谱：轴承故障相关指标
        # 先对每个候选带做带通，再 Hilbert 解调；按带通信号峭度选出 top-k。
        # 选带过程不读取故障频率得分，避免“哪个故障得分高就选哪个频带”的循环偏差。
        band_records: List[Dict[str, Any]] = []
        for low, high in self.resonance_bands:
            if not (0 < low < high < self.fs / 2.0):
                continue
            try:
                x_band = self.bandpass_filter(x, low, high)
                band_kurtosis = float(kurtosis(x_band, fisher=False, bias=False))
                if not np.isfinite(band_kurtosis):
                    band_kurtosis = 0.0
                env_band = np.abs(hilbert(x_band))
                env_band -= np.mean(env_band)
                env_band = self.lowpass_filter(env_band, self.lp_cutoff_env)
                f_band, a_band = self.fft_spectrum(env_band)
                p_band = self.find_spectrum_peaks(f_band, a_band)
                band_records.append({
                    "band_hz": [float(low), float(high)],
                    "kurtosis": band_kurtosis,
                    "freq": f_band,
                    "amp": a_band,
                    "peaks": p_band,
                })
            except (ValueError, FloatingPointError):
                # 某些过窄/过短数据的候选带可能无法滤波，记录中略过。
                continue

        if not band_records:
            # 兼容用户显式配置空频带或全部候选带不合法的情况。
            env_signal = self.envelope_demodulation(x)
            freq_env, amp_env = self.fft_spectrum(env_signal)
            peaks_env = self.find_spectrum_peaks(freq_env, amp_env)
            band_records = [{
                "band_hz": [float(self.hp_cutoff), float(self.fs / 2.0 * 0.95)],
                "kurtosis": 0.0, "freq": freq_env, "amp": amp_env,
                "peaks": peaks_env,
            }]

        band_records.sort(key=lambda item: item["kurtosis"], reverse=True)
        selected_bands = band_records[:min(self.resonance_top_k, len(band_records))]

        def score_one_band(record: Dict[str, Any]) -> Dict[str, float]:
            return self._score_one_band(
                record["peaks"], bpfo, bpfi, bsf, ftf, fr, tol, half_enabled
            )

        selected_keys = {tuple(record["band_hz"]) for record in selected_bands}
        all_band_scores = []
        for record in band_records:
            band_scores = score_one_band(record)
            all_band_scores.append({
                "band_hz": record["band_hz"],
                "kurtosis": record["kurtosis"],
                "selected_for_aggregation": tuple(record["band_hz"]) in selected_keys,
                "scores": band_scores,
                "peaks_env": record["peaks"],
            })
        per_band_scores = [
            item for item in all_band_scores
            if item["selected_for_aggregation"]
        ]

        # 聚合口径：
        #   median_topk —— 只在按峭度选出的 top-k 频带内取中位数（旧行为）。
        #   max_all    —— 对全部候选频带，逐类取该类自身分数最高值。
        #   max_high   —— 同 max_all，但排除上沿 < band_min_high_hz 的低频带。
        # 关键改进：
        #   1) 滚珠/内圈故障能量分散，承载其故障的频带峭度往往偏低，按峭度硬选 top-k
        #      会淘汰这些频带导致漏检；max_all/max_high 让每类保留自身最强证据。
        #   2) 低频带（约 <10kHz）混入转频/轴系谐波，会让外圈/内圈分数在滚珠类样本里
        #      虚高；max_high 排除这些频带，避免滚珠被误判为外圈/内圈。
        # 注意：这不是学习得到的分类器；阈值仍需用训练/验证集标定。
        if self.band_aggregation == "median_topk":
            pool = per_band_scores
        elif self.band_aggregation == "max_all":
            pool = all_band_scores
        else:  # max_high
            pool = [b for b in all_band_scores if b["band_hz"][1] >= self.band_min_high_hz]
            if not pool:
                pool = all_band_scores

        def aggregate(scores_list, key: str) -> float:
            vals = [item["scores"][key] for item in scores_list]
            if self.band_aggregation == "median_topk":
                return float(np.median(vals)) if vals else 0.0
            return float(max(vals)) if vals else 0.0

        score_bpfo = aggregate(pool, "outer_race")
        score_inner = aggregate(pool, "inner_race")
        score_rolling = aggregate(pool, "rolling_element")
        score_bpfi_harm = aggregate(pool, "score_bpfi_harm")
        score_bpfi_side = aggregate(pool, "score_bpfi_side")
        score_bsf_harm = aggregate(pool, "score_bsf_harm")
        score_bsf_half = aggregate(pool, "score_bsf_half") if half_enabled else 0.0
        score_bsf_side_ftf = aggregate(pool, "score_bsf_side_ftf")
        score_bsf_side_fr = aggregate(pool, "score_bsf_side_fr")
        score_bsf_side = float((score_bsf_side_ftf + score_bsf_side_fr) / 2.0)

        # 兼容旧输出：采用峭度最高的候选带作为 peaks_env；同时返回所有频带结果。
        freq_env = selected_bands[0]["freq"]
        amp_env = selected_bands[0]["amp"]
        peaks_env = selected_bands[0]["peaks"]

        # 3) 汇总评分
        rotor_scores = {
            "unbalance": score_unbalance,
            "misalignment": score_misalignment,
            "looseness": score_looseness,
        }
        bearing_scores = {
            "outer_race": score_bpfo,
            "inner_race": score_inner,
            "rolling_element": score_rolling,
        }
        all_scores = {**rotor_scores, **bearing_scores}

        max_rotor_key = max(rotor_scores, key=rotor_scores.get)
        max_bearing_key = max(bearing_scores, key=bearing_scores.get)
        max_rotor_score = float(rotor_scores[max_rotor_key])
        max_bearing_score = float(bearing_scores[max_bearing_key])

        # 兼容旧版单一最高分字段；注意它不代表概率。
        if max_rotor_score >= max_bearing_score:
            max_key = max_rotor_key
            max_score = max_rotor_score
        else:
            max_key = max_bearing_key
            max_score = max_bearing_score

        # 4) 分组判定。
        # 这些阈值是初始工程阈值，必须用有标签的数据集校准。
        rotor_threshold = 0.60
        bearing_threshold = 0.30

        diagnoses: List[str] = []
        if max_bearing_score >= bearing_threshold:
            diagnoses.append(f"疑似轴承故障：{max_bearing_key}")
        if max_rotor_score >= rotor_threshold:
            diagnoses.append(f"转子异常指标：{max_rotor_key}")

        if diagnoses:
            fault_result = "；".join(diagnoses)
        else:
            fault_result = "未发现超过当前阈值的明显故障特征"

        return {
            "fr": float(fr),
            "tol": float(tol),
            "frequency_resolution": float(df),
            "scores": all_scores,
            "max_rotor": {
                "name": max_rotor_key,
                "score": max_rotor_score,
            },
            "max_bearing": {
                "name": max_bearing_key,
                "score": max_bearing_score,
            },
            "max_key": max_key,
            "max_confidence": float(max_score),
            "fault_result": fault_result,
            "diagnoses": diagnoses,
            "details": {
                "amp_1x": float(amp1),
                "amp_2x": float(amp2),
                "noise_1x": float(noise1),
                "noise_2x": float(noise2),
                "snr_1x": float(snr1),
                "snr_2x": float(snr2),
                "score_bpfo": float(score_bpfo),
                "score_bpfi_harm": float(score_bpfi_harm),
                "score_bpfi_side": float(score_bpfi_side),
                "score_bsf_harm": float(score_bsf_harm),
                "score_bsf_half": float(score_bsf_half),
                "score_bsf_side": float(score_bsf_side),
                "score_bsf_side_ftf": float(score_bsf_side_ftf),
                "score_bsf_side_fr": float(score_bsf_side_fr),
                "score_rolling": float(score_rolling),
            },
            "resonance_band_analysis": [
                {
                    "band_hz": item["band_hz"],
                    "kurtosis": float(item["kurtosis"]),
                    "selected_for_aggregation": bool(item["selected_for_aggregation"]),
                    "scores": item["scores"],
                    "peaks_env": item["peaks_env"],
                }
                for item in all_band_scores
            ],
            "peaks_full": peaks_full,
            "peaks_env": peaks_env,
            "precheck": precheck_info,
            "score_semantics": "heuristic_score_not_calibrated_probability",
            "resonance_band_selection": "top_k_by_time_domain_kurtosis_then_median_scores",
        }


if __name__ == "__main__":
    # 仅用于接口冒烟测试，不代表真实故障诊断准确率。
    fs = 10_000.0
    rpm = 1480.0
    fr = rpm / 60.0

    params = {
        "diameter": 7.94,
        "pitch_diameter": 39.04,
        "number_of_balls": 9,
        "contact_angle": 0.0,
    }

    bpfo, bpfi, bsf, ftf = VibrationFaultDetector.calculate_fault_frequencies(
        params, rpm
    )

    t = np.arange(int(fs * 2.0)) / fs
    rng = np.random.default_rng(42)

    # 模拟高频共振载波被低频冲击调制的信号，仅用于检查程序能否运行。
    pulse_phase = (t * ftf) % 1.0
    pulse_train = np.exp(-0.5 * ((pulse_phase - 0.15) / 0.04) ** 2)
    wave = 0.02 * np.sin(2 * np.pi * fr * t)
    wave += (1.0 + 2.0 * pulse_train) * 0.8 * np.sin(2 * np.pi * 2500.0 * t)
    wave += 0.10 * rng.standard_normal(t.size)

    detector = VibrationFaultDetector(
        fs=fs,
        hp_cutoff=800.0,
        lp_cutoff_env=1000.0,
        tol_ratio=0.03,
    )
    result = detector.detect(wave, rpm, bpfo, bpfi, bsf, ftf)

    print("===== 理论故障特征频率 =====")
    print(f"FR   : {fr:.3f} Hz")
    print(f"BPFO : {bpfo:.3f} Hz")
    print(f"BPFI : {bpfi:.3f} Hz")
    print(f"BSF  : {bsf:.3f} Hz")
    print(f"FTF  : {ftf:.3f} Hz")

    print("\n===== 故障评分 =====")
    for name, score in result["scores"].items():
        print(f"{name:16s}: {score:.3f}")

    print(f"\n判定结果：{result['fault_result']}")
    print(f"最高单项分数：{result['max_confidence']:.3f}")

    print("\n===== 中间指标 =====")
    for name, value in result["details"].items():
        print(f"{name:20s}: {value:.6g}")
