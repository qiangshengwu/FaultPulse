"""底层信号处理：校验、滤波、包络解调、幅值谱、寻峰与局部噪声底。

本模块是纯函数层，只依赖 numpy / scipy，不持有任何状态，便于单测与复用。
所有实现都保持零相位（`sosfiltfilt`），不引入相位畸变，因此包络峰位置与
原始冲击时刻对齐——这是后续谐波匹配能成立的前提。

数值口径注意
------------
- `amplitude_spectrum` 使用 Hann 窗 + 窗函数幅值和归一 + 单边谱加倍，输出的是
  **校正后的单边幅值谱**（1.0 幅值正弦 → 峰值 1.0）。
- `find_spectrum_peaks` 的噪声底取**全谱中位数**（含谐波，偏保守），并把
  `noise_floor` 随每个峰一起带回，供后续显著性判断使用。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from .config import Band, DetectorConfig

#: 信号最短长度。低于该长度时 `sosfiltfilt` 的 padding 与统计量都不可靠。
MIN_SIGNAL_LENGTH = 32


@dataclass(frozen=True)
class SpectralPeak:
    """频谱中的一个候选峰。

    Attributes
    ----------
    freq : float
        峰所在频率（Hz）。
    amp : float
        校正后的单边幅值。
    prominence : float
        相对邻近谷底的突出度（scipy 定义，单位与 amp 相同）。
    noise_floor : float
        该谱的全局噪声底（中位数），随峰传递，避免后续再用「全谱最大峰」做基准。
    """

    freq: float
    amp: float
    prominence: float
    noise_floor: float


# ---------------------------------------------------------------- 输入校验
def is_valid_signal(signal: Any, min_length: int = MIN_SIGNAL_LENGTH) -> bool:
    """判断输入是否为可用的一维实数信号。

    要求：numpy ndarray、一维、长度 >= `min_length`、数值类型、非复数、全为有限值。
    """
    if not isinstance(signal, np.ndarray):
        return False
    if signal.ndim != 1 or signal.size < min_length:
        return False
    if not np.issubdtype(signal.dtype, np.number) or np.iscomplexobj(signal):
        return False
    return bool(np.all(np.isfinite(signal)))


def as_valid_signal(signal: Any, method: str, min_length: int = MIN_SIGNAL_LENGTH) -> np.ndarray:
    """校验并转换为 ``float64`` 一维数组；不合法时抛 `ValueError`（错误信息带调用点）。

    Parameters
    ----------
    signal : Any
        待校验信号。
    method : str
        调用方名称，仅用于报错定位（例如 ``"detect"`` / ``"bandpass_filter"``）。
    """
    if not is_valid_signal(signal, min_length):
        raise ValueError(
            f"{method}: signal 必须是有限的一维数值 numpy 数组，长度至少为 {min_length}"
        )
    return np.asarray(signal, dtype=np.float64)


# ---------------------------------------------------------------- 滤波器设计
def design_sos(cfg: DetectorConfig, cutoff: float | Band | Sequence[float], btype: str) -> np.ndarray:
    """设计 Butterworth 二阶节（SOS）滤波器。

    Parameters
    ----------
    cfg : DetectorConfig
        提供 `fs` 与 `filter_order`。
    cutoff : float | (float, float)
        低通/高通传标量截止频率；带通传 ``(low, high)``。单位 Hz。
    btype : {"lowpass", "highpass", "bandpass"}
        滤波器类型。

    Raises
    ------
    ValueError
        截止频率不满足 ``0 < low < high < fs/2``（或标量不满足 ``0 < f < fs/2``）。
    """
    nyquist = cfg.fs / 2.0

    if btype == "bandpass":
        try:
            low = float(cutoff[0])  # type: ignore[index]
            high = float(cutoff[1])  # type: ignore[index]
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError("带通滤波器需要 (low, high) 两个截止频率") from exc
        if not (np.isfinite(low) and np.isfinite(high) and 0 < low < high < nyquist):
            raise ValueError("带通截止频率必须满足 0 < low < high < fs/2")
        wn: Any = [low, high]
    else:
        value = float(cutoff)  # type: ignore[arg-type]
        if not np.isfinite(value) or not (0 < value < nyquist):
            raise ValueError("截止频率必须位于 0 与 fs/2 之间")
        wn = value

    return butter(cfg.filter_order, wn, btype=btype, fs=cfg.fs, output="sos")


def apply_sos(cfg: DetectorConfig, signal: np.ndarray, sos: np.ndarray, method: str) -> np.ndarray:
    """零相位滤波（`sosfiltfilt`）。

    对过短的数据不做因果滤波降级，而是明确报错——静默降级会让相位/幅值口径
    在部分样本上悄悄变化，破坏可比性。
    """
    x = as_valid_signal(signal, method)
    try:
        return sosfiltfilt(sos, x)
    except ValueError as exc:
        raise ValueError(f"{method}: 信号长度不足以执行零相位滤波，或滤波参数不合法") from exc


def bandpass_filter(cfg: DetectorConfig, signal: np.ndarray, low: float, high: float) -> np.ndarray:
    """带通滤波（`low`~`high` Hz，零相位）。"""
    return apply_sos(cfg, signal, design_sos(cfg, (low, high), "bandpass"), "bandpass_filter")


def highpass_filter(cfg: DetectorConfig, signal: np.ndarray, cutoff: float) -> np.ndarray:
    """高通滤波（截止 `cutoff` Hz，零相位）。"""
    return apply_sos(cfg, signal, design_sos(cfg, cutoff, "highpass"), "highpass_filter")


def lowpass_filter(cfg: DetectorConfig, signal: np.ndarray, cutoff: float) -> np.ndarray:
    """低通滤波（截止 `cutoff` Hz，零相位）。"""
    return apply_sos(cfg, signal, design_sos(cfg, cutoff, "lowpass"), "lowpass_filter")


# ---------------------------------------------------------------- 包络解调
def envelope_demodulate(cfg: DetectorConfig, signal: np.ndarray) -> np.ndarray:
    """全带包络解调：去均值 → 高通 → ``|hilbert|`` → 去均值 → 低通。

    这是共振解调法的标准做法：轴承缺陷冲击会激发结构高频共振，冲击的**重复率**
    调制在共振载波的包络上，因此先滤掉低频轴系成分，再用包络把高频载波还原成
    低频冲击序列，最后低通去掉载波残余，得到只含「冲击重复率」的包络信号。

    Parameters
    ----------
    cfg : DetectorConfig
        使用 `hp_cutoff` 与 `lp_cutoff_env`。
    signal : np.ndarray
        原始振动信号（一维有限值）。

    Returns
    -------
    np.ndarray
        包络信号（已去均值、已低通），可直接送入 `amplitude_spectrum`。
    """
    x = as_valid_signal(signal, "envelope_demodulation")
    x = x - np.mean(x)
    x_hp = highpass_filter(cfg, x, cfg.hp_cutoff)
    envelope = np.abs(hilbert(x_hp))
    envelope = envelope - np.mean(envelope)
    return lowpass_filter(cfg, envelope, cfg.lp_cutoff_env)


# ---------------------------------------------------------------- 频谱
def amplitude_spectrum(cfg: DetectorConfig, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """计算校正后的单边幅值谱。

    Parameters
    ----------
    cfg : DetectorConfig
        提供 `fs`。
    signal : np.ndarray
        一维时域信号。

    Returns
    -------
    (freq, amp) : (np.ndarray, np.ndarray)
        ``freq`` 为 ``rfftfreq`` 频率轴，``amp`` 为幅值（1.0 幅值正弦 → 1.0）。

    Notes
    -----
    幅值仍受「频率是否落在 FFT 频点」与信号非平稳性影响，但已消除窗函数导致的
    能量泄漏与单边谱折半问题。
    """
    x = as_valid_signal(signal, "fft_spectrum")
    x = x - np.mean(x)
    n = x.size

    window = np.hanning(n)
    window_sum = float(np.sum(window))
    if window_sum <= np.finfo(float).tiny:
        window = np.ones(n, dtype=np.float64)
        window_sum = float(n)

    amp = np.abs(np.fft.rfft(x * window)) / window_sum

    # 单边谱：除 DC 与 Nyquist 外幅值加倍（Hann 窗下 rfft 已补偿一半能量）。
    if amp.size > 1:
        if n % 2 == 0:
            amp[1:-1] *= 2.0
        else:
            amp[1:] *= 2.0

    freq = np.fft.rfftfreq(n, d=1.0 / cfg.fs)
    return freq, amp


def _median_or_zero(data: np.ndarray) -> float:
    """空数组返回 0.0，否则返回中位数（与旧实现一致）。"""
    arr = np.asarray(data)
    if arr.size == 0:
        return 0.0
    return float(np.median(arr))


def find_spectrum_peaks(cfg: DetectorConfig, freq: np.ndarray, amp: np.ndarray) -> list[SpectralPeak]:
    """在幅值谱上寻找显著峰。

    判据（全部相对**全谱噪声底** = 幅值中位数）：

    - 峰高 >= ``2 × 噪声底``；
    - 突出度 >= ``1.5 × 噪声底``；
    - 相邻峰间距 >= `peak_min_distance` 个 bin。

    Parameters
    ----------
    cfg : DetectorConfig
        使用 `peak_min_distance`。
    freq, amp : np.ndarray
        等长一维频率轴与幅值谱。

    Returns
    -------
    list[SpectralPeak]
        按频率升序的峰列表；输入非法或过短时返回空列表（不抛异常，便于批量容错）。
    """
    freq = np.asarray(freq, dtype=float)
    amp = np.asarray(amp, dtype=float)

    if freq.ndim != 1 or amp.ndim != 1 or freq.size != amp.size or amp.size < 3:
        return []
    if not np.all(np.isfinite(freq)) or not np.all(np.isfinite(amp)):
        return []

    amp = np.maximum(amp, 0.0)
    noise_values = amp[1:] if amp.size > 1 else amp
    noise_floor = _median_or_zero(noise_values)

    max_amp = float(np.max(amp)) if amp.size else 0.0
    numerical_floor = max(max_amp * 1e-12, np.finfo(float).tiny)
    noise_floor = max(float(noise_floor), numerical_floor)

    min_height = max(noise_floor * 2.0, numerical_floor)
    min_prominence = max(noise_floor * 1.5, numerical_floor)

    peak_indices, properties = find_peaks(
        amp,
        height=min_height,
        prominence=min_prominence,
        distance=cfg.peak_min_distance,
    )

    return [
        SpectralPeak(
            freq=float(freq[idx]),
            amp=float(amp[idx]),
            prominence=float(properties["prominences"][i]),
            noise_floor=float(noise_floor),
        )
        for i, idx in enumerate(peak_indices)
    ]


def peak_is_significant(peak: SpectralPeak, prom_ratio: float) -> bool:
    """判断单个峰是否足够显著（相对它自带的噪声底）。

    与旧实现等价：阈值 ``max(1.5 × noise_floor, (1 + prom_ratio) × noise_floor)``。
    由于 `find_spectrum_peaks` 已要求 ``prominence >= 1.5 × noise_floor``，
    当 ``prom_ratio <= 0.5`` 时本函数**恒为真**（见 `docs/参数手册.md` 的
    「已知冗余项」）。保留它是为了让「显式调大 prom_ratio」仍能生效。
    """
    prominence = float(peak.prominence)
    noise_floor = float(peak.noise_floor)
    numerical_floor = np.finfo(float).tiny
    threshold = max(noise_floor * 1.5, numerical_floor)
    if prom_ratio > 0:
        threshold = max(threshold, noise_floor * (1.0 + prom_ratio))
    return prominence >= threshold


def amplitude_near(freq: np.ndarray, amp: np.ndarray, target: float, tol: float) -> float:
    """返回目标频率 ± tol 窗口内的最大谱幅值。

    窗口内没有频点时退化为「最近 bin」取值；目标越界返回 0.0。
    用于 1×/2× 转频幅值读取。
    """
    if freq.size == 0 or amp.size == 0:
        return 0.0
    if target < freq[0] or target > freq[-1]:
        return 0.0

    mask = np.abs(freq - target) <= max(tol, np.finfo(float).eps)
    if np.any(mask):
        return float(np.max(amp[mask]))

    idx = int(np.argmin(np.abs(freq - target)))
    return float(amp[idx])


def local_noise_floor(freq: np.ndarray, amp: np.ndarray, target: float, exclusion: float) -> float:
    """用目标频率两侧的频点估计**局部**噪声底。

    半径取 ``max(10 × df, 5 × exclusion)``，并剔除 ±``max(exclusion, df)`` 内的
    目标峰本身；样本不足 3 个时退回全谱（跳过 DC）中位数。
    用于转频 SNR 计算——全局噪声底会被强故障谐波抬高，导致 SNR 失真。
    """
    if freq.size == 0 or amp.size == 0:
        return np.finfo(float).tiny

    df = float(freq[1] - freq[0]) if freq.size > 1 else 0.0
    radius = max(10.0 * df, 5.0 * exclusion, df)

    mask = (np.abs(freq - target) <= radius) & (np.abs(freq - target) > max(exclusion, df))
    values = amp[mask]

    if values.size < 3:
        values = amp[1:] if amp.size > 1 else amp

    floor = float(np.median(values)) if values.size else 0.0
    max_amp = float(np.max(amp)) if amp.size else 0.0

    return max(floor, max_amp * 1e-12, np.finfo(float).tiny)


def harmonic_score_weights(harmonic_max_k: int) -> list[float]:
    """谐波匹配权重 ``1 / k**0.75``（k = 1..harmonic_max_k）。

    指数 0.75 而不是 1.0：衰减慢于 ``1/k``，让 2、3 次谐波仍保留可观权重，
    避免「只认基频」导致高次谐波证据被浪费。
    """
    return [1.0 / (k ** 0.75) for k in range(1, harmonic_max_k + 1)]


def peaks_within(
    peaks: Iterable[SpectralPeak],
    target: float,
    tol: float,
    prom_ratio: float,
) -> list[SpectralPeak]:
    """筛出频率落在 ``target ± tol`` 且足够显著的峰。"""
    return [
        p
        for p in peaks
        if abs(p.freq - target) <= tol and peak_is_significant(p, prom_ratio)
    ]
