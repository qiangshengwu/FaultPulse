"""检测器配置：所有可调参数的**唯一来源**，含默认值、取值范围与前置条件校验。

设计约定
--------
1. 这里定义的是「生产默认配置」，与 `docs/准确率基线.md` 中记录的四数据集实测结果
   一一对应。任何默认值的改动都必须重跑基线并更新该文档。
2. `DetectorConfig` 是 frozen dataclass：实例化后不可变，便于多线程复用与缓存；
   校验集中在 `__post_init__`，非法参数一律抛 `ValueError`（不做静默纠正）。
3. `band_min_high_hz=None` 的自适应口径为 ``0.2 × Nyquist = 0.1 × fs``
   （48 kHz → 4800 Hz，12 kHz → 1200 Hz）。注意：旧版注释/README 曾写作
   「0.2×Nyquist（48k→9600、12k→2400）」，那两个数字实际是 ``0.2 × fs``，
   与代码差 2 倍。本包显式采用 ``0.1 × fs`` 并保留旧代码的数值行为（准确率基线锁定），
   差异与取舍见 `docs/准确率基线.md` 第 3 节。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

Band = tuple[float, float]

#: 候选共振带的 Nyquist 分数比例（相对片中的 50% 重叠带）。
#: 生成规则见 :func:`bearing_diag.bands.build_default_bands`。
DEFAULT_BAND_FRACTIONS: tuple[Band, ...] = (
    (0.04, 0.25),
    (0.15, 0.40),
    (0.30, 0.55),
    (0.45, 0.70),
    (0.60, 0.85),
    (0.75, 0.95),
)

BandAggregation = Literal["median_topk", "max_all", "max_high"]
BallScoring = Literal["balanced", "legacy"]

#: 生产默认阈值。来源：在 48 kHz 驱动端 51 个故障 + 4 个正常样本上网格搜索
#: （目标 = 正常误报 0 且故障召回最大）。详见 `docs/准确率基线.md`。
DEFAULT_BEARING_THRESHOLDS: dict[str, float] = {
    "outer_race": 0.338,
    "inner_race": 0.280,
    "rolling_element": 0.241,
}
DEFAULT_ROTOR_THRESHOLD: float = 0.60


@dataclass(frozen=True)
class DetectorConfig:
    """振动故障检测的全部参数。

    Parameters
    ----------
    fs : float
        采样率（Hz），必填。所有频率参数都相对于它定义，检测器内部不区分
        12 kHz / 48 kHz，也不需要调用方声明「这是驱动端还是风扇端」。
    hp_cutoff : float, default 800.0
        包络解调前的高通截止（Hz）。作用是从原始振动中剔除转频、不对中等
        低频成分，只保留可能承载轴承缺陷冲击的高频共振区。
        前置条件：``0 < hp_cutoff < fs/2``；经验上应低于最低故障特征频率的一半。
    lp_cutoff_env : float, default 1000.0
        包络谱的低通截止（Hz），**决定了可分析的最高故障特征频率**。
        前置条件：``0 < lp_cutoff_env < fs/2``；且
        ``harmonic_max_k × max(BPFO, BPFI, BSF/2)`` 应小于它，否则高阶谐波
        无法出现在包络谱里（检测器会在 `detect()` 里给出运行时警告）。
    harmonic_max_k : int, default 3
        每条谐波序列匹配的阶数（1..k），必须 >= 1。
    peak_min_distance : int, default 3
        寻峰最小间距（单位：FFT bin）。必须 >= 1。
    prom_ratio : float, default 0.15
        峰值显著性比例项，范围 [0, 1]。
        注意：`find_spectrum_peaks` 已施加 ``1.5 × 噪声底`` 的显著度门槛，
        因此当 ``prom_ratio <= 0.5`` 时本项不会额外筛掉任何峰（详见
        `docs/参数手册.md` 的「已知冗余项」）。
    tol_ratio : float, default 0.03
        故障频率匹配容差 = ``tol_ratio × fr``，并取 ``max(该值, 1.5 × df)``
        兜底（低转速时防止容差小于一个 FFT bin）。范围 (0, 1]。
    filter_order : int, default 4
        Butterworth 阶数（SOS 形式，零相位 `sosfiltfilt`）。必须 >= 1。
    resonance_bands : Sequence[Band] | None, default None
        候选共振频带 ``[(lo, hi), ...]``（Hz）。None 表示按
        :data:`DEFAULT_BAND_FRACTIONS` 依 fs 自适应生成。
    resonance_top_k : int, default 2
        按峭度排序保留的频带数。**仅** `median_topk` 聚合口径与兼容输出
        使用；`max_all` / `max_high` 不使用它。必须 >= 1。
    band_aggregation : {"median_topk", "max_all", "max_high"}, default "max_high"
        多频带聚合口径：

        - ``median_topk``：只在按峭度入选的 top-k 带内取各类分数中位数（旧行为）；
        - ``max_all``：全部候选带逐类取该类分数最大值；
        - ``max_high``：同 ``max_all``，但先排除上沿 < `band_min_high_hz` 的低频带。
    band_min_high_hz : float | None, default None
        `max_high` 的低频带排除线（Hz）。None → 自适应 ``0.1 × fs``。
        前置条件：有限正数。
    ball_scoring : {"balanced", "legacy"}, default "balanced"
        滚珠评分组合公式：

        - ``balanced``：``0.6 × max(BSF 谐波, BSF/2 谐波) + 0.4 × max(FTF 边带, fr 边带)``
        - ``legacy``：``0.5 × BSF 谐波 + 0.25 × FTF 边带 + 0.25 × fr 边带``
    ball_half_harmonic : bool, default True
        是否额外匹配 BSF/2 半谐波序列（滚动体缺陷交替撞击内外圈会产生
        冲击重复率减半的分裂特征）。默认开启，但受
        `half_harmonic_guard_ratio` 守卫自动关闭。
    half_harmonic_guard_ratio : float, default 0.15
        半谐波自动守卫：若 ``|BSF/2 − fr| / fr < 本值``，说明「BSF/2」其实
        贴着转频，匹配到的只是轴转速谐波，此时自动停用半谐波证据。
        0 表示禁用守卫（始终按 `ball_half_harmonic` 执行）。必须为非负有限值。
        实测：6205 → 0.178（保持开启）；6203 → 0.003（自动关闭）。
    precheck_band : {"full", None, Band}, default "full"
        Level-0 前置校验用的解调频带：

        - ``"full"``：全带包络（`hp_cutoff` → 包络 → `lp_cutoff_env`），最省；
        - ``None``：关闭前置校验，所有样本都进入 6 频带重型分析；
        - ``(lo, hi)``：单带通 + 包络。前置条件 ``0 < lo < hi < fs/2``。
    precheck_threshold : float, default 0.05
        Level-0 闸值。``max(外圈, 内圈, 滚珠)`` 分低于该值时跳过重型分析。

        0.05 而非旧版的 0.07，依据见 `docs/滚珠专项.md`：闸值 0.07 会误杀
        12k 风扇端 `288.mat`（闸值分 0.0533，真实类别 rolling_element），
        该样本经全 6 带分析可得滚珠分 0.407、判对；降到 0.05 后本数据集
        滚珠召回 9/12 → 10/12，且 4 个正常样本仍全部判 normal（误报 0/4）。
        代价：闸值分落在 [0.05, 0.07) 的样本（实测仅 1 个正常样本 0.0554）
        会多走一次 6 带分析，算力约 4.6×。若现场噪声水平更高、需压算力，
        可显式调回 0.07（会重新引入 288 这类误杀）。
    rotor_threshold : float, default 0.60
        转子类（不平衡/不对中/松动）报警阈值。
    bearing_thresholds : Mapping[str, float], default DEFAULT_BEARING_THRESHOLDS
        三类轴承故障的逐类报警阈值。`detect()` 的 `fault_result` 与 CLI 的
        预测归类**共用这一套**，避免「文本结论」与「指标判定」不一致。
    """

    fs: float
    hp_cutoff: float = 800.0
    lp_cutoff_env: float = 1000.0
    harmonic_max_k: int = 3
    peak_min_distance: int = 3
    prom_ratio: float = 0.15
    tol_ratio: float = 0.03
    filter_order: int = 4
    resonance_bands: Sequence[Band] | None = None
    resonance_top_k: int = 2
    band_aggregation: BandAggregation = "max_high"
    band_min_high_hz: float | None = None
    ball_scoring: BallScoring = "balanced"
    ball_half_harmonic: bool = True
    half_harmonic_guard_ratio: float = 0.15
    precheck_band: Band | str | None = "full"
    precheck_threshold: float = 0.05
    rotor_threshold: float = DEFAULT_ROTOR_THRESHOLD
    bearing_thresholds: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_BEARING_THRESHOLDS)
    )

    # ------------------------------------------------------------------ 派生量
    @property
    def nyquist(self) -> float:
        """Nyquist 频率（Hz）。"""
        return self.fs / 2.0

    @property
    def effective_band_min_high_hz(self) -> float:
        """`band_min_high_hz` 的最终取值（None 时按 ``0.1 × fs`` 自适应）。"""
        if self.band_min_high_hz is None:
            return 0.1 * self.fs
        return float(self.band_min_high_hz)

    @property
    def precheck_band_spec(self) -> Band | str | None:
        """归一化后的前置校验频带：``None`` / ``"full"`` / ``(lo, hi)``。"""
        spec = self.precheck_band
        if spec is None or spec == "full":
            return spec
        return (float(spec[0]), float(spec[1]))  # type: ignore[index]

    # ------------------------------------------------------------------ 校验
    def __post_init__(self) -> None:
        """逐项校验参数，非法即抛 ValueError（与旧实现保持同一套判据）。"""
        if not np.isfinite(self.fs) or self.fs <= 0:
            raise ValueError("fs 必须是有限的正数")
        nyquist = self.fs / 2.0

        if not (np.isfinite(self.hp_cutoff) and 0 < self.hp_cutoff < nyquist):
            raise ValueError("hp_cutoff 必须位于 0 与 fs/2 之间")
        if not (np.isfinite(self.lp_cutoff_env) and 0 < self.lp_cutoff_env < nyquist):
            raise ValueError("lp_cutoff_env 必须位于 0 与 fs/2 之间")
        if not np.isfinite(self.half_harmonic_guard_ratio) or self.half_harmonic_guard_ratio < 0:
            raise ValueError("half_harmonic_guard_ratio 必须是非负有限值（0 表示禁用自动守卫）")
        if not np.isfinite(self.precheck_threshold) or self.precheck_threshold < 0:
            raise ValueError("precheck_threshold 必须是非负有限值")
        if not np.isfinite(self.rotor_threshold) or not (0 <= self.rotor_threshold <= 1):
            raise ValueError("rotor_threshold 必须在 [0, 1] 范围内")
        if self.band_aggregation not in ("median_topk", "max_all", "max_high"):
            raise ValueError("band_aggregation 必须是 'median_topk' / 'max_all' / 'max_high'")
        if self.ball_scoring not in ("balanced", "legacy"):
            raise ValueError("ball_scoring 必须是 'balanced' 或 'legacy'")
        if self.band_min_high_hz is not None:
            if not np.isfinite(self.band_min_high_hz) or self.band_min_high_hz <= 0:
                raise ValueError("band_min_high_hz 必须是有限正数（None 表示按 0.1×fs 自适应）")
        if self.resonance_top_k < 1:
            raise ValueError("resonance_top_k 必须 >= 1")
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

        spec = self.precheck_band_spec
        if isinstance(spec, tuple):
            lo, hi = spec
            if not (np.isfinite(lo) and np.isfinite(hi) and 0 < lo < hi < nyquist):
                raise ValueError("precheck_band 必须满足 0 < lo < hi < fs/2")

        if self.resonance_bands is not None:
            for band in self.resonance_bands:
                if len(band) != 2:
                    raise ValueError("resonance_bands 每项必须是 (lo, hi) 二元组")

        missing = set(("outer_race", "inner_race", "rolling_element")) - set(self.bearing_thresholds)
        if missing:
            raise ValueError(f"bearing_thresholds 缺少类别：{sorted(missing)}")
        for name, value in self.bearing_thresholds.items():
            if not np.isfinite(value) or not (0 <= value <= 1):
                raise ValueError(f"bearing_thresholds['{name}'] 必须在 [0, 1] 范围内")
