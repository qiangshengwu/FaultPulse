"""轴承几何参数与故障特征频率（轴承运动学）。

物理背景
--------
轴承的四个特征频率都由「滚动体相对内/外圈的通过次数」推导，只依赖四个几何量
（滚动体直径 d、节圆直径 D、滚动体数量 n、接触角 α）和轴转速 fr：

    r    = (d / D) · cos α                        # 直径比（投影到径向）
    BPFO = n/2 · fr · (1 − r)                     # 外圈通过频率
    BPFI = n/2 · fr · (1 + r)                     # 内圈通过频率
    BSF  = D/(2d) · fr · (1 − r²)                 # 滚动体自转频率
    FTF  = 1/2 · fr · (1 − r)                     # 保持架频率

工程注意
--------
- 实际频谱常出现轻微滑移（1~2%），所以匹配必须用容差（`tol_ratio`）而不是精确等号。
- 部分文献把「滚动体故障冲击频率」定义为 2×BSF（缺陷同时撞击内、外圈各一次）。
  本包采用自转频率 BSF 的定义；BSF/2 半谐波开关用于覆盖「交替撞击导致重复率减半」
  的现象（见 `docs/算法说明.md`）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BearingGeometry:
    """轴承几何参数（单位：mm / 度）。

    Parameters
    ----------
    diameter : float
        滚动体直径 d（mm）。必须满足 ``0 < d < pitch_diameter``。
    pitch_diameter : float
        节圆直径 D（mm）。
    number_of_balls : int
        滚动体数量 n，必须为正整数。
    contact_angle : float, default 0.0
        接触角 α（度）。深沟球轴承通常取 0，角接触轴承需按实际角度填写。
    """

    diameter: float
    pitch_diameter: float
    number_of_balls: int
    contact_angle: float = 0.0

    @classmethod
    def from_mapping(cls, params: dict) -> "BearingGeometry":
        """从旧版字典（键名 ``diameter``/``pitch_diameter``/``number_of_balls``/
        ``contact_angle``）构造，兼容既有调用方。
        """
        try:
            return cls(
                diameter=float(params["diameter"]),
                pitch_diameter=float(params["pitch_diameter"]),
                number_of_balls=int(params["number_of_balls"]),
                contact_angle=float(params.get("contact_angle", 0.0)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("轴承参数缺失或不是有效数值") from exc

    def to_mapping(self) -> dict[str, float]:
        """导出为旧版字典形式（便于写日志/CSV）。"""
        return {
            "diameter": self.diameter,
            "pitch_diameter": self.pitch_diameter,
            "number_of_balls": float(self.number_of_balls),
            "contact_angle": self.contact_angle,
        }

    def __post_init__(self) -> None:
        if not all(np.isfinite(v) for v in (self.diameter, self.pitch_diameter, self.contact_angle)):
            raise ValueError("轴承几何参数必须是有限数值")
        if self.diameter <= 0 or self.pitch_diameter <= 0 or self.diameter >= self.pitch_diameter:
            raise ValueError("轴承几何参数必须满足 0 < diameter < pitch_diameter")
        if not isinstance(self.number_of_balls, int) or self.number_of_balls < 1:
            raise ValueError("number_of_balls 必须是正整数")


#: CWRU 数据集使用的两个轴承（官方标注，SKF）。
#: 驱动端 6205-2RS JEM：d=0.3126"=7.940 mm，D=1.537"=39.040 mm，n=9，α=0
#: 风扇端 6203-2RS JEM：d=0.2656"=6.746 mm，D=1.122"=28.500 mm，n=8，α=0
CWRU_DRIVE_END_6205 = BearingGeometry(7.94, 39.04, 9, 0.0)
CWRU_FAN_END_6203 = BearingGeometry(6.746, 28.50, 8, 0.0)

#: 按 --bearing 名称索引，CLI 与数据加载共用。
BEARING_REGISTRY: dict[str, BearingGeometry] = {
    "de": CWRU_DRIVE_END_6205,
    "fe": CWRU_FAN_END_6203,
}


@dataclass(frozen=True)
class BearingFrequencies:
    """某一转速下的四个特征频率（Hz）及其相对转频的倍数。

    `fr` 为轴转频（Hz）。`*_ratio` 为对应频率与 fr 的比值，用于快速判断
    某些频率是否互相重合（例如 BSF/2 是否贴住转频）。
    """

    fr: float
    bpfo: float
    bpfi: float
    bsf: float
    ftf: float

    @property
    def bpfo_ratio(self) -> float:
        return self.bpfo / self.fr

    @property
    def bpfi_ratio(self) -> float:
        return self.bpfi / self.fr

    @property
    def bsf_ratio(self) -> float:
        return self.bsf / self.fr

    @property
    def ftf_ratio(self) -> float:
        return self.ftf / self.fr

    def bsf_half_guard_value(self) -> float:
        """半谐波守卫判据 ``|BSF/2 − fr| / fr``，越小说明 BSF/2 越贴近转频。"""
        return abs(self.bsf / 2.0 - self.fr) / self.fr

    def as_tuple(self) -> tuple[float, float, float, float]:
        """返回 ``(BPFO, BPFI, BSF, FTF)``，兼容旧版解包写法。"""
        return (self.bpfo, self.bpfi, self.bsf, self.ftf)


def characteristic_frequencies(geometry: BearingGeometry, rpm: float) -> BearingFrequencies:
    """计算四个轴承故障特征频率。

    Parameters
    ----------
    geometry : BearingGeometry
        轴承几何参数。
    rpm : float
        轴转速（转/分），必须为正数；``fr = rpm / 60``。

    Returns
    -------
    BearingFrequencies
        含 ``fr / bpfo / bpfi / bsf / ftf`` 的只读结果对象。

    Raises
    ------
    ValueError
        几何参数非法或转速非正时抛出。
    """
    if not np.isfinite(rpm) or rpm <= 0:
        raise ValueError("rpm 必须是正数")

    fr = float(rpm) / 60.0
    ratio = (geometry.diameter / geometry.pitch_diameter) * np.cos(np.deg2rad(geometry.contact_angle))
    # 数值兜底：cos α 极端时 1 − r² 可能因浮点误差变负。
    term = max(0.0, float(1.0 - ratio**2))

    n = float(geometry.number_of_balls)
    bpfo = (n / 2.0) * fr * (1.0 - ratio)
    bpfi = (n / 2.0) * fr * (1.0 + ratio)
    bsf = (geometry.pitch_diameter / (2.0 * geometry.diameter)) * fr * term
    ftf = 0.5 * fr * (1.0 - ratio)

    return BearingFrequencies(
        fr=fr,
        bpfo=float(bpfo),
        bpfi=float(bpfi),
        bsf=float(bsf),
        ftf=float(ftf),
    )


def calculate_fault_frequencies(
    bearing_params: dict,
    rpm: float,
) -> tuple[float, float, float, float]:
    """旧版兼容接口：``dict + rpm`` → ``(BPFO, BPFI, BSF, FTF)``。

    新代码请优先使用 :func:`characteristic_frequencies`，它返回带类型的
    :class:`BearingFrequencies`，可直接取 ``bsf_half_guard_value()`` 等派生量。
    """
    return characteristic_frequencies(BearingGeometry.from_mapping(bearing_params), rpm).as_tuple()
