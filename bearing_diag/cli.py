"""命令行入口：``python -m bearing_diag`` / ``bearing-diag``。

子命令
------
``validate``  批量评估数据集目录，输出 CSV + 混淆矩阵 + 逐类召回。
``diagnose``  对单个 MAT 文件出详细诊断报告（分数、频带明细、结论）。
``selftest``  用合成冲击信号做一次冒烟自检（不涉及真实数据）。

示例
----
::

    python -m bearing_diag validate --root "48k Drive End Bearking Fault Data" --out results_48k.csv
    python -m bearing_diag validate --root "12k Fan End Bearking Fault Data" ^
        --fs 12000 --sensor fe --bearing fe --out results_12k_fe.csv
    python -m bearing_diag diagnose --mat "Normal Baseline Data/0HP_1797/normal/97.mat"
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .characteristics import BEARING_REGISTRY, BearingGeometry, characteristic_frequencies
from .config import DEFAULT_BEARING_THRESHOLDS, DetectorConfig
from .dataset import (
    BEARING_CLASSES,
    evaluate_dataset,
    format_confusion,
    load_cwru_sample,
    summarize,
    write_csv,
)
from .detector import VibrationFaultDetector


# ---------------------------------------------------------------- 参数解析辅助
def _add_config_arguments(parser: argparse.ArgumentParser) -> None:
    """注册两端共用的检测参数，保证 validate / diagnose 的口径一致。"""
    parser.add_argument("--fs", type=float, default=48000.0, help="采样率（Hz），默认 48000")
    parser.add_argument(
        "--band-aggregation",
        choices=["median_topk", "max_all", "max_high"],
        default="max_high",
        help="频带聚合口径（默认 max_high）",
    )
    parser.add_argument(
        "--band-min-high-hz",
        type=float,
        default=None,
        help="max_high 的低频排除线（Hz）。默认 None = 0.1×fs（48k→4800、12k→1200）",
    )
    parser.add_argument(
        "--ball-scoring",
        choices=["balanced", "legacy"],
        default="balanced",
        help="滚珠评分公式（默认 balanced）",
    )
    parser.add_argument(
        "--no-ball-half-harmonic",
        dest="ball_half_harmonic",
        action="store_false",
        default=True,
        help="关闭 BSF/2 半谐波容忍（默认开启，由几何守卫自动决定是否实际生效）",
    )
    parser.add_argument("--tol-ratio", type=float, default=0.03, help="匹配容差比例（默认 0.03）")
    parser.add_argument("--harmonic-max-k", type=int, default=3, help="谐波匹配阶数（默认 3）")
    parser.add_argument(
        "--precheck-band",
        default="full",
        help="前置校验频带：'full'（默认）或 'lo,hi'（Hz）；配合 --no-precheck 关闭",
    )
    parser.add_argument(
        "--precheck-threshold",
        type=float,
        default=0.05,
        help="前置校验闸值（默认 0.05；调回 0.07 会误杀弱滚珠故障，见 docs/滚珠专项.md）",
    )
    parser.add_argument("--no-precheck", dest="precheck", action="store_false", default=True,
                        help="关闭 Level-0 前置校验")
    parser.add_argument("--rotor-threshold", type=float, default=0.60, help="转子报警阈值（默认 0.60）")


def _add_threshold_arguments(parser: argparse.ArgumentParser) -> None:
    """注册逐类阈值覆盖参数。"""
    parser.add_argument("--bearing-threshold", type=float, default=None,
                        help="统一覆盖三类轴承阈值（先应用它，再用 --threshold-outer/inner/rolling 逐类覆盖）")
    parser.add_argument("--threshold-outer", type=float, default=None, help="外圈阈值")
    parser.add_argument("--threshold-inner", type=float, default=None, help="内圈阈值")
    parser.add_argument("--threshold-rolling", type=float, default=None, help="滚珠阈值")


def _parse_precheck_band(value: str) -> tuple[float, float] | str | None:
    """把 ``'full'`` / ``'lo,hi'`` 解析成配置要求的形态。"""
    text = (value or "full").strip().lower()
    if text in ("full", "auto"):
        return "full"
    if "," in text:
        try:
            lo, hi = (float(x) for x in text.split(",", 1))
        except (ValueError, TypeError) as exc:
            raise SystemExit("--precheck-band 应为 'full' 或 'lo,hi'（如 '6000,22800'）") from exc
        return (lo, hi)
    raise SystemExit("--precheck-band 应为 'full' 或 'lo,hi'（如 '6000,22800'）")


def _build_config(args: argparse.Namespace) -> DetectorConfig:
    """由命令行参数构造并校验配置。"""
    thresholds = dict(DEFAULT_BEARING_THRESHOLDS)
    if args.bearing_threshold is not None:
        thresholds = {cls: float(args.bearing_threshold) for cls in BEARING_CLASSES}
    for cls, value in (
        ("outer_race", args.threshold_outer),
        ("inner_race", args.threshold_inner),
        ("rolling_element", args.threshold_rolling),
    ):
        if value is not None:
            thresholds[cls] = float(value)

    return DetectorConfig(
        fs=args.fs,
        tol_ratio=args.tol_ratio,
        harmonic_max_k=args.harmonic_max_k,
        band_aggregation=args.band_aggregation,
        band_min_high_hz=args.band_min_high_hz,
        ball_scoring=args.ball_scoring,
        ball_half_harmonic=args.ball_half_harmonic,
        precheck_band=(_parse_precheck_band(args.precheck_band) if args.precheck else None),
        precheck_threshold=args.precheck_threshold,
        rotor_threshold=args.rotor_threshold,
        bearing_thresholds=thresholds,
    )


def _geometry_from_name(name: str) -> BearingGeometry:
    """``de`` → 6205（驱动端），``fe`` → 6203（风扇端）。"""
    try:
        return BEARING_REGISTRY[name]
    except KeyError as exc:
        raise SystemExit(f"未知轴承代号：{name}（可选 de / fe）") from exc


# ---------------------------------------------------------------- 子命令
def cmd_validate(args: argparse.Namespace) -> int:
    """批量评估：遍历目录 → 逐样本检测 → 写 CSV + 打印指标。"""
    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"数据根目录不存在：{root}")

    config = _build_config(args)
    detector = VibrationFaultDetector(config)
    geometry = _geometry_from_name(args.bearing)
    channel = args.sensor.upper()

    rows = evaluate_dataset(
        root,
        detector,
        geometry,
        channel=channel,
        thresholds=config.bearing_thresholds,
        max_files=args.max_files,
    )
    if not rows:
        raise SystemExit("没有找到 MAT 文件")

    out = write_csv(rows, args.out)
    summary = summarize(rows, total_files=len(rows))

    print(f"\n结果已写入：{out.resolve()}")
    print(f"采样率 {config.fs:.0f} Hz；通道 {channel}_time；轴承 {args.bearing}")
    print(f"聚合口径 {config.band_aggregation}；低频排除线 {config.effective_band_min_high_hz:.0f} Hz；"
          f"半谐波 {'开' if config.ball_half_harmonic else '关'}")
    print(f"阈值：外 {config.bearing_thresholds['outer_race']:.3f} / "
          f"内 {config.bearing_thresholds['inner_race']:.3f} / "
          f"滚 {config.bearing_thresholds['rolling_element']:.3f}")
    print(f"MAT 文件总数：{summary.total_files}；成功分析："
          f"{sum(r.prediction not in {'error', 'unknown'} for r in rows)}；"
          f"已知标签可评估：{summary.evaluated}")
    if summary.evaluated:
        print(f"轴承故障单标签准确率（仅已识别标签目录）：{summary.accuracy:.3%}")
        print()
        print(format_confusion(summary))
    print("注意：同一工况/同一采集记录的相邻切片不能随机拆到训练和测试两边；"
          "本命令只做评估，不拟合阈值。")
    return 0


def cmd_diagnose(args: argparse.Namespace) -> int:
    """单样本诊断：打印分数、频带明细与结论。"""
    path = Path(args.mat)
    if not path.is_file():
        raise SystemExit(f"文件不存在：{path}")

    config = _build_config(args)
    detector = VibrationFaultDetector(config)
    sample = load_cwru_sample(path, channel=args.sensor.upper())
    freqs = characteristic_frequencies(_geometry_from_name(args.bearing), sample.rpm)
    result = detector.detect(sample.wave, freqs)

    half_on = detector.half_harmonic_enabled(freqs)

    print(f"文件：{path}")
    print(f"信号：{sample.signal_key}，{sample.wave.size} 点（{sample.wave.size / config.fs:.3f} s），"
          f"转速 {sample.rpm:.0f} rpm（{sample.rpm_source}）")
    print(f"特征频率(Hz)：fr={freqs.fr:.3f} BPFO={freqs.bpfo:.3f} BPFI={freqs.bpfi:.3f} "
          f"BSF={freqs.bsf:.3f} FTF={freqs.ftf:.3f}")
    print(f"半谐波：{'启用' if half_on else '停用'}（守卫值 {freqs.bsf_half_guard_value():.4f}）"
          f"；匹配容差 {result.tol:.3f} Hz（df={result.frequency_resolution:.4f} Hz）")

    print("\n分数：")
    for name, value in result.scores.items():
        print(f"  {name:16s} {value:.4f}")

    print(f"\nLevel-0 前置校验：{'启用' if result.precheck.enabled else '关闭'}"
          f"（max={result.precheck.max_score:.4f}，闸值 {result.precheck.threshold:.3f}，"
          f"{'放行' if result.precheck.passed else '拦截'}）")

    if result.resonance_bands:
        print("\n频带明细（按峭度降序）：")
        print("  频带(Hz)            峭度   参与聚合  外圈    内圈    滚珠")
        for band in result.resonance_bands:
            lo, hi = band.band_hz
            print(f"  {lo:7.0f}-{hi:<7.0f} {band.kurtosis:6.2f}   "
                  f"{'是' if band.selected_for_aggregation else '否':>4}   "
                  f"{band.scores.outer_race:.4f}  {band.scores.inner_race:.4f}  "
                  f"{band.scores.rolling_element:.4f}")

    print(f"\n判定：{result.fault_result}")
    print(f"最高单项分数：{result.max_confidence:.4f}（{result.max_key}）")
    print(f"分数语义：{result.score_semantics}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    """合成信号冒烟自检：验证「有冲击 → 报警」「干净转子信号 → 被闸门拦截」两条基本行为。"""
    fs, rpm = 48000.0, 1480.0
    geometry = BEARING_REGISTRY["de"]
    freqs = characteristic_frequencies(geometry, rpm)
    detector = VibrationFaultDetector(DetectorConfig(fs=fs))

    # ① 注入 BPFI 重复率的冲击调幅信号（高频载波 8 kHz ≈ 6205 常见共振区）
    t = np.arange(int(fs * 2.0)) / fs
    rng = np.random.default_rng(42)
    pulse_phase = (t * freqs.bpfi) % 1.0
    pulse_train = np.exp(-0.5 * ((pulse_phase - 0.15) / 0.04) ** 2)
    fault_wave = 0.02 * np.sin(2 * np.pi * freqs.fr * t)
    fault_wave += (1.0 + 2.0 * pulse_train) * 0.8 * np.sin(2 * np.pi * 8000.0 * t)
    fault_wave += 0.10 * rng.standard_normal(t.size)

    # ② 干净的转子信号（只有 1×/2×/3× 转频，无高频冲击）——应被闸门拦截
    clean_wave = (
        0.5 * np.sin(2 * np.pi * freqs.fr * t)
        + 0.2 * np.sin(2 * np.pi * 2.0 * freqs.fr * t)
        + 0.1 * np.sin(2 * np.pi * 3.0 * freqs.fr * t)
    )

    fault_result = detector.detect(fault_wave, freqs)
    clean_result = detector.detect(clean_wave, freqs)

    min_threshold = min(detector.config.bearing_thresholds.values())
    bearing_detected = max(
        fault_result.scores[cls] for cls in BEARING_CLASSES
    ) >= min_threshold
    clean_blocked = clean_result.precheck_skipped

    print("合成信号自检")
    print(f"  候选带 {len(detector.bands)} 条；半谐波守卫 "
          f"{'启用' if detector.half_harmonic_enabled(freqs) else '停用'}"
          f"（守卫值 {freqs.bsf_half_guard_value():.4f}）")
    print(f"  ① 冲击信号：外 {fault_result.scores['outer_race']:.4f} / "
          f"内 {fault_result.scores['inner_race']:.4f} / "
          f"滚 {fault_result.scores['rolling_element']:.4f} → {fault_result.fault_result}")
    print(f"  ② 干净转子信号：max 分 {clean_result.precheck.max_score:.4f}，闸值 "
          f"{clean_result.precheck.threshold:.3f} → "
          f"{'被闸门拦截（跳过重型分析）' if clean_blocked else '放行'}")
    print(f"  检查项 1「冲击信号能触发报警」：{'通过' if bearing_detected else '未通过'}")
    print(f"  检查项 2「无高频冲击的转子信号被拦截」：{'通过' if clean_blocked else '未通过'}")
    print("  说明：宽带白噪声不是健康样本的可靠代理（实测其闸值分可达 0.39，会被放行），"
          "闸值须按现场数据重标，见 docs/准确率基线.md。")
    return 0 if (bearing_detected and clean_blocked) else 1


# ---------------------------------------------------------------- 入口
def build_parser() -> argparse.ArgumentParser:
    """构建顶层参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="bearing-diag",
        description="滚动轴承振动故障诊断（启发式包络解调法）",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate", help="批量评估数据集目录")
    p_validate.add_argument("--root", required=True, help="数据根目录")
    p_validate.add_argument("--out", default="bearing_validation.csv", help="结果 CSV 路径")
    p_validate.add_argument("--sensor", choices=["de", "fe"], default="de",
                            help="读取通道：de=驱动端 DE_time（默认）；fe=风扇端 FE_time")
    p_validate.add_argument("--bearing", choices=["de", "fe"], default="de",
                            help="轴承几何：de=6205（默认）；fe=6203")
    p_validate.add_argument("--max-files", type=int, default=0, help="只处理前 N 个文件（0=全部）")
    _add_config_arguments(p_validate)
    _add_threshold_arguments(p_validate)
    p_validate.set_defaults(func=cmd_validate)

    p_diagnose = sub.add_parser("diagnose", help="单文件详细诊断")
    p_diagnose.add_argument("--mat", required=True, help="单个 MAT 文件路径")
    p_diagnose.add_argument("--sensor", choices=["de", "fe"], default="de", help="读取通道")
    p_diagnose.add_argument("--bearing", choices=["de", "fe"], default="de", help="轴承几何")
    _add_config_arguments(p_diagnose)
    _add_threshold_arguments(p_diagnose)
    p_diagnose.set_defaults(func=cmd_diagnose)

    p_selftest = sub.add_parser("selftest", help="合成信号冒烟自检")
    p_selftest.set_defaults(func=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI 主函数：解析参数并分派到子命令。"""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
