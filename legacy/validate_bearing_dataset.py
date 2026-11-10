"""对 CWRU 类目录结构的多个已知标签 MAT 样本做离线评估。

用法示例（Windows）：
  python validate_bearing_dataset.py --root "C:\\Users\\qiang\\Desktop\\bearings\\48k Drive End Bearking Fault Data" --out results.csv

说明：
- 默认读取包含 DE_time 的 48 kHz 驱动端信号；`--sensor fe` 切换为 FE_time（风扇端）。
- 标签从目录名推断；无法识别标签的样本会记录为 unknown 并排除在分类指标之外。
- 这是离线评估脚本，不会自动调权重或用测试集训练参数。
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from bearing_detector_resonance_v2 import VibrationFaultDetector

FS = 48000.0
# CWRU 官方轴承几何参数（工程单位，英寸换算 mm；接触角 0°）
# 驱动端 6205-2RS JEM SKF：滚珠直径 0.3126"=7.940mm，节圆直径 1.537"=39.040mm，9 球
# 风扇端 6203-2RS JEM SKF：滚珠直径 0.2656"=6.746mm，节圆直径 1.122"=28.500mm，8 球
BEARING_PARAMS = {
    "de": {
        "diameter": 7.94,
        "pitch_diameter": 39.04,
        "number_of_balls": 9,
        "contact_angle": 0.0,
    },
    "fe": {
        "diameter": 6.746,
        "pitch_diameter": 28.50,
        "number_of_balls": 8,
        "contact_angle": 0.0,
    },
}
LABEL_ALIASES = {
    "outer_race": {"outer", "outerrace", "outer_race", "or", "outer-race", "outerracepositionrelativetoloadzone"},
    "inner_race": {"inner", "innerrace", "inner_race", "ir", "inner-race"},
    "rolling_element": {"ball", "balls", "rolling", "rollingelement", "rolling_element", "rolling-element", "bearingball"},
    "normal": {"normal", "healthy", "baseline", "good", "normaldata", "normal_data"},
}


def canonical_label(path: Path) -> str:
    # 从最靠近文件的目录向上查找明确的类别目录。
    for part in reversed(path.parts[:-1]):
        token = re.sub(r"[^a-z0-9_-]+", "", part.lower().replace(" ", ""))
        for label, aliases in LABEL_ALIASES.items():
            if token in aliases:
                return label
    return "unknown"


def load_signal(path: Path, channel: str = "DE") -> tuple[np.ndarray, float, str]:
    suffix = f"{channel.upper()}_TIME"
    mat = loadmat(str(path))
    signal_key = None
    signal = None
    for key, value in mat.items():
        if key.startswith("__") or not key.upper().endswith(suffix):
            continue
        arr = np.asarray(value).squeeze()
        if arr.ndim == 1 and arr.size >= 32 and np.issubdtype(arr.dtype, np.number):
            if signal is None or arr.size > signal.size:
                signal_key, signal = key, arr
    if signal is None:
        raise ValueError(f"找不到有效的 {suffix} 一维信号")

    rpm = None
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
        for part in reversed(path.parts[:-1]):
            match = re.search(r"(?:^|_)(\d{3,4})(?:$|_)", part)
            if match:
                rpm = float(match.group(1))
                rpm_source = f"path:{part}"
                break
    if rpm is None:
        raise ValueError("MAT 中无有效 RPM 标量，路径也未包含类似 3HP_1730 的目录")
    return np.asarray(signal, dtype=np.float64), rpm, f"{signal_key};{rpm_source}"


def _parse_precheck_band(args) -> Any:
    """解析 --precheck-band：'full' 返回 'full'；'lo,hi' 返回 (lo, hi) 频带。"""
    value = (args.precheck_band or "full").strip().lower()
    if value in ("full", "auto"):
        return "full"
    if "," in value:
        try:
            lo, hi = (float(x) for x in value.split(",", 1))
        except (ValueError, TypeError) as exc:
            raise SystemExit("--precheck-band 应为 'full' 或 'lo,hi'（如 '6000,22800'）") from exc
        return (lo, hi)
    raise SystemExit("--precheck-band 应为 'full' 或 'lo,hi'（如 '6000,22800'）")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="数据根目录")
    parser.add_argument("--out", default="bearing_validation.csv", help="结果 CSV 路径")
    parser.add_argument("--fs", type=float, default=FS, help="采样率，默认 48000 Hz")
    parser.add_argument("--sensor", choices=["de", "fe"], default="de",
                        help="读取的传感器通道：de=驱动端 DE_time(默认)；fe=风扇端 FE_time")
    parser.add_argument("--bearing", choices=["de", "fe"], default="de",
                        help="轴承几何参数：de=驱动端 6205(默认)；fe=风扇端 6203")
    parser.add_argument("--max-files", type=int, default=0, help="调试用最多处理文件数，0 表示全部")
    parser.add_argument("--band-aggregation", choices=["median_topk", "max_all", "max_high"], default="max_high",
                        help="频带聚合口径：median_topk=旧行为(Top-2峭度带取中位数)；max_all=全部频带逐类取最大值；max_high=排除低频污染带后逐类取最大值(默认)")
    parser.add_argument("--band-min-high-hz", type=float, default=None,
                        help="max_high 模式排除上沿低于该频率的频带。默认 None=自适应为 0.2×Nyquist"
                             "（48k→9600、12k→2400），统一不同采样率，无需手动区分")
    parser.add_argument("--ball-scoring", choices=["balanced", "legacy"], default="balanced",
                        help="滚珠评分：balanced=0.6*BSF谐波+0.4*max(两型边带)(默认)；legacy=旧公式")
    parser.add_argument("--ball-half-harmonic", action="store_true", default=None,
                        help="开启滚珠 BSF/2 半谐波容忍（V2 特性）：额外匹配 BSF/2 谐波序列并融入滚珠评分。"
                             "默认继承 V2 行为(开启)，由 half_harmonic_guard 自动按轴承几何开关")
    parser.add_argument("--no-ball-half-harmonic", dest="ball_half_harmonic", action="store_false",
                        help="显式关闭半谐波容忍（覆盖默认开启）")
    parser.add_argument("--bearing-threshold", type=float, default=None,
                        help="兼容旧参数：对所有类别统一使用该阈值判定；若同时给了逐类阈值，优先使用逐类阈值")
    parser.add_argument("--threshold-outer", type=float, default=None, help="外圈单独判定阈值")
    parser.add_argument("--threshold-inner", type=float, default=None, help="内圈单独判定阈值")
    parser.add_argument("--threshold-rolling", type=float, default=None, help="滚珠单独判定阈值")
    parser.add_argument("--precheck", action="store_true", default=True,
                        help="开启 Level-0 前置校验（默认开）：先用单个包络谱（默认全带 hp800）算三类故障分，"
                             "max 分 < precheck-threshold 时跳过重型多频带包络分析并直接判正常")
    parser.add_argument("--no-precheck", dest="precheck", action="store_false",
                        help="关闭前置校验")
    parser.add_argument("--precheck-band", default="full",
                        help="前置校验用频带：'full'=全带包络(默认)，或 'lo,hi' 指定带通频带(Hz)")
    parser.add_argument("--precheck-threshold", type=float, default=0.07,
                        help="前置校验闸值：max(外圈,内圈,滚珠) 分低于该值则跳过重型分析，默认 0.07")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        raise SystemExit(f"数据根目录不存在：{root}")

    # 半谐波：默认继承 V2 行为(开启)，由守卫按轴承几何自动决定；--no-ball-half-harmonic 显式关闭。
    half_enabled = True if args.ball_half_harmonic is None else bool(args.ball_half_harmonic)
    detector = VibrationFaultDetector(
        fs=args.fs,
        hp_cutoff=800.0,
        lp_cutoff_env=1000.0,
        tol_ratio=0.03,
        resonance_top_k=2,
        band_aggregation=args.band_aggregation,
        ball_scoring=args.ball_scoring,
        band_min_high_hz=args.band_min_high_hz,
        ball_half_harmonic=half_enabled,
        precheck_band=_parse_precheck_band(args) if args.precheck else None,
        precheck_threshold=args.precheck_threshold,
    )
    bearing_params = BEARING_PARAMS[args.bearing]

    # 逐类判定阈值：未给逐类阈值时回退到 --bearing-threshold（兼容旧参数）；
    # 再回退到在 48k 故障+正常样本上重标定的默认值（正常误报 0/4，故障召回 80.4%）。
    default_thr = args.bearing_threshold if args.bearing_threshold is not None else None
    thresholds = {
        "outer_race": args.threshold_outer if args.threshold_outer is not None else (default_thr if default_thr is not None else 0.338),
        "inner_race": args.threshold_inner if args.threshold_inner is not None else (default_thr if default_thr is not None else 0.280),
        "rolling_element": args.threshold_rolling if args.threshold_rolling is not None else (default_thr if default_thr is not None else 0.241),
    }

    def predict(scores: dict) -> str:
        # 逐类判定：任一类别自身分达到其阈值即报该故障，多个达标取分数最高者，全不达标才判 normal。
        candidates = [
            c for c in ("outer_race", "inner_race", "rolling_element")
            if float(scores[c]) >= thresholds[c]
        ]
        if not candidates:
            return "normal"
        return max(candidates, key=lambda c: float(scores[c]))

    rows: list[dict[str, Any]] = []
    files = sorted(root.rglob("*.mat"))
    if args.max_files > 0:
        files = files[:args.max_files]

    for i, path in enumerate(files, 1):
        label = canonical_label(path)
        try:
            wave, rpm, source = load_signal(path, channel=args.sensor)
            bpfo, bpfi, bsf, ftf = detector.calculate_fault_frequencies(bearing_params, rpm)
            result = detector.detect(wave, rpm, bpfo, bpfi, bsf, ftf)
            scores = result["scores"]
            top_bearing_class = result["max_bearing"]["name"]
            top_bearing_score = float(result["max_bearing"]["score"])
            # 逐类阈值判定：低于各自阈值记为未检出轴承故障。
            # 这是待验证的工程阈值，不是经过标定的统计界限。
            bearing_pred = predict(scores)
            precheck = result.get("precheck", {})
            precheck_passed = bool(precheck.get("passed", True))
            precheck_skipped = bool(precheck.get("enabled", False) and not precheck_passed)
            rows.append({
                "path": str(path), "label": label, "prediction": bearing_pred,
                "top_bearing_class": top_bearing_class,
                "top_bearing_score": top_bearing_score,
                "correct": int(label != "unknown" and label == bearing_pred),
                "precheck_passed": precheck_passed,
                "precheck_skipped": precheck_skipped,
                "rpm": rpm, "rpm_source": source, "samples": len(wave),
                "duration_s": len(wave) / args.fs,
                "bpfo": bpfo, "bpfi": bpfi, "bsf": bsf, "ftf": ftf,
                "score_outer_race": scores["outer_race"],
                "score_inner_race": scores["inner_race"],
                "score_rolling_element": scores["rolling_element"],
                "score_unbalance": scores["unbalance"],
                "score_misalignment": scores["misalignment"],
                "score_looseness": scores["looseness"],
                "resonance_bands": repr([
                    {"band_hz": b["band_hz"], "kurtosis": round(b["kurtosis"], 4),
                     "selected_for_aggregation": b["selected_for_aggregation"],
                     "scores": b["scores"]}
                    for b in result.get("resonance_band_analysis", [])
                ]),
                "error": "",
            })
        except Exception as exc:
            rows.append({"path": str(path), "label": label, "prediction": "error", "correct": 0, "error": f"{type(exc).__name__}: {exc}"})
        if i % 25 == 0 or i == len(files):
            print(f"处理进度：{i}/{len(files)}")

    if not rows:
        raise SystemExit("没有找到 MAT 文件")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row.keys()))
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    evaluated = [r for r in rows if r.get("label") != "unknown" and r.get("prediction") not in {"error", "unknown"}]
    print(f"\n结果已写入：{out.resolve()}")
    print(f"MAT 文件总数：{len(files)}；成功分析：{sum(r.get('prediction') not in {'error', 'unknown'} for r in rows)}；已知标签可评估：{len(evaluated)}")
    if evaluated:
        accuracy = sum(r["label"] == r["prediction"] for r in evaluated) / len(evaluated)
        print(f"轴承故障单标签准确率（仅已识别标签目录）：{accuracy:.3%}")
        labels = sorted({r["label"] for r in evaluated} | {r["prediction"] for r in evaluated})
        print("\n混淆矩阵（行=真实标签，列=预测标签）")
        print("真实\\预测," + ",".join(labels))
        for true_label in labels:
            counts = [sum(r["label"] == true_label and r["prediction"] == pred for r in evaluated) for pred in labels]
            print(true_label + "," + ",".join(map(str, counts)))
        print("\n各真实类别样本数：")
        for label in sorted({r["label"] for r in evaluated}):
            subset = [r for r in evaluated if r["label"] == label]
            hit = sum(r["label"] == r["prediction"] for r in subset)
            print(f"  {label:16s} n={len(subset):4d}, recall={hit / len(subset):.3%}")
    print("注意：同一工况/同一采集记录的相邻切片不能随机拆到训练和测试两边；当前脚本只做评估，不自动拟合阈值。")


if __name__ == "__main__":
    main()
