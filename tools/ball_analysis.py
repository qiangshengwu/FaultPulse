"""滚珠类可分离性分析工具（`docs/滚珠专项.md` 第 2 节的证据生成器）。

用法
----
    python tools/ball_analysis.py --section peaks     # 峰位核查（2.1）
    python tools/ball_analysis.py --section overlap   # 特征重叠表（2.2）
    python tools/ball_analysis.py --section rules     # 判别规则穷举（2.3）
    python tools/ball_analysis.py --section stability # 时间稳定性（2.4）
    python tools/ball_analysis.py --section all

设计说明
--------
* 统一关闭 Level-0 门控（`precheck_band=None`），让所有样本都跑满 6 条带，保证可比；
* 聚合口径与生产实现一致：**逐带先组合，再跨带取 max**；
* 只用生产配置的阈值做判定，不改任何评分公式；
* 四个数据集共 160 个样本，`overlap` / `rules` 全量跑约 5~6 分钟。

输出为纯文本表格，可直接粘贴进文档。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bearing_diag.characteristics import BEARING_REGISTRY, characteristic_frequencies
from bearing_diag.config import DetectorConfig
from bearing_diag.dataset import iter_mat_files, label_from_path, load_cwru_sample
from bearing_diag.detector import VibrationFaultDetector
from bearing_diag.scoring import match_harmonic_series, match_sideband

#: (输出标签, 数据目录, 采样率, 通道, 轴承代号)
SETS = (
    ("48k", "48k Drive End Bearking Fault Data", 48000.0, "DE", "de"),
    ("12k_de", "12k Drive End Bearking Fault Data", 12000.0, "DE", "de"),
    ("12k_fe", "12k Fan End Bearking Fault Data", 12000.0, "FE", "fe"),
    ("normal", "Normal Baseline Data", 48000.0, "DE", "de"),
)
THRESHOLDS = {"outer_race": 0.338, "inner_race": 0.280, "rolling_element": 0.241}


def band_features(peaks, freqs, tol: float, half_on: bool, kurt: float) -> dict:
    """单条带上的全部子项分（与生产评分器的口径一致）。"""
    def h(target: float) -> float:
        return match_harmonic_series(peaks, target, tol, 3, 0.15).score

    def s(center: float, step: float) -> float:
        return match_sideband(peaks, center, step, tol, 0.15).score

    bsf = freqs.bsf
    return {
        "h_bsf": h(bsf),
        "h_bsf_half": h(bsf / 2.0) if half_on else 0.0,
        "h_2bsf": h(2.0 * bsf),
        "s_bsf_ftf": s(bsf, freqs.ftf),
        "s_bsf_fr": s(bsf, freqs.fr),
        "h_bpfo": h(freqs.bpfo),
        "h_bpfi": h(freqs.bpfi),
        "s_bpfi_fr": s(freqs.bpfi, freqs.fr),
    }


def collect():
    """跑满 160 个样本，返回逐样本记录（禁用门控）。"""
    records = []
    for tag, folder, fs, channel, bearing in SETS:
        data_dir = ROOT / folder
        if not data_dir.is_dir():
            print(f"[跳过] 缺少数据目录 {data_dir}", file=sys.stderr)
            continue
        detector = VibrationFaultDetector(DetectorConfig(fs=fs, precheck_band=None))
        geometry = BEARING_REGISTRY[bearing]
        for path in iter_mat_files(data_dir):
            sample = load_cwru_sample(path, channel=channel)
            freqs = characteristic_frequencies(geometry, sample.rpm)
            result = detector.detect(sample.wave, freqs)
            half_on = detector.half_harmonic_enabled(freqs)
            bands = [band_features(b.peaks_env, freqs, result.tol, half_on, b.kurtosis)
                     for b in result.resonance_bands]

            # 自检：按现实现口径复算三类总分，必须与 detect() 完全一致
            ball_now = max(
                0.6 * (max(b["h_bsf"], b["h_bsf_half"]) if half_on else b["h_bsf"])
                + 0.4 * max(b["s_bsf_ftf"], b["s_bsf_fr"])
                for b in bands
            )
            inner_now = max((b["h_bpfi"] + b["s_bpfi_fr"]) / 2.0 for b in bands)
            outer_now = max(b["h_bpfo"] for b in bands)
            assert abs(ball_now - result.scores["rolling_element"]) < 1e-9, path
            assert abs(inner_now - result.scores["inner_race"]) < 1e-9, path
            assert abs(outer_now - result.scores["outer_race"]) < 1e-9, path

            records.append({
                "set": tag, "path": path, "name": path.name,
                "label": label_from_path(path), "bands": bands,
                "ball": ball_now, "outer": outer_now, "inner": inner_now,
            })
            print(f"  {tag} {path.name}", flush=True)
    return records


def predict(rec) -> str:
    """无门控口径的三类判定（argmax over 过阈类别，全部不过阈 → normal）。"""
    values = {"outer_race": rec["outer"], "inner_race": rec["inner"],
              "rolling_element": rec["ball"]}
    hits = {k: v for k, v in values.items() if v >= THRESHOLDS[k]}
    return max(hits, key=lambda k: hits[k]) if hits else "normal"


# ---------------------------------------------------------------- 各节
def section_peaks() -> None:
    """逐带打印峰位（fr 为单位）与 BPFO/BSF/BPFI 目标处的相对幅值。"""
    from bearing_diag.bands import build_default_bands
    from bearing_diag.features import (amplitude_near, amplitude_spectrum, bandpass_filter,
                                       envelope_demodulate, find_spectrum_peaks)

    samples = (("119.mat", "12k_de"), ("118.mat", "12k_de"),
               ("3005.mat", "12k_de"), ("130.mat", "12k_de"))
    folders = {tag: (folder, fs, channel, bearing) for tag, folder, fs, channel, bearing in SETS}

    for name, tag in samples:
        folder, fs, channel, bearing = folders[tag]
        hits = list((ROOT / folder).glob(f"**/{name}"))
        if not hits:
            print(f"[跳过] 找不到 {name}")
            continue
        sample = load_cwru_sample(hits[0], channel=channel)
        cfg = DetectorConfig(fs=fs)
        freqs = characteristic_frequencies(BEARING_REGISTRY[bearing], sample.rpm)
        print(f"\n{name}  标签={label_from_path(hits[0])}  fr={freqs.fr:.3f} Hz  "
              f"BPFO={freqs.bpfo / freqs.fr:.3f}fr BSF={freqs.bsf / freqs.fr:.3f}fr "
              f"BPFI={freqs.bpfi / freqs.fr:.3f}fr  容差={0.03 * freqs.fr:.2f} Hz")
        for lo, hi in build_default_bands(fs):
            env = envelope_demodulate(cfg, bandpass_filter(cfg, sample.wave, lo, hi))
            freq, amp = amplitude_spectrum(cfg, env)
            peaks = find_spectrum_peaks(cfg, freq, amp)
            amp_max = max((p.amp for p in peaks), default=0.0) or 1.0
            tight = 0.02 * freqs.fr

            def rel(target: float) -> float:
                return amplitude_near(freq, amp, target, tight) / amp_max

            top = sorted(peaks, key=lambda p: p.amp, reverse=True)[:6]
            print(f"  ({lo:.0f},{hi:.0f})  BPFO1={rel(freqs.bpfo):.3f} BPFO2={rel(2 * freqs.bpfo):.3f} "
                  f"BSF1={rel(freqs.bsf):.3f} BSF3={rel(3 * freqs.bsf):.3f} BPFI1={rel(freqs.bpfi):.3f}")
            print("     最强峰: " + "  ".join(
                f"{p.freq / freqs.fr:.3f}({p.amp / amp_max:.2f})" for p in top))


def section_overlap(records) -> None:
    """滚珠 vs 外圈的特征分布 + 关键同构样本对照。"""
    def summarize(rec) -> dict:
        bands = rec["bands"]
        out = {k: max(b[k] for b in bands) for k in
               ("h_bpfo", "h_bpfi", "h_bsf", "h_bsf_half", "s_bsf_ftf", "s_bsf_fr")}
        out["n_bpfo"] = sum(1 for b in bands if b["h_bpfo"] > 0.5)
        out["ratio"] = rec["ball"] / rec["outer"] if rec["outer"] > 1e-9 else 99.0
        out["ball"], out["outer"], out["inner"] = rec["ball"], rec["outer"], rec["inner"]
        return out

    print("\n特征分布（跨带最大值）")
    for group in ("rolling_element", "outer_race"):
        for tag, *_ in SETS:
            subset = [summarize(r) for r in records
                      if r["label"] == group and r["set"] == tag]
            if not subset:
                continue
            print(f"\n[{tag} / {group}] n={len(subset)}")
            for key in ("ball", "outer", "h_bpfo", "n_bpfo", "h_bpfi", "h_bsf_half", "ratio"):
                vals = np.array([s[key] for s in subset], dtype=float)
                print(f"  {key:>11}: min={vals.min():.3f} p50={np.median(vals):.3f} max={vals.max():.3f}")

    print("\n关键对照（标签相反、特征同构）")
    for name in ("121.mat", "199.mat", "118.mat", "200.mat"):
        rec = next((r for r in records if r["name"] == name), None)
        if rec is None:
            continue
        s = summarize(rec)
        print(f"  {name:>9} 标签={rec['label']:<15} 滚={s['ball']:.3f} 外={s['outer']:.3f} "
              f"内={s['inner']:.3f} hbpfo={s['h_bpfo']:.3f} n={s['n_bpfo']} "
              f"hbpfi={s['h_bpfi']:.3f} hbsf2={s['h_bsf_half']:.3f} 比={s['ratio']:.2f}")


def section_rules(records) -> None:
    """穷举「判外 → 改判滚珠」的规则，统计净收益。"""
    def feats(rec) -> dict:
        bands = rec["bands"]
        f = {k: max(b[k] for b in bands) for k in ("h_bpfo", "h_bpfi", "h_bsf_half")}
        f["n_bpfo"] = sum(1 for b in bands if b["h_bpfo"] > 0.5)
        f["ball"], f["outer"] = rec["ball"], rec["outer"]
        f["ratio"] = rec["ball"] / rec["outer"] if rec["outer"] > 1e-9 else 99.0
        f["label"], f["name"] = rec["label"], rec["name"]
        return f

    rows = [feats(r) for r in records]
    baseline = {r["name"]: predict(r) for r in records}
    print("\n基线（无门控口径）:")
    for group in ("rolling_element", "outer_race", "inner_race", "normal"):
        n = sum(1 for r in rows if r["label"] == group)
        hit = sum(1 for r in rows if r["label"] == group and baseline[r["name"]] == group)
        print(f"  {group:<16} {hit}/{n}")

    results = []
    for a in (0.20, 0.22, 0.24, 0.25, 0.26, 0.28, 0.30):
        for kind, xs in (("ratio", (0.40, 0.45, 0.50)),
                         ("nbpfo", (3, 4, 5)),
                         ("bpfi", (0.25, 0.30, 0.35, 0.40)),
                         ("half", (0.30, 0.35, 0.40))):
            for x in xs:
                gain = loss_o = loss_i = fa = 0
                for r in rows:
                    if baseline[r["name"]] != "outer_race" or r["ball"] < a:
                        continue
                    ok = ((kind == "ratio" and r["ratio"] >= x)
                          or (kind == "nbpfo" and r["n_bpfo"] <= x)
                          or (kind == "bpfi" and r["h_bpfi"] >= x)
                          or (kind == "half" and r["h_bsf_half"] >= x))
                    if not ok:
                        continue
                    if r["label"] == "rolling_element":
                        gain += 1
                    elif r["label"] == "outer_race":
                        loss_o += 1
                    elif r["label"] == "inner_race":
                        loss_i += 1
                    else:
                        fa += 1
                if gain:
                    results.append((gain - loss_o - loss_i - fa, gain, loss_o, loss_i, fa,
                                    a, kind, x))

    results.sort(key=lambda t: (-t[0], t[1]))
    print("\n按净收益排序（net = 救回滚珠 − 掉外圈 − 掉内圈 − 新增误报）：")
    for net, gain, lo, li, fa, a, kind, x in results[:15]:
        print(f"  net={net:+d} 救回={gain:2d} 外损={lo} 内损={li} 误报={fa}  "
              f"A={a} 门控 {kind} ≥/≤ {x}")

    safe = [t for t in results if t[2] == 0 and t[3] == 0 and t[4] == 0]
    print(f"\n零代价（外圈/内圈/误报均无损失）且仍有收益的规则：{len(safe)} 条")
    for t in safe[:5]:
        print(f"  gain={t[1]} A={t[5]} {t[6]} {t[7]}")


def section_stability() -> None:
    """时间稳定性：最高 BPFO 带的包络均分 6 段，逐段算 H(BPFO)，看 CV。"""
    from bearing_diag.bands import build_default_bands
    from bearing_diag.features import (amplitude_spectrum, bandpass_filter, envelope_demodulate,
                                       find_spectrum_peaks)

    cases = (("130.mat", "outer"), ("144.mat", "outer"), ("145.mat", "outer"), ("199.mat", "outer"),
             ("118.mat", "ball"), ("119.mat", "ball"), ("121.mat", "ball"), ("186.mat", "ball"))
    folder, fs, channel, bearing = next(s for s in SETS if s[0] == "12k_de")[1:]
    print(f"\n时间稳定性（12k 驱动端，{fs:.0f} Hz，均分 6 段）")
    for name, expected in cases:
        hits = list((ROOT / folder).glob(f"**/{name}"))
        if not hits:
            print(f"[跳过] 找不到 {name}")
            continue
        sample = load_cwru_sample(hits[0], channel=channel)
        cfg = DetectorConfig(fs=fs)
        freqs = characteristic_frequencies(BEARING_REGISTRY[bearing], sample.rpm)
        tol = max(0.03 * freqs.fr, 1.5 * fs / len(sample.wave))

        def score(env):
            freq, amp = amplitude_spectrum(cfg, env)
            peaks = find_spectrum_peaks(cfg, freq, amp)
            return match_harmonic_series(peaks, freqs.bpfo, tol, 3, 0.15).score

        best = None
        for lo, hi in build_default_bands(fs):
            env = envelope_demodulate(cfg, bandpass_filter(cfg, sample.wave, lo, hi))
            h = score(env)
            if best is None or h > best[0]:
                best = (h, lo, hi, env)

        h_full, lo, hi, env = best
        seg = len(env) // 6
        per_seg = np.array([score(env[i * seg:(i + 1) * seg]) for i in range(6)])
        cv = per_seg.std() / per_seg.mean() if per_seg.mean() > 0 else float("inf")
        print(f"  {name:>9} 标签={label_from_path(hits[0]):<15} 带=({lo:.0f},{hi:.0f}) "
              f"整段={h_full:.3f} 分段均值={per_seg.mean():.3f} CV={cv:.3f} "
              f"各段={np.round(per_seg, 2).tolist()}  (预期 {expected})")


def main() -> int:
    parser = argparse.ArgumentParser(description="滚珠类可分离性分析")
    parser.add_argument("--section", default="all",
                        choices=["all", "peaks", "overlap", "rules", "stability"])
    args = parser.parse_args()

    if args.section == "peaks":
        section_peaks()
        return 0
    if args.section == "stability":
        section_stability()
        return 0

    records = collect()
    print(f"\n共 {len(records)} 个样本")
    if len(records) != 160:
        print(f"[警告] 期望 160 个样本，实际 {len(records)} 个", file=sys.stderr)

    if args.section in ("all", "overlap"):
        section_overlap(records)
    if args.section in ("all", "rules"):
        section_rules(records)
    if args.section == "all":
        section_stability()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
