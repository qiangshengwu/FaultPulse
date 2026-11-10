"""
VibrationFaultDetector V2 —— 在 V1（max_high 聚合 + balanced 滚珠评分）基础上，
新增滚珠故障的 BSF/2 半谐波容忍：滚动体缺陷交替撞击内外圈，冲击重复率可能呈
BSF/2 的分裂特征，V2 额外匹配 BSF/2 谐波序列并融入滚珠评分。

用法与 V1 相同，默认开启：
    from bearing_detector_resonance_v2 import VibrationFaultDetectorV2
    det = VibrationFaultDetectorV2(fs=48000.0)
    result = det.detect(wave, rpm, bpfo, bpfi, bsf, ftf)

V2 相对 V1 的默认变化：
    band_aggregation = "max_high"   （排除上沿 <10kHz 的低频污染带后逐类取最大值）
    ball_scoring     = "balanced"   （0.6*BSF谐波 + 0.4*max(FTF边带, fr边带)）
    ball_half_harmonic = True       （额外匹配 BSF/2 谐波，滚珠谐波证据取 max(BSF, BSF/2)）
"""
from bearing_detector_resonance import VibrationFaultDetector


class VibrationFaultDetectorV2(VibrationFaultDetector):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("band_aggregation", "max_high")
        kwargs.setdefault("ball_scoring", "balanced")
        kwargs.setdefault("ball_half_harmonic", True)
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
    # 仅接口冒烟测试，不代表真实诊断准确率。
    import numpy as np

    fs, rpm = 10000.0, 1480.0
    det = VibrationFaultDetectorV2(fs=fs, hp_cutoff=800.0, lp_cutoff_env=1000.0, tol_ratio=0.03)
    bpfo, bpfi, bsf, ftf = det.calculate_fault_frequencies(
        {"diameter": 7.94, "pitch_diameter": 39.04, "number_of_balls": 9, "contact_angle": 0.0}, rpm
    )
    t = np.arange(int(fs * 2.0)) / fs
    rng = np.random.default_rng(42)
    pulse = np.exp(-0.5 * (((t * bsf) % 1.0) - 0.15) ** 2 / 0.04 ** 2)
    wave = 0.02 * np.sin(2 * np.pi * rpm / 60.0 * t)
    wave += (1.0 + 2.0 * pulse) * 0.8 * np.sin(2 * np.pi * 2500.0 * t)
    wave += 0.10 * rng.standard_normal(t.size)
    r = det.detect(wave, rpm, bpfo, bpfi, bsf, ftf)
    print("V2 冒烟测试 OK")
    for name, s in r["scores"].items():
        print(f"  {name:16s}: {s:.3f}")
    print(f"判定：{r['fault_result']}")
