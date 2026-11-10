# legacy/ —— 重构前的实现（归档，不维护）

本目录保留改造前的单文件实现与旧报告，**仅用于追溯，不参与运行**。生产代码全部在
`../bearing_diag/`。

| 文件 | 原路径 | 说明 |
|---|---|---|
| `bearing_detector_resonance.py` | 项目根 | V1 全量实现（1089 行），承载全部算法。重构的**唯一权威参照**，`tests/baseline/` 的逐样本分数由它产出 |
| `bearing_detector_resonance_v2.py` | 项目根 | 47 行薄子类，仅 `setdefault` 3 个参数；这 3 个参数现在直接写在 `DetectorConfig` 里 |
| `validate_bearing_dataset.py` | 项目根 | 唯一的批量评估入口（导入的是 V2）；现由 `python -m bearing_diag validate` 取代 |
| `test_bearing_detector_resonance.py` | 项目根 | 旧的 5 个单测；现由 `tests/` 下 75 个用例取代 |
| `README_轴承诊断共振频带验证.md` | 项目根 | 旧报告。**其中 48k 的 80.39% 与 `band_min_high_hz` 的描述已核实为文档错误**，见 `docs/准确率基线.md` 第 3 节 |

## 为什么归档而不是删除

1. `tests/baseline/legacy_*.csv` 是这批 Python 代码在默认配置下的实际输出；
   一旦需要重新生成基线，必须用它。
2. 旧 README 记录了当时的实验口径，是「文档与代码漂移」这一结论的原始证据。

## 为什么不能继续 import

归档后路径改变，`import bearing_detector_resonance` 会失败——这是有意的：两套实现
并存会让「到底跑的是哪一版」变成隐患。迁移只需两行：

```python
from bearing_detector_resonance import VibrationFaultDetector   # 旧
from bearing_diag import VibrationFaultDetector                  # 新
```

```powershell
python validate_bearing_dataset.py --dataset-root "..." --fs 48000 --sensor de   # 旧
python -m bearing_diag validate --root "..." --fs 48000 --sensor de              # 新
```

完整对照见 `../docs/使用示例.md` 第 3 节。
