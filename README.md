# FaultPulse

滚动轴承与转子振动故障诊断：**共振解调 + 多频带包络谱谐波/边带匹配**（启发式，非学习模型）。
面向 CWRU 轴承数据集，可在 CPU 上离线批量运行。

```
输入：一段振动信号 + 转速 + 轴承几何
输出：外圈/内圈/滚珠三类故障分（0~1 指标分） + 转子三项指标 + 中文结论
```

- 分数是**启发式指标，不是概率**（`score_semantics = heuristic_score_not_calibrated_probability`）。
- 阈值是经验值，绑定 CWRU 工况，换机器必须重标（见 [`docs/参数手册.md`](docs/参数手册.md#7-判定阈值)）。

---

## 快速开始

```powershell
Set-Location -LiteralPath "C:\Users\qiang\Desktop\bearings"

# 0) 冒烟自检（合成信号，无需数据）
python -m bearing_diag selftest

# 1) 批量评估（48k 驱动端，默认 fs=48000 / DE_time / 6205）
python -m bearing_diag validate --root "48k Drive End Bearking Fault Data" --out results_48k.csv

# 2) 12k 数据必须显式给采样率；风扇端还要切通道与几何
python -m bearing_diag validate --root "12k Drive End Bearking Fault Data" --fs 12000 --out results_12k_de.csv
python -m bearing_diag validate --root "12k Fan End Bearking Fault Data" --fs 12000 --sensor fe --bearing fe --out results_12k_fe.csv

# 3) 单样本详细诊断
python -m bearing_diag diagnose --mat "Normal Baseline Data\0HP_1797\normal\97.mat"
```

安装为命令（可选）：`pip install -e .` 后可直接用 `bearing-diag validate ...`。

---

## 锁定的准确率基线

以下数字是**重构前后逐样本零差异**的基线，由 `tests/test_regression_golden.py` 守住
（数值容差 `1e-12`，预测与门控标记全等）：

| 数据集 | 外圈 | 内圈 | 滚珠 | 总准确率 | 误报 |
|---|---|---|---|---|---|
| 48k 驱动端（n=51） | 100.0% | 83.3% | 41.7% | **82.35%** | 0/4 |
| 12k 驱动端（n=60） | 96.4% | 75.0% | 43.8% | **76.67%** | — |
| 12k 风扇端（n=45） | 66.7% | 75.0% | 83.3% | **73.33%** | — |
| 正常基线（n=4） | — | — | — | 误报 **0/4** | — |

> 12k 风扇端由 71.11% / 滚珠 75.0% 提升到 73.33% / 83.3%，来自 Level-0 闸值
> `precheck_threshold` 0.07 → 0.05（救回被闸门误杀的滚珠故障 `288.mat`）。
> 48k 与 12k 驱动端逐样本零差异，正常仍 0/4 误报。完整证据与取舍见
> [`docs/滚珠专项.md`](docs/滚珠专项.md)。
>
> 旧 README 记录的 48k「80.39%」是 `--band-min-high-hz 10000` 的结果，不是默认配置。
> 详见 [`docs/准确率基线.md`](docs/准确率基线.md#3-文档与代码的漂移已核实不要再被旧数字误导)。

---

## 目录结构

```
bearings/
├─ bearing_diag/                  # 主包（唯一实现）
│  ├─ config.py                   # DetectorConfig：全部参数 + 校验（唯一参数来源）
│  ├─ characteristics.py          # 轴承几何、特征频率、半谐波守卫
│  ├─ features.py                 # 滤波/包络/幅值谱/寻峰等纯信号处理
│  ├─ scoring.py                  # 谐波序列、对称边带、三类组合评分
│  ├─ bands.py                    # 候选带生成、聚合口径
│  ├─ detector.py                 # 主流程：门控 → 频带扫描 → 聚合 → 判定
│  ├─ dataset.py                  # CWRU 加载、标签解析、批量评估、指标汇总
│  ├─ cli.py                      # validate / diagnose / selftest
│  └─ __init__.py, __main__.py
├─ tests/                         # 75 个用例（纯函数 + 端到端 + 黄金基线回归）
│  └─ baseline/legacy_*.csv       # 旧实现产出的逐样本契约（另有 delta_v1_1_gate.csv 记录 2 处审计变更）
├─ docs/
│  ├─ 算法说明.md                 # 管线、公式、边界与已知局限
│  ├─ 参数手册.md                 # 每个参数的默认/范围/影响/冗余项
│  ├─ 准确率基线.md               # 指标、混淆矩阵、阈值来历、未达成的保证
│  ├─ 滚珠专项.md                 # 滚珠召回的天花板、证据与可行性判据
│  ├─ 维护指南.md                 # 改默认值/重标基线/delta 机制的流程
│  └─ 使用示例.md                 # CLI / API / 迁移对照 / FAQ
├─ tools/
│  └─ ball_analysis.py            # 滚珠可分离性分析（峰位/特征重叠/规则穷举/稳定性）
├─ legacy/                        # 归档：重构前的单文件实现与旧 README（不维护）
├─ 48k Drive End Bearking Fault Data/   # 数据（目录名拼写保持原样）
├─ 12k Drive End Bearking Fault Data/
├─ 12k Fan End Bearking Fault Data/
└─ Normal Baseline Data/
```

---

## 设计要点（为什么这样拆）

1. **参数只有一个来源**：`DetectorConfig`。CLI、库、测试都从它取，避免「文本结论用 A 阈值、
   指标判定用 B 阈值」这类不一致（旧实现曾在 `detect()` 内部硬编码 0.30）。
2. **配置不可变 + 集中校验**：frozen dataclass，非法参数在构造时抛 `ValueError`，
   不做静默纠正；`band_min_high_hz=None` 的自适应值在文档里写死为 `0.1×fs`。
3. **结构体代替裸 dict**：`DetectionResult` / `BandAnalysis` / `BandScores` 都是类型化
   只读对象；`to_legacy_dict()` 保留旧键名以平滑迁移。
4. **纯函数可单测**：评分器、寻峰、滤波全部与状态解耦，约 70 个纯函数/端点用例
   在 3 秒内跑完（真实数据的逐样本回归另计）。
5. **只告警不改数**：配置健康检查（`max_high` 未排除任何带、高阶谐波超出包络带宽）
   用 `RuntimeWarning` 提示，但**不改变任何数值**——因为目标是锁定准确率基线。
6. **不删证据**：旧的单文件实现归档到 `legacy/`，逐样本输出固化为 `tests/baseline/`。

---

## 已知局限

| 局限 | 说明 |
|---|---|
| 分数不是概率 | 要置信度需另做校准 |
| 阈值绑定 CWRU | 换工况/机型必须重标 |
| 门控对宽带噪声不鲁棒 | 白噪声闸值分可达 0.39（远高于任何闸值），闸值只挡干净信号，不挡宽带噪声 |
| 滚珠召回偏低 | 41.7%~83.3%，实测原因是滚珠样本的包络谱里真实存在 BPFO 族谱线（幅值 0.8~0.9），被外圈评分器当证据；已证伪调阈值/换公式/换聚合/规则判别，见 `docs/滚珠专项.md` |
| `max_high` 默认空转 | `0.1×fs` 低于所有候选带上沿，等价 `max_all`（仅告警） |
| 无跨工况验证 | 全部指标来自单一试验台 |

---

## 测试

```powershell
# 全部用例（含四数据集逐样本回归，约 2.5 分钟）
python -m unittest discover -s tests -v

# 只跑快速用例（跳过真实数据回归）
$env:BEARING_SKIP_SLOW="1"; python -m unittest discover -s tests
```

用例基于标准库 `unittest`，**运行时不需要额外依赖**（本机 venv 未安装 pytest）。
若你的环境里装了 pytest，也可以直接 `pytest tests` 收集（用例都是 `unittest.TestCase`）。

---

## 迁移

旧脚本 → 新包的逐项对照见 [`docs/使用示例.md`](docs/使用示例.md#3-迁移对照旧脚本--新包)。
最常用的两条：

```python
# 旧
from bearing_detector_resonance import VibrationFaultDetector
# 新
from bearing_diag import VibrationFaultDetector
```

```powershell
# 旧
python validate_bearing_dataset.py --dataset-root "..." --fs 48000 --sensor de
# 新
python -m bearing_diag validate --root "..." --fs 48000 --sensor de
```

依赖：`numpy`、`scipy`（见 `requirements.txt` / `pyproject.toml`）。旧 `requirements.txt`
里的 `requests` / `cryptography` / `pandas` 在运行期未被使用，已移除。

---

## 变更记录

| 版本 | 日期 | 内容 | 对指标的影响 |
|---|---|---|---|
| 1.0.0 | 2026-11 | 单文件脚本拆包：`bearing_diag/`（8 个实现模块 + `__init__`/`__main__`）+ CLI + 4 份文档 + 75 个用例；旧实现归档 `legacy/`。P0/P1 级的语义缺陷已修（逐类阈值统一、门控频带标注、配置告警），数值行为保持不变 | 与旧实现**逐样本零差异** |
| 1.1.0 | 2026-11 | Level-0 闸值 `precheck_threshold` 0.07 → 0.05（唯一落地的滚珠召回改动）；新增 `docs/滚珠专项.md` 与 `tools/ball_analysis.py`；有意变更冻结为 `tests/baseline/delta_v1_1_gate.csv` | 12k 风扇端总准确率 71.11% → **73.33%**，滚珠 75.0% → **83.3%**；其余数据集零差异，正常仍 0/4 误报 |

改默认值 / 重标基线的流程见 `docs/维护指南.md`。
