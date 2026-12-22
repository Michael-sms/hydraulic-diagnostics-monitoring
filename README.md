# 甲：数据管线与 B0 基线

本目录是三人小组课题“基于多传感器时间序列的液压设备故障诊断与状态监测系统”中
成员甲负责的 B0 部分。内容已经可以直接交给乙、丙使用：

- UCI 数据下载、审计、周期对齐与固定组合划分；
- B0 特征、缺失补偿、标准化与四个随机森林；
- 10/30/60 s 三套独立模型；
- 验证集失败分析、B0 冻结与测试；
- 五条件测试、告警指标、因果检查和性能测量。

B1/B2 由乙负责，目前尚未提供；最后一张 B0/B1/B2 对照表等乙提供冻结结果后再合并。

## 环境与数据

在项目根目录用 Python 3.12 创建独立环境。先检查 `python --version`；
若指向其他版本，请将第一条命令里的 `python` 换成 Python 3.12 的可执行文件路径。
已有的 Python 3.13 `.venv` 不适用于这份锁定依赖。

```powershell
python -m venv .venv-b0
.\.venv-b0\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-b0\Scripts\python.exe -m pip check
```

实际运行环境：Python 3.12.3，numpy 1.26.4，pandas 2.2.2，scikit-learn 1.5.1，
CPU 为 20 逻辑核，未使用 GPU。

数据：UCI Condition monitoring of hydraulic systems
（DOI: 10.24432/C5CW21，CC BY 4.0）。
`data/raw/` 已包含 14 路信号文件、`profile.txt` 和官方说明文件。
如果原始文件被移除，可重新运行：

```powershell
python scripts/download_data.py
```

该脚本使用 UCI 官方压缩包
`data/_download/cms_full.zip`，SHA-256 为
`24128AAD2EE45EEA7E6B63EBBD9992CDF25D0483A2CEBEFBFC13BC69079AF1F2`。

原始数据约 530 MB，缓存约 366 MB，均已通过 `.gitignore` 排除；模型、预测和指标保留在
`outputs/` 中。

## 数据与划分

- 14 路实测信号：PS1–PS6、EPS1、FS1–FS2、TS1–TS4、VS1。
- 采样率与每周期点数：100 Hz（6,000 点）、10 Hz（600 点）、1 Hz（60 点）。
- 2,205 个周期，144 种状态组合；无缺失值、无非有限值。
- 严格按任务书代码划分：训练 86 组/1,128 周期，验证 29 组/518 周期，测试 29 组/559 周期。
- 全正常组合 `(100,100,0,130)` 的 21 个周期只在测试集。
- 固定随机种子：2026。

划分清单在 `data/processed/manifest.csv`；组合清单、审计和核对记录在
`data/processed/groups.csv`、`data_audit.json`、`split_summary.json`。

## B0 方法

每个观测前缀、每个通道提取 6 个特征：

| 特征 | 含义 |
|---|---|
| mean | 均值，反映平均工作点/负载水平 |
| std | 总体标准差，反映波动幅度 |
| min / max | 前缀内的极值，捕捉冲击、最高/最低压力或流量 |
| rms | 均方根，带幅值信息的能量型统计 |
| trend | 对时间的线性最小二乘斜率，单位=原单位/s，反映升温/压降/漂移 |

10/30/60 s 各训练一套模型，分别只使用对应前缀的原始数据。每套模型包括：

- 84 个原始特征（14 通道 × 6 统计量）；
- 84 个缺失标记（对应每个原始特征）；
- 训练集拟合的中位数补偿、均值/标准差标准化；
- 四个独立随机森林（冷却器、阀、泵、蓄能器）。

近常数/退化处理：

- PS4 在训练集超过一半周期内几乎不变，被记录为 near-constant，但特征仍保留；
- PS2_min、PS3_min、FS1_min 在训练集上标准差为 0，标准化尺度置 1，该列置 0；
- 缺失特征用训练集中位数补偿，同时追加缺失标记，不使用 0 填充缺失。

模型设置：300 棵树，`min_samples_leaf=1`，`max_depth=None`，四个部件使用原始等级代码作标签。
`max_features=0.5` 是在验证集上从 `{sqrt, 0.3, 0.4, 0.5, None}` 中选出的，
选择记录在 `outputs/analysis/b0_validation_model_selection.json`。

每个预算的模型、标签映射、特征顺序、预处理参数和随机种子保存在
`outputs/models/b0/budget_{10,30,60}/`。

## 当前结果

### 测试集 60 s 主结果

| 部件 | Macro-F1 |
|---|---|
| 冷却器 | 0.9910 |
| 阀 | 0.6298 |
| 泵 | 0.9724 |
| 蓄能器 | 0.7505 |
| **四部件平均** | **0.8359** |
| **严格联合准确率** | **0.3578** |

10/30/60 s 平均 Macro-F1 分别为 0.8779 / 0.8465 / 0.8359。
60 s 没有优于 10 s，主要原因是阀：10 s 阀 Macro-F1 为 1.0000，60 s 降为 0.6298。
泵和蓄能器随观测变长而改善。

### 五条件 60 s（平均 Macro-F1）

| 条件 | 平均 Macro-F1 |
|---|---|
| 原始输入 | 0.8359 |
| 0.05σ 高斯噪声 | 0.8143 |
| 0.10σ 高斯噪声 | 0.7744 |
| 屏蔽 FS1 | 0.6255 |
| 屏蔽 FS1+FS2 | 0.6098 |

屏蔽 FS1 后泵 Macro-F1 降到 0.1121；FS1+FS2 屏蔽还会进一步影响蓄能器。
全正常组合（21 个测试周期）在原始输入下有 13 个周期误报。

### 告警与稳定性

- 原始输入告警：Precision 0.8473、Recall 0.9475、F1 0.8946、告警等级准确率 0.7747。
- stable=0（299 周期）平均 Macro-F1=0.8852；stable=1（260 周期）为 0.6135；
  全体周期结果仍保留在主指标中。
- 所有结果文件在 `outputs/metrics/metrics_b0_test.json`；预测在
  `outputs/predictions/predictions_b0_test.csv`；告警在 `outputs/alarms/alarms_b0_test.json`。

完整五条件、逐部件、混淆矩阵、逐类召回、告警和分层数值都在上述 JSON 中。

## 目录与文件

```text
甲_数据与基线/
├─ README.md
├─ requirements.txt
├─ configs/b0.yaml
├─ data/
│  ├─ raw/                  原始 UCI 文件
│  ├─ cache/                原始信号 float32 缓存（.npy）
│  ├─ processed/            manifest、groups、审计与划分记录
│  └─ _download/            官方压缩包
├─ src/hydraulic_diag/      数据、特征、模型、告警、指标、扰动、冻结等模块
├─ scripts/                 命令行脚本
├─ tests/                   pytest 单元测试
└─ outputs/
   ├─ models/b0/            三套 B0 模型与预处理参数
   ├─ features/             训练/验证特征缓存
   ├─ predictions/          B0 预测表
   ├─ metrics/              B0 指标
   ├─ alarms/               B0 告警
   ├─ analysis/             验证失败分析、通道统计、模型选择
   ├─ causal/               因果检查
   ├─ benchmark/            性能测量
   ├─ figures/              结果图
   └─ freeze/               冻结与测试记录
```

## 主要脚本

| 脚本 | 用途 |
|---|---|
| `download_data.py` | 下载/校验/解压 UCI 官方数据 |
| `prepare.py` | 审计数据、生成固定划分与原始信号缓存 |
| `describe_data.py` | 输出通道统计与近常数检查 |
| `train_b0.py` | 训练指定预算的 B0 |
| `select_b0_max_features.py` | 在验证集上选择 `max_features` |
| `evaluate_b0.py` | 评估 B0（验证集或冻结后的测试集） |
| `failure_analysis.py` | 验证集失败分析、通道置换重要性、错误候选 |
| `causal_check.py` | 前缀因果性、缺失补偿和回放倍率检查 |
| `benchmark.py` | 训练耗时、模型大小、单周期时延与内存 |
| `freeze_b0.py` | 写入 B0 冻结记录 |
| `recommended_cases.py` | 选出 5 个验证集错误案例 |
| `evaluate_predictions.py` | 为乙的 B1/B2 提供同口径评测入口 |
| `compare_schemes.py` | 合并 B0/B1/B2 对照表 |

## 运行顺序

如果是成员乙复核甲已交付的 B0，在有数据缓存、划分清单和模型的情况下，可以直接用交付模型重新预测验证集。

```powershell
$b0Python = ".\.venv-b0\Scripts\python.exe"
& $b0Python -m pytest -q tests
& $b0Python scripts/evaluate_b0.py --split val --conditions original noise005 noise010 mask_fs1 mask_fs1_fs2 --output-dir outputs/verify-b0
```

将新生成的 `outputs/verify-b0/metrics_b0_val.json` 中的 `metrics` 与交付的
`outputs/metrics/metrics_b0_val.json` 对比。运行时间等 `meta` 字段会变化。
原始输入下，518 个验证周期的 10/30/60 秒平均 Macro-F1 约为
0.8757 / 0.8574 / 0.8701，严格联合准确率约为 0.6274 / 0.5830 / 0.6042。
选择 B1/B2 时以验证集失败分析 `outputs/analysis/failure_analysis.md` 为依据。

在新副本中从数据开始复现：

```powershell
python scripts/download_data.py
python scripts/prepare.py
python scripts/describe_data.py
python scripts/train_b0.py --budgets 10
python scripts/train_b0.py --budgets 30
python scripts/train_b0.py --budgets 60
python scripts/select_b0_max_features.py
python scripts/evaluate_b0.py --split val --conditions original noise005 noise010 mask_fs1 mask_fs1_fs2
python scripts/failure_analysis.py
python scripts/causal_check.py
python scripts/benchmark.py
python scripts/recommended_cases.py
python -m pytest -q tests
```

本目录中的 B0 已经冻结并完成过测试，**不要重复运行测试集**：

```powershell
python scripts/evaluate_b0.py --split test --final-test
```

如果 `outputs/freeze/b0_test_run.json` 存在，脚本会拒绝再次运行。

## 给乙/丙的接口

乙的 B1/B2 要用与 B0 相同的：

- `data/processed/manifest.csv` 固定划分；
- 14 路输入与 10/30/60 s 三个观测预算；
- 五个条件名：`original`、`noise005`、`noise010`、`mask_fs1`、`mask_fs1_fs2`；
- 扰动实现（见 `src/hydraulic_diag/perturbations.py` 和
  `outputs/perturbations/perturbation_meta.json`）。

预测 CSV 至少包含：

```text
scheme, condition, budget, cycle_id, pred_cooler, pred_valve, pred_pump, pred_accumulator
```

建议同时包含每个部件的得分和各类概率：

```text
score_cooler, score_valve, score_pump, score_accumulator,
proba_cooler_100, proba_cooler_20, proba_cooler_3, ...
```

乙在验证集上选定并冻结 B1/B2 后，可运行：

```powershell
python scripts/evaluate_predictions.py `
  --predictions outputs/predictions/b1_predictions.csv `
  --scheme B1 `
  --split test `
  --final-test `
  --freeze-record outputs/freeze/b1_freeze.json
```

脚本会检查五个条件、三个预算和全部测试周期，并沿用 B0 的指标与告警状态机。
B2 同理。乙完成后运行 `python scripts/compare_schemes.py` 得到最终对照表。

## 注意

- 测试集已经用于 B0 的单次评测。乙设计/选择 B1/B2 时只能使用验证集，
  不要根据 B0 的测试结果调参。
- 规则：同一部件在连续两个输出时点预测为相同非正常等级，才发一次正式告警；
  一个周期内每部件最多一次正式告警，周期结束清空状态。
- 数据来自单个试验台；组合留出测试不等于跨设备验证。
- 标签是完整周期状态，没有周期内故障起点；告警时间只表示形成诊断所需的观测时长。

## 测试

```powershell
python -m pytest -q tests
```

覆盖固定划分、特征公式、前缀因果性、缺失特征、告警状态机、指标和正常组合误报。

