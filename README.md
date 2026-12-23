# 液压设备故障诊断与状态监测

基于多传感器时间序列，在每个 60 秒工作周期内诊断冷却器、阀、泵和蓄能器的状态。系统在 10、30、60 秒输出诊断，支持本地回放、传感器缺失模拟和统一评测。

当前可运行随机森林基线 B0（CPU）、命令行回放和评测。B1/B2 待实验交接，仓库已提供统一的预测评测接口。

## 快速开始

在仓库根目录运行。下例使用 Windows PowerShell 和 **Python 3.12**。先用 `python --version` 确认版本，有多个 Python 时用 3.12 的可执行文件创建环境。

```powershell
python -m venv .venv-b0
$b0Python = ".\.venv-b0\Scripts\python.exe"
& $b0Python -m pip install -r requirements.txt
& $b0Python -m pip check
```

首次准备数据时执行以下命令。原始数据和缓存合计约 900 MB，已有完整 `data/raw/` 时可跳过下载。

```powershell
& $b0Python scripts/download_data.py
& $b0Python scripts/prepare.py
```

用已保存的 B0 模型回放周期 7。省略 `--no-wait` 可按实际时间回放，也可加 `--speed 10` 加速。

```powershell
& $b0Python scripts/replay.py --cycle 7 --no-wait
& $b0Python scripts/replay.py --cycle 7 --no-wait --mask-fs1
```

## 开发与验证

| 用途 | 入口 |
| --- | --- |
| 数据审计、缓存和固定划分 | [scripts/prepare.py](scripts/prepare.py) |
| 训练 B0 | [scripts/train_b0.py](scripts/train_b0.py) |
| 周期回放 | [scripts/replay.py](scripts/replay.py) |
| B0 评测 | [scripts/evaluate_b0.py](scripts/evaluate_b0.py) |
| 评测 B1/B2 预测文件 | [scripts/evaluate_predictions.py](scripts/evaluate_predictions.py) |

```powershell
& $b0Python -m pytest -q tests
& $b0Python scripts/evaluate_b0.py --split val --conditions original noise005 noise010 mask_fs1 mask_fs1_fs2 --output-dir outputs/verify-b0
```

验证结果写入 `outputs/verify-b0/`。对照 [B0 验证指标](outputs/metrics/metrics_b0_val.json) 的 `metrics` 字段。B0 的正式测试已完成，结果见 [B0 测试指标](outputs/metrics/metrics_b0_test.json)。

## 项目结构

```text
configs/             模型与实验配置
data/                数据、缓存和划分清单
scripts/             训练、回放和评测入口
src/hydraulic_diag/   特征、模型、扰动、告警和指标
tests/               项目测试
outputs/             模型与实验产物
docx/                分工与交接文档
```

| 文档 | 内容 |
| --- | --- |
| [甲：数据与 B0 基线](docx/A-baseline.docx) | 数据划分、训练复现、冻结结果和交接产物 |
| [乙：改进与鲁棒性实验](docx/B-experiments.docx) | B0 复核、B1/B2 设计、扰动实验和预测接口 |
| [丙：回放、评测与交付](docx/C-system.docx) | 回放验收、告警规则、评分和提交材料 |

## 反馈与贡献

先在 [Issues](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/issues) 搜索已有问题，再通过 [New issue](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/issues/new/choose) 选择错误报告或改进建议。提交代码前请查看 [贡献指南](CONTRIBUTING.md)。

## 数据与许可

数据来自 [UCI Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)，采用 CC BY 4.0。仓库代码采用 [Apache License 2.0](LICENSE)。

数据来自单个试验台。组合留出结果适用于课程实验，跨设备性能需要另外验证。
