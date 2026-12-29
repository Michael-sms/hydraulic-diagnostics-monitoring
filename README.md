# 液压设备故障诊断与状态监测

基于多传感器时间序列，在每个 60 秒工作周期内诊断冷却器、阀、泵和蓄能器的状态。系统在 10、30、60 秒输出诊断，支持本地回放、传感器缺失模拟和统一评测。

项目提供随机森林基线 B0、分段统计实验 B1/B2、跨时长概率融合、统一评测和命令行回放，均可在 CPU 上运行。

## 快速开始

在仓库根目录使用 Windows PowerShell。uv 根据 `pyproject.toml` 和 `uv.lock` 创建 Python 3.12 环境。如果 uv 已在 PATH 中，将下例的路径换成 `'uv'` 即可。

```powershell
$uv = "$env:USERPROFILE\.local\bin\uv.exe"
& $uv sync --locked
```

首次准备数据时执行以下命令。下载脚本会校验 UCI 压缩包。原始数据和缓存合计约 900 MB，已有完整 `data/raw/` 时可跳过下载。生成的数据审计和划分副本写入本地缓存目录，实验默认读取仓库中的固定清单。

```powershell
& $uv run --locked python scripts/download_data.py
& $uv run --locked python scripts/prepare.py --processed-dir data/cache/prepared
if ((Get-FileHash data/cache/prepared/manifest.csv).Hash -ne (Get-FileHash data/processed/manifest.csv).Hash) {
    throw "生成的划分与仓库固定清单不一致"
}
```

用已保存的 B0 模型回放周期 7。省略 `--no-wait` 可按实际时间回放，也可加 `--speed 10` 加速。

```powershell
& $uv run --locked python scripts/replay.py --cycle 7 --no-wait
& $uv run --locked python scripts/replay.py --cycle 7 --no-wait --mask-fs1
```

## 开发与验证

| 用途 | 入口 |
| --- | --- |
| 数据审计、缓存和固定划分 | [scripts/prepare.py](scripts/prepare.py) |
| 训练 B0 | [scripts/train_b0.py](scripts/train_b0.py) |
| 周期回放 | [scripts/replay.py](scripts/replay.py) |
| B0 评测 | [scripts/evaluate_b0.py](scripts/evaluate_b0.py) |
| B1/B2 训练、验证和冻结 | [scripts/run_experiments.py](scripts/run_experiments.py) |
| 评测 B1/B2 预测文件 | [scripts/evaluate_predictions.py](scripts/evaluate_predictions.py) |

```powershell
& $uv run --locked python -m pytest -q tests
& $uv run --locked python scripts/evaluate_b0.py --split val --conditions original noise005 noise010 mask_fs1 mask_fs1_fs2 --output-dir outputs/verify-b0
```

验证结果写入 `outputs/verify-b0/`。对照 [B0 验证指标](outputs/metrics/metrics_b0_val.json) 的 `metrics` 字段。B0 的正式测试已完成，结果见 [B0 测试指标](outputs/metrics/metrics_b0_test.json)。

## B1/B2 实验

B1 将各时长的可见前缀分成四段，B2 分成两段。两者都将分段统计与全局统计合并，复用 B0 的训练参数、固定划分和五种扰动条件。已冻结的 B1、B2 均启用概率融合，各完成一次正式测试。详见[乙成员实验章节与交接索引](outputs/analysis/B-final.md)。

准备好信号缓存后，以下命令校验已归档的预测、指标、冻结记录及模型文件，并生成六个失败案例的证据。

```powershell
& $uv run --locked python scripts/summarize_b.py
```

每个方案的验证输出包含五种输入条件与三个观测时长的预测、指标和告警。可用 `scripts/benchmark.py --scheme B1` 测量基础森林的模型大小、时延和内存。

### 第二轮概率融合

融合直接复用已有森林，两个方案共用 [融合权重](configs/fusion.yaml)。最终验证文件使用 `_fused_val` 后缀，正式测试使用 `_test` 后缀。详见[第一轮公式及消融](outputs/analysis/model_review_val.md)和[第二轮报告](outputs/analysis/round2_val.md)。

```powershell
& $uv run --locked python scripts/compare_schemes.py --split val --schemes B0 B1 B2 B1_fused B2_fused --output-dir outputs/comparisons/round2
& $uv run --locked python scripts/replay.py --scheme B1 --fusion --cycle 560 477 560 --mask-fs1 --no-wait
```

如需重新训练或重复验证，请在独立副本中生成实验输出。正式冻结记录包含融合配置、代码摘要和验证指标文件的哈希，重新生成验证文件会改变时间戳与哈希。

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
| [王子懿：数据与 B0 基线](docx/A-baseline.docx) | 数据划分、训练复现、冻结结果和交接产物 |
| [邵春一：改进与鲁棒性实验](docx/B-experiments.docx) | B0 复核、B1/B2 设计、扰动实验和预测接口 |
| [刘林瑜：回放、评测与交付](docx/C-system.docx) | 回放验收、告警规则、评分和提交材料 |

## 反馈与贡献

先在 [Issues](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/issues) 搜索已有问题，再通过 [New issue](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/issues/new/choose) 选择错误报告或改进建议。提交代码前请查看 [贡献指南](CONTRIBUTING.md)。

## 数据与许可

数据来自 [UCI Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)，采用 CC BY 4.0。仓库代码采用 [Apache License 2.0](LICENSE)。

数据来自单个试验台。组合留出结果适用于课程实验，跨设备性能需要另外验证。
