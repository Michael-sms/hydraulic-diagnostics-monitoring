# 成员贡献与工具使用说明

## 成员贡献

| 成员 | 已完成的工作 | 可核对的产物 |
| --- | --- | --- |
| **王子懿：数据与基线** | 整理和审计 UCI 原始信号，生成多采样率缓存及状态组合固定划分。实现前缀统计特征与训练集预处理，训练 B0 在 10、30、60 秒的四部件模型。完成基线验证、失败分析、前缀因果检查和冻结测试。 | [数据准备](scripts/prepare.py)、[划分清单](data/processed/manifest.csv)、[B0 配置](configs/b0.yaml)、[测试指标](outputs/metrics/metrics_b0_test.json)、[因果检查](outputs/causal/causal_check.md) |
| **邵春一：改进与实验** | 针对长窗口下阀判级准确性下降、流量缺失时泵易误判的问题，设计四段统计 B1 和两段对照 B2，完成两轮跨时长概率融合实验，并将融合逻辑接入回放。按五种输入条件比较鲁棒性，冻结模型并归档每套 8,385 条测试预测。完成稳定性分层、六个误判周期复盘、同机性能测量及报告第 2 章。 | [代码与归档](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/commit/1fef7e94e835d3cef2dbd7dc90d64e22a18ee1e9)、[融合消融](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/blob/1fef7e94e835d3cef2dbd7dc90d64e22a18ee1e9/outputs/analysis/round2_val.md)、[正式测试](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/blob/1fef7e94e835d3cef2dbd7dc90d64e22a18ee1e9/outputs/comparisons/comparison_test.md)、[案例明细](https://github.com/Michael-sms/hydraulic-diagnostics-monitoring/blob/1fef7e94e835d3cef2dbd7dc90d64e22a18ee1e9/outputs/analysis/b_test_cases.csv) |
| **刘林瑜：回放与交付验收** | 搭建首版 B0 命令行回放，接入现有特征、模型与告警模块，实现三时点诊断展示、倍速回放、连续周期切换及 FS1 缺失演示。邵春一交付 B1/B2 后复核融合回放、统一评测及归档。在干净副本中重建环境与缓存，核对划分、回放结果和正式测试归档。整理仓库首页、运行说明、Issue 模板和报告第3,4,5章。 | [回放入口](scripts/replay.py)、[回放与交付说明](docx/C-system.docx)、[项目首页](README.md)、[贡献流程](CONTRIBUTING.md) |

回放和离线评测沿用统一的告警规则和评测口径。甲交付固定划分、基线和可复用的告警与指标模块。乙交付冻结的改进方案、同口径预测及实验结果。丙将上述产物用于回放、演示和最终提交检查。干净副本验收中，20 项测试通过，B0、B1、B2 的抽样回放结果与归档吻合。

## 数据、开源依赖与版本

实验使用 UCI 的 [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)，数据采用 CC BY 4.0。项目代码采用 [Apache License 2.0](LICENSE)。下列为项目直接依赖，完整版本以 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock) 为准。

| 依赖及版本 | 用途 |
| --- | --- |
| NumPy 1.26.4、SciPy 1.13.1、pandas 2.2.2 | 数值处理、科学计算依赖、信号特征和实验表格处理 |
| scikit-learn 1.5.1、joblib 1.4.2 | 随机森林、评测指标、模型保存与加载 |
| PyYAML 6.0.1 | 读取模型和融合配置 |
| matplotlib 3.9.2、tabulate 0.9.0 | 绘制实验和案例图表、输出 Markdown 对照表 |
| psutil 5.9.8、pytest 7.4.4 | 测量进程资源占用、运行自动化测试 |

干净副本验收使用 Python 3.12.3。归档中的三方案同机性能对照使用 Python 3.12.16。

## AI 工具使用

| 成员 | 已知使用情况 | 审核要求 |
| --- | --- | --- |
| 王子懿 | 使用 DeepSeek 辅助梳理任务书与仓库代码，整理数据审计、固定划分、B0 基线和验证失败分析的说明，辅助起草报告初稿、编制对照表并检查部分指标口径与排版 | 对照任务书、代码和冻结归档复核数据划分、指标数值、分析表述及版式 |
| 邵春一 | 借助 OpenAI Codex 辅助整理文档以及上游代码，比较分段与融合思路，快速收敛数据，评估测试结果。 | 依据验证集表现选择方案，对照冻结配置和逐周期预测复核指标，再结合实测波形、真实等级与告警记录核查典型误判。 |
| 刘林瑜 | 使用 OpenAI Codex 辅助整理 README、运行说明，调整文档结构，排查并协助修复 Python 依赖安装问题，以及整理验收记录。| 使用本地实跑结果和冻结归档核对运行命令、回放行为与报告表述。 |

