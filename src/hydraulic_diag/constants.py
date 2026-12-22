"""Project-wide constants and metadata.

Physical units, sampling rates and label meanings follow the UCI
documentation shipped with the dataset (and the course task book).
"""

from __future__ import annotations

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parents[1]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
CACHE_DIR = PROJECT_ROOT / "data" / "cache"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

MODELS_DIR = OUTPUT_ROOT / "models"
FEATURES_DIR = OUTPUT_ROOT / "features"
PREDICTIONS_DIR = OUTPUT_ROOT / "predictions"
METRICS_DIR = OUTPUT_ROOT / "metrics"
ANALYSIS_DIR = OUTPUT_ROOT / "analysis"
ALARMS_DIR = OUTPUT_ROOT / "alarms"
CAUSAL_DIR = OUTPUT_ROOT / "causal"
BENCHMARK_DIR = OUTPUT_ROOT / "benchmark"
PERTURBATION_DIR = OUTPUT_ROOT / "perturbations"
FIGURES_DIR = OUTPUT_ROOT / "figures"
FREEZE_DIR = OUTPUT_ROOT / "freeze"

CONFIG_DIR = PROJECT_ROOT / "configs"

# The 14 measured channels of the basic task.  CE, CP and SE are virtual
# efficiency/power quantities and are intentionally excluded from B0.
CHANNELS = [
    "PS1",
    "PS2",
    "PS3",
    "PS4",
    "PS5",
    "PS6",
    "EPS1",
    "FS1",
    "FS2",
    "TS1",
    "TS2",
    "TS3",
    "TS4",
    "VS1",
]

SIGNAL_INFO = {
    "PS1": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "PS2": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "PS3": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "PS4": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "PS5": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "PS6": {"fs": 100, "unit": "bar", "group": "压力", "physical": "压力"},
    "EPS1": {"fs": 100, "unit": "W", "group": "功率", "physical": "电机功率"},
    "FS1": {"fs": 10, "unit": "L/min", "group": "流量", "physical": "体积流量"},
    "FS2": {"fs": 10, "unit": "L/min", "group": "流量", "physical": "体积流量"},
    "TS1": {"fs": 1, "unit": "°C", "group": "温度", "physical": "温度"},
    "TS2": {"fs": 1, "unit": "°C", "group": "温度", "physical": "温度"},
    "TS3": {"fs": 1, "unit": "°C", "group": "温度", "physical": "温度"},
    "TS4": {"fs": 1, "unit": "°C", "group": "温度", "physical": "温度"},
    "VS1": {"fs": 1, "unit": "mm/s", "group": "振动", "physical": "振动速度指标"},
}

CHANNEL_INDEX = {channel: i for i, channel in enumerate(CHANNELS)}

# Component order is fixed for all outputs.
COMPONENTS = ["cooler", "valve", "pump", "accumulator"]
COMPONENT_CN = {
    "cooler": "冷却器",
    "valve": "阀",
    "pump": "泵",
    "accumulator": "蓄能器",
}

# Severity-ordered label values (normal first for easy reading of tables).
LEVELS = {
    "cooler": [100, 20, 3],
    "valve": [100, 90, 80, 73],
    "pump": [0, 1, 2],
    "accumulator": [130, 115, 100, 90],
}
LEVEL_CN = {
    "cooler": {100: "全效率", 20: "效率下降", 3: "接近完全失效"},
    "valve": {100: "最佳切换", 90: "轻微滞后", 80: "严重滞后", 73: "接近完全失效"},
    "pump": {0: "无内泄漏", 1: "轻微内泄漏", 2: "严重内泄漏"},
    "accumulator": {
        130: "最佳压力",
        115: "轻度下降",
        100: "严重下降",
        90: "接近完全失效",
    },
}
NORMAL_LEVELS = {"cooler": 100, "valve": 100, "pump": 0, "accumulator": 130}
HEALTHY_COMBO = (100, 100, 0, 130)

BUDGETS = [10, 30, 60]
FEATURE_STATS = ["mean", "std", "min", "max", "rms", "trend"]

CONDITION_ORDER = ["original", "noise005", "noise010", "mask_fs1", "mask_fs1_fs2"]
CONDITION_INFO = {
    "original": {
        "display": "原始输入",
        "noise_factor": 0.0,
        "masked_channels": [],
        "quality": "complete",
    },
    "noise005": {
        "display": "0.05σ 高斯噪声",
        "noise_factor": 0.05,
        "masked_channels": [],
        "quality": "noise:0.05sigma",
    },
    "noise010": {
        "display": "0.10σ 高斯噪声",
        "noise_factor": 0.10,
        "masked_channels": [],
        "quality": "noise:0.10sigma",
    },
    "mask_fs1": {
        "display": "屏蔽 FS1",
        "noise_factor": 0.0,
        "masked_channels": ["FS1"],
        "quality": "masked:FS1",
    },
    "mask_fs1_fs2": {
        "display": "屏蔽 FS1+FS2",
        "noise_factor": 0.0,
        "masked_channels": ["FS1", "FS2"],
        "quality": "masked:FS1;FS2",
    },
}

SEED = 2026
EXPECTED_CYCLES = 2205
EXPECTED_GROUPS = 144
EXPECTED_SPLIT_SIZES = {"train": 86, "val": 29, "test": 29}
EXPECTED_SPLIT_CYCLES = {"train": 1128, "val": 518, "test": 559}
EXPECTED_HEALTHY_CYCLES = 21

UCI_DATASET = {
    "name": "Condition monitoring of hydraulic systems",
    "repository": "UCI Machine Learning Repository",
    "doi": "10.24432/C5CW21",
    "url": "https://doi.org/10.24432/C5CW21",
    "archive_url": "https://archive.ics.uci.edu/static/public/447/condition+monitoring+of+hydraulic+systems.zip",
    "license": "CC BY 4.0",
    "creator": "Nikolai Helwig, ZeMA gGmbH",
    "year": "2018",
}

SIGNAL_FILES = [f"{channel}.txt" for channel in CHANNELS]
PROFILE_FILE = "profile.txt"
