#!/usr/bin/env python
"""Pick five diverse validation error cases for member B's case analysis."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import ANALYSIS_DIR, COMPONENTS, PREDICTIONS_DIR
from hydraulic_diag.data import load_manifest
from hydraulic_diag.evaluation import attach_truth


CASE_IDS = [7, 215, 560, 673, 2]


def main() -> int:
    manifest = load_manifest()
    predictions = pd.read_csv(PREDICTIONS_DIR / "predictions_b0_val.csv")
    predictions = predictions.loc[
        (predictions["condition"] == "original") & (predictions["budget"] == 60)
    ].copy()
    merged = attach_truth(predictions, manifest)
    selected = merged.loc[merged["cycle_id"].isin(CASE_IDS)].copy()
    selected = selected.sort_values("cycle_id")
    detail = []
    for _, row in selected.iterrows():
        errors = []
        for component in COMPONENTS:
            true_value = int(row[f"true_{component}"])
            pred_value = int(row[f"pred_{component}"])
            if true_value != pred_value:
                errors.append(f"{component}:{true_value}->{pred_value}")
        detail.append(";".join(errors))
    selected["error_detail"] = detail
    columns = [
        "cycle_id",
        "stable",
        "group_id",
        *[f"true_{component}" for component in COMPONENTS],
        *[f"pred_{component}" for component in COMPONENTS],
        *[f"score_{component}" for component in COMPONENTS],
        "error_detail",
    ]
    selected[columns].to_csv(
        ANALYSIS_DIR / "recommended_cases_val.csv",
        index=False,
        encoding="utf-8-sig",
    )
    notes = {
        7: "stable=1；冷却器、阀、蓄能器同时出错，适合说明未稳定周期和复合诊断失败。",
        215: "stable=0；阀 73 被判成最优 100，蓄能器 130 被判成 115，适合说明严重阀状态被误判。",
        560: "stable=0；仅泵 0→1，结合 FS1 屏蔽实验分析泵对 FS1 的依赖。",
        673: "stable=0；仅蓄能器 90→100，适合分析蓄能器等级相邻混淆。",
        2: "stable=1；仅冷却器 3→100，适合对比测试集冷却器高分的组合差异。",
    }
    lines = [
        "# 推荐的验证集错误候选（供乙选取至少 5 个案例）",
        "",
        "这些都是 B0 在 60 s 原始输入下的验证集错误；测试集没有用于挑选。",
        "",
        "| 周期 | stable | 真值→预测 | 说明 |",
        "|---|---|---|---|",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {int(row['cycle_id'])} | {int(row['stable'])} | "
            f"{row['error_detail']} | {notes.get(int(row['cycle_id']), '')} |"
        )
    lines.extend(
        [
            "",
            "完整逐部件真值、预测、置信度和组信息见 `recommended_cases_val.csv`；"
            "原始信号图与证据由乙/丙在报告中补充。",
        ]
    )
    (ANALYSIS_DIR / "recommended_cases_val.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(selected[["cycle_id", "stable", "error_detail"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

