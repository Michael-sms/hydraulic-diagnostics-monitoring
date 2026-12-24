#!/usr/bin/env python
"""Merge validation or formal test metrics into B0/B1/B2 comparison tables."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    BUDGETS,
    CONDITION_INFO,
    CONDITION_ORDER,
    METRICS_DIR,
)
from hydraulic_diag.utils import read_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemes", nargs="+", default=["B0", "B1", "B2"])
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs" / "comparisons"
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    loaded = {}
    for scheme in args.schemes:
        path = METRICS_DIR / f"metrics_{scheme.lower()}_{args.split}.json"
        loaded[scheme] = read_json(path) if path.exists() else None

    main_rows = []
    for scheme in args.schemes:
        payload = loaded[scheme]
        if payload is None:
            main_rows.append(
                [scheme, "待补", "待补", "待补", "待补", "待补", "待补"]
            )
            continue
        metrics = payload["metrics"]["original"]
        d60 = metrics["diagnosis"]["60"]
        alarm = metrics["alarm_metrics"]
        healthy = metrics["healthy_combo"]["60"]
        main_rows.append(
            [
                scheme,
                d60["average_macro_f1"],
                d60["strict_joint_accuracy"],
                metrics["anomaly_localization"]["60"]["f1"],
                alarm["f1"],
                alarm["alarm_grade_accuracy"],
                f"{healthy['cycles_with_any_false_alarm']}/{healthy['n_healthy_cycles']}",
            ]
        )
    main_frame = pd.DataFrame(
        main_rows,
        columns=[
            "scheme",
            "average_macro_f1",
            "strict_joint_accuracy",
            "anomaly_f1",
            "alarm_f1",
            "alarm_grade_accuracy",
            "healthy_combo_false_alarm_cycles",
        ],
    )
    main_frame.to_csv(
        args.output_dir / f"comparison_main_{args.split}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    condition_rows = []
    for condition in CONDITION_ORDER:
        row = {"condition": condition, "display": CONDITION_INFO[condition]["display"]}
        for scheme in args.schemes:
            payload = loaded[scheme]
            if payload is None or condition not in payload["metrics"]:
                row[scheme] = ""
            else:
                row[scheme] = payload["metrics"][condition]["diagnosis"]["60"][
                    "average_macro_f1"
                ]
        condition_rows.append(row)
    condition_frame = pd.DataFrame(condition_rows)
    condition_frame.to_csv(
        args.output_dir / f"comparison_conditions_{args.split}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    budget_rows = []
    stability_rows = []
    for scheme, payload in loaded.items():
        original = payload["metrics"]["original"] if payload else {}
        for budget in BUDGETS:
            diagnosis = original.get("diagnosis", {}).get(str(budget), {})
            budget_rows.append({
                "scheme": scheme,
                "budget": budget,
                "average_macro_f1": diagnosis.get("average_macro_f1", ""),
                "strict_joint_accuracy": diagnosis.get("strict_joint_accuracy", ""),
            })
        for stable in ("0", "1"):
            stratum = original.get("stability", {}).get(stable, {})
            diagnosis = stratum.get("diagnosis", {}).get("60", {})
            stability_rows.append({
                "scheme": scheme,
                "stable": stable,
                "n_cycles": stratum.get("n_cycles", ""),
                "average_macro_f1": diagnosis.get("average_macro_f1", ""),
                "strict_joint_accuracy": diagnosis.get("strict_joint_accuracy", ""),
            })
    budget_frame = pd.DataFrame(budget_rows)
    stability_frame = pd.DataFrame(stability_rows)
    for label, frame in [("budgets", budget_frame), ("stability", stability_frame)]:
        frame.to_csv(
            args.output_dir / f"comparison_{label}_{args.split}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    lines = [
        f"# B0/B1/B2 对照（{args.split}）",
        "",
        "## 60 s 主结果",
        "",
        main_frame.to_markdown(index=False),
        "",
        "## 五条件 60 s 平均 Macro-F1",
        "",
        condition_frame.to_markdown(index=False),
        "",
        "## 原始输入三种观测时长",
        "",
        budget_frame.to_markdown(index=False),
        "",
        "## 原始输入 60 s 稳定性分层",
        "",
        stability_frame.to_markdown(index=False),
        "",
        "空白单元格表示暂无结果。",
    ]
    (args.output_dir / f"comparison_{args.split}.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Written comparison tables under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
