#!/usr/bin/env python
"""Merge B0/B1/B2 test metrics into the final comparison tables.

Run this after member B has produced frozen B1/B2 test metrics.  Missing
schemes remain visibly marked as pending; no values are fabricated.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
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
        "缺失方案显示为空；没有用占位数字代替真实结果。",
    ]
    (args.output_dir / f"comparison_{args.split}.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(f"Written comparison tables under {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
