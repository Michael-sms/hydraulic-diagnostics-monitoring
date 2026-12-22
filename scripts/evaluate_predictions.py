#!/usr/bin/env python
"""Evaluate frozen B1/B2 (or any external scheme) prediction tables.

This is the handoff bridge for member B's schemes.  It applies the same
metrics, alarm state machine and split checks as the B0 evaluator, but reads
predictions instead of training a model.  A test-split run requires an
explicit freeze record and all five input conditions; a marker prevents an
accidental second final test.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.alarms import ALARM_TIMES
from hydraulic_diag.constants import (
    ALARMS_DIR,
    COMPONENTS,
    CONDITION_ORDER,
    FREEZE_DIR,
    LEVELS,
    METRICS_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
)
from hydraulic_diag.data import load_manifest
from hydraulic_diag.evaluation import (
    alarm_records_dataframe,
    check_prediction_coverage,
    evaluate_predictions,
)
from hydraulic_diag.utils import (
    environment_info,
    git_commit,
    now_iso,
    read_json,
    sha256_file,
    write_json,
)


def _safe_scheme(scheme: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", scheme):
        raise SystemExit("scheme must be a simple identifier such as B1 or B2")
    return scheme


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--scheme", type=str, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(ALARM_TIMES))
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--freeze-record", type=Path, default=None)
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--rerun-final-test", action="store_true")
    args = parser.parse_args()
    scheme = _safe_scheme(args.scheme)
    started = time.perf_counter()
    started_wall = now_iso()

    if args.split == "test":
        if not args.final_test:
            raise SystemExit(
                "Refusing test evaluation without --final-test. "
                "Freeze the scheme first and pass --freeze-record."
            )
        if args.freeze_record is None:
            raise SystemExit(
                "Final test evaluation requires --freeze-record (a JSON record "
                "that documents the frozen scheme configuration/model)."
            )
        if not args.freeze_record.exists():
            raise SystemExit(f"Freeze record not found: {args.freeze_record}")
        if sorted(args.budgets) != list(ALARM_TIMES):
            raise SystemExit("Final test evaluation requires budgets 10, 30, 60")
        conditions = args.conditions or list(CONDITION_ORDER)
        if list(conditions) != list(CONDITION_ORDER):
            raise SystemExit(
                "Final test evaluation requires all five conditions: "
                + ", ".join(CONDITION_ORDER)
            )
        marker_path = FREEZE_DIR / f"{scheme.lower()}_test_run.json"
        if marker_path.exists() and not args.rerun_final_test:
            raise SystemExit(
                f"Processed final test already recorded at {marker_path}. "
                "Refusing a second run without --rerun-final-test."
            )
    else:
        conditions = args.conditions
        marker_path = None
        if args.final_test:
            raise SystemExit("--final-test is only valid with --split test")

    if not args.predictions.exists():
        raise SystemExit(f"Predictions file not found: {args.predictions}")
    manifest = load_manifest(args.manifest)
    predictions = pd.read_csv(args.predictions)
    if "condition" not in predictions.columns:
        raise SystemExit("predictions must contain a condition column")
    if conditions is None:
        conditions = list(pd.unique(predictions["condition"]))
    # Enforce the shared condition vocabulary.
    unknown = [c for c in conditions if c not in CONDITION_ORDER]
    if unknown:
        raise SystemExit(
            f"unknown conditions {unknown}; expected one of {CONDITION_ORDER}"
        )
    predictions = predictions.loc[predictions["condition"].isin(conditions)].copy()
    predictions["split"] = args.split
    predictions["scheme"] = scheme
    for component in COMPONENTS:
        allowed = set(LEVELS[component])
        observed = set(predictions[f"pred_{component}"].astype(int).unique())
        if not observed.issubset(allowed):
            raise SystemExit(
                f"{component}: unexpected predicted labels {sorted(observed - allowed)}"
            )
    budgets = [int(b) for b in args.budgets]
    check_prediction_coverage(
        predictions,
        manifest,
        split=args.split,
        budgets=budgets,
        conditions=conditions,
    )
    metrics, alarms_by_condition = evaluate_predictions(
        predictions=predictions,
        manifest=manifest,
        split=args.split,
        budgets=budgets,
        conditions=conditions,
        scheme=scheme,
    )

    predictions_path = PREDICTIONS_DIR / f"predictions_{scheme.lower()}_{args.split}.csv"
    metrics_path = METRICS_DIR / f"metrics_{scheme.lower()}_{args.split}.json"
    alarms_path = ALARMS_DIR / f"alarms_{scheme.lower()}_{args.split}.json"
    alarms_csv_path = ALARMS_DIR / f"alarms_{scheme.lower()}_{args.split}.csv"
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")
    freeze = read_json(args.freeze_record) if args.freeze_record else None
    freeze_hash = sha256_file(args.freeze_record) if args.freeze_record else None
    data_version_path = PROCESSED_DIR / "data_version.json"
    run_meta = {
        "scheme": scheme,
        "split": args.split,
        "started_at": started_wall,
        "finished_at": now_iso(),
        "duration_seconds": time.perf_counter() - started,
        "input_predictions_file": str(args.predictions),
        "input_predictions_sha256": sha256_file(args.predictions),
        "standardized_predictions_file": str(
            predictions_path.relative_to(PROJECT_ROOT)
        ),
        "freeze_record_path": str(args.freeze_record) if args.freeze_record else None,
        "freeze_record_sha256": freeze_hash,
        "freeze_record": freeze,
        "manifest_sha256": sha256_file(args.manifest),
        "budgets": budgets,
        "conditions": conditions,
        "n_cycles": int(
            manifest.loc[manifest["split"] == args.split, "cycle_id"].nunique()
        ),
        "environment": environment_info(),
        "git_commit": git_commit(PROJECT_ROOT),
        "data_version": read_json(data_version_path) if data_version_path.exists() else None,
        "alarm_rule": (
            "non-normal candidate; formal alarm once per component when the same "
            "non-normal grade appears at two consecutive output times (10->30 or "
            "30->60 s); first time recorded in source-cycle seconds"
        ),
        "test_labels_used": args.split == "test",
        "notes": [
            "Metrics and alarm state use the same code path as B0.",
            "Predictions must contain all requested conditions, budgets and split cycles.",
            "For final test, the scheme must be selected on validation and frozen before this run.",
        ],
    }
    write_json(metrics_path, {"meta": run_meta, "metrics": metrics})
    alarms_payload = {
        "meta": {
            "scheme": scheme,
            "split": args.split,
            "budgets": budgets,
            "conditions": conditions,
            "alarm_rule": run_meta["alarm_rule"],
            "created_at": now_iso(),
            "freeze_record_sha256": freeze_hash,
        },
        "by_condition": alarms_by_condition,
    }
    write_json(alarms_path, alarms_payload)
    alarm_records_dataframe(alarms_by_condition).to_csv(
        alarms_csv_path, index=False, encoding="utf-8-sig"
    )
    if args.split == "test":
        previous_count = 0
        if marker_path.exists():
            previous_count = int(
                read_json(marker_path).get("test_evaluations_recorded", 0)
            )
        write_json(
            marker_path,
            {
                "scheme": scheme,
                "test_evaluation_finished_at": now_iso(),
                "freeze_record": str(args.freeze_record),
                "freeze_record_sha256": freeze_hash,
                "metrics_sha256": sha256_file(metrics_path),
                "alarms_sha256": sha256_file(alarms_path),
                "predictions_sha256": sha256_file(predictions_path),
                "test_evaluations_recorded": previous_count + 1,
            },
        )
    print(f"Predictions: {predictions_path}")
    print(f"Metrics:     {metrics_path}")
    print(f"Alarms:      {alarms_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
