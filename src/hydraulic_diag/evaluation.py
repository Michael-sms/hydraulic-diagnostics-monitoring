"""Compose prediction tables into the contract metrics and alarm outputs."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from .alarms import ALARM_TIMES, alarm_metrics, generate_alarms
from .constants import COMPONENTS, CONDITION_INFO
from .metrics import (
    evaluate_anomaly,
    evaluate_diagnosis,
    evaluate_healthy_combo,
)


PREDICTION_COLUMNS = [
    "scheme",
    "split",
    "condition",
    "budget",
    "cycle_id",
    "input_quality",
    "missing_channels",
    *[f"pred_{component}" for component in COMPONENTS],
    *[f"score_{component}" for component in COMPONENTS],
]


def check_prediction_coverage(
    predictions: pd.DataFrame,
    manifest: pd.DataFrame,
    split: str,
    budgets: Sequence[int] = ALARM_TIMES,
    conditions: Sequence[str] | None = None,
) -> None:
    required = {
        "cycle_id",
        "budget",
        "condition",
        "split",
        *[f"pred_{component}" for component in COMPONENTS],
    }
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions lack columns: {sorted(missing)}")
    expected_cycles = set(
        manifest.loc[manifest["split"] == split, "cycle_id"].astype(int).tolist()
    )
    if not expected_cycles:
        raise ValueError(f"manifest has no cycles for split {split!r}")
    if conditions is None:
        conditions = list(predictions["condition"].dropna().unique())
    else:
        conditions = list(conditions)
    extra_conditions = set(predictions["condition"].dropna().unique()) - set(conditions)
    if extra_conditions:
        raise ValueError(f"unexpected conditions in predictions: {sorted(extra_conditions)}")
    for condition in conditions:
        cond = predictions.loc[predictions["condition"] == condition]
        if cond.empty:
            raise ValueError(f"no rows for condition {condition!r}")
        for budget in budgets:
            rows = cond.loc[cond["budget"].astype(int) == int(budget)]
            cycle_ids = rows["cycle_id"].astype(int)
            if cycle_ids.duplicated().any():
                raise ValueError(
                    f"duplicate cycle rows for {condition}/{budget}s"
                )
            if set(cycle_ids) != expected_cycles:
                missing_cycles = sorted(expected_cycles - set(cycle_ids))
                extra_cycles = sorted(set(cycle_ids) - expected_cycles)
                raise ValueError(
                    f"{condition}/{budget}s does not cover split {split}: "
                    f"missing={missing_cycles[:5]} extra={extra_cycles[:5]}"
                )
        # All alarm times are required for the alarm state machine.
        present_budgets = set(cond["budget"].astype(int).unique())
        missing_alarm_budgets = set(ALARM_TIMES) - present_budgets
        if missing_alarm_budgets:
            raise ValueError(
                f"condition {condition!r} lacks alarm budgets {sorted(missing_alarm_budgets)}"
            )


def attach_truth(predictions: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    truth_columns = [
        "cycle_id",
        *COMPONENTS,
        "stable",
        "group_id",
        "group_code",
        "split",
        "is_healthy_combo",
    ]
    truth = manifest[truth_columns].copy()
    truth = truth.rename(columns={component: f"true_{component}" for component in COMPONENTS})
    # The prediction table already has its own "split" column; keep that one.
    truth = truth.drop(columns=["split"])
    merged = predictions.merge(truth, on="cycle_id", how="left", validate="many_to_one")
    if merged[[f"true_{component}" for component in COMPONENTS]].isna().any().any():
        raise ValueError("some prediction cycle_ids are absent from the manifest")
    return merged


def evaluate_predictions(
    predictions: pd.DataFrame,
    manifest: pd.DataFrame,
    split: str,
    budgets: Sequence[int] = ALARM_TIMES,
    conditions: Sequence[str] | None = None,
    scheme: str | None = None,
) -> tuple[dict, dict]:
    """Return (metrics_by_condition, alarms_by_condition)."""
    budgets = tuple(int(b) for b in budgets)
    check_prediction_coverage(
        predictions, manifest, split=split, budgets=budgets, conditions=conditions
    )
    if conditions is None:
        conditions = list(predictions["condition"].dropna().unique())
    merged = attach_truth(predictions, manifest)
    split_cycles = set(
        manifest.loc[manifest["split"] == split, "cycle_id"].astype(int).tolist()
    )
    metrics: dict = {}
    alarms_by_condition: dict = {}

    for condition in conditions:
        pcond = predictions.loc[predictions["condition"] == condition].copy()
        mcond = merged.loc[merged["condition"] == condition].copy()
        if scheme is not None:
            mcond["scheme"] = scheme

        alarms = generate_alarms(pcond, budgets=ALARM_TIMES)
        alarms_by_condition[condition] = alarms
        alarm_scores = alarm_metrics(
            alarms, manifest, cycle_ids=split_cycles, budgets=ALARM_TIMES
        )
        block = {
            "condition": condition,
            "display": CONDITION_INFO.get(condition, {}).get("display", condition),
            "quality": CONDITION_INFO.get(condition, {}).get("quality", None),
            "n_cycles": int(
                mcond.loc[mcond["budget"].astype(int) == budgets[0], "cycle_id"].nunique()
            ),
            "diagnosis": evaluate_diagnosis(mcond, budgets),
            "anomaly_localization": evaluate_anomaly(mcond, budgets),
            "healthy_combo": evaluate_healthy_combo(mcond, budgets),
            "alarm_metrics": alarm_scores,
        }
        stability = {}
        for stable_value in (0, 1):
            stable_ids = set(
                manifest.loc[
                    (manifest["split"] == split) & (manifest["stable"] == stable_value),
                    "cycle_id",
                ].astype(int)
            )
            stable_m = mcond.loc[mcond["cycle_id"].isin(stable_ids)].copy()
            stable_alarms = [
                record
                for record in alarms
                if int(record["cycle_id"]) in stable_ids
            ]
            stability[str(stable_value)] = {
                "stable_flag": int(stable_value),
                "n_cycles": int(len(stable_ids)),
                "diagnosis": evaluate_diagnosis(stable_m, budgets)
                if not stable_m.empty
                else {},
                "anomaly_localization": evaluate_anomaly(stable_m, budgets)
                if not stable_m.empty
                else {},
                "healthy_combo": evaluate_healthy_combo(stable_m, budgets)
                if not stable_m.empty
                else {},
                "alarm_metrics": alarm_metrics(
                    stable_alarms, manifest, cycle_ids=stable_ids, budgets=ALARM_TIMES
                ),
            }
        block["stability"] = stability
        metrics[condition] = block
    return metrics, alarms_by_condition


def alarm_records_dataframe(
    alarms_by_condition: dict[str, list[dict]],
) -> pd.DataFrame:
    rows = []
    for condition, records in alarms_by_condition.items():
        for record in records:
            rows.append(
                {
                    "condition": condition,
                    "cycle_id": int(record["cycle_id"]),
                    "component": record["component"],
                    "first_alarm_time": int(record["first_alarm_time"]),
                    "grade_at_first_alarm": int(record["grade_at_first_alarm"]),
                    "score_at_first_alarm": record.get("score_at_first_alarm"),
                    "final_grade": int(record["final_grade"]),
                    "n_updates": len(record.get("updates", [])),
                }
            )
    columns = [
        "condition",
        "cycle_id",
        "component",
        "first_alarm_time",
        "grade_at_first_alarm",
        "score_at_first_alarm",
        "final_grade",
        "n_updates",
    ]
    return pd.DataFrame(rows, columns=columns)
