"""Reference alarm state machine and alarm-level evaluation.

Rule (task book section 6.3):
* A non-normal diagnosis at an output time is an abnormal candidate.
* A formal alarm is issued once per (cycle, component) when the same component
  has the *same non-normal grade* at two consecutive output times (10->30 s or
  30->60 s).
* The first formal alarm time is the source-cycle time (30 s or 60 s), never
  wall-clock time.  Later grade changes are recorded as updates but do not
  create a second alarm.
* State is reset at every cycle boundary.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import pandas as pd

from .constants import COMPONENTS, NORMAL_LEVELS

ALARM_TIMES = (10, 30, 60)


def _validate_predictions(
    predictions: pd.DataFrame,
    budgets: Sequence[int] = ALARM_TIMES,
) -> None:
    required = {"cycle_id", "budget"}
    for component in COMPONENTS:
        required.add(f"pred_{component}")
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions lack required columns: {sorted(missing)}")
    budgets_present = set(predictions["budget"].astype(int).unique())
    if not set(int(b) for b in budgets).issubset(budgets_present):
        raise ValueError(
            f"predictions must contain all alarm times {tuple(budgets)}; "
            f"found {sorted(budgets_present)}"
        )
    if predictions.duplicated(["cycle_id", "budget"]).any():
        raise ValueError("duplicate (cycle_id, budget) rows in predictions")


def _score_or_none(row: pd.Series, component: str):
    if f"score_{component}" in row.index and pd.notna(row[f"score_{component}"]):
        return float(row[f"score_{component}"])
    return None


def generate_alarms(
    predictions: pd.DataFrame,
    budgets: Sequence[int] = ALARM_TIMES,
) -> list[dict]:
    """Generate formal alarm records for every cycle with an alarm.

    ``predictions`` contains one row per (cycle, budget) for a single
    condition/scheme.  It must contain the 10, 30 and 60 s outputs.
    """
    _validate_predictions(predictions, budgets)
    budgets = tuple(sorted(int(b) for b in budgets))
    records: list[dict] = []

    for cycle_id, cycle_df in predictions.groupby("cycle_id", sort=True):
        by_budget = {int(row["budget"]): row for _, row in cycle_df.iterrows()}
        for component in COMPONENTS:
            previous_label: int | None = None
            alerted = False
            alarm: dict | None = None
            latest_grade: int | None = None
            history = []
            updates = []
            for time in budgets:
                if time not in by_budget:
                    raise ValueError(
                        f"cycle {cycle_id}: missing {time}s prediction"
                    )
                row = by_budget[time]
                label = int(row[f"pred_{component}"])
                score = _score_or_none(row, component)
                candidate = label != NORMAL_LEVELS[component]
                history.append(
                    {
                        "time": time,
                        "predicted_grade": label,
                        "score": score,
                        "candidate": bool(candidate),
                    }
                )
                if (
                    not alerted
                    and candidate
                    and previous_label is not None
                    and label == previous_label
                ):
                    alerted = True
                    latest_grade = label
                    alarm = {
                        "cycle_id": int(cycle_id),
                        "component": component,
                        "first_alarm_time": int(time),
                        "grade_at_first_alarm": int(label),
                        "score_at_first_alarm": score,
                        "final_grade": int(label),
                        "updates": updates,
                        "prediction_history": history.copy(),
                        "normal_grade": int(NORMAL_LEVELS[component]),
                    }
                elif alerted and alarm is not None and time > alarm["first_alarm_time"]:
                    if label != latest_grade:
                        updates.append(
                            {
                                "time": int(time),
                                "grade": int(label),
                                "score": score,
                                "type": "grade_update",
                            }
                        )
                        latest_grade = label
                previous_label = label
            if alarm is not None:
                alarm["final_grade"] = int(history[-1]["predicted_grade"])
                # Ensure history includes all output times even if the alarm
                # was issued before the last observation.
                alarm["prediction_history"] = history
                records.append(alarm)
    return records


def generate_alarms_for_conditions(
    predictions: pd.DataFrame,
    condition_column: str = "condition",
) -> dict[str, list[dict]]:
    if condition_column not in predictions.columns:
        raise ValueError(f"missing condition column {condition_column!r}")
    result = {}
    for condition, subset in predictions.groupby(condition_column, sort=False):
        result[str(condition)] = generate_alarms(subset)
    return result


def _counts(y_true_abnormal, y_pred_alarm) -> dict:
    tp = int((y_true_abnormal & y_pred_alarm).sum())
    fp = int((~y_true_abnormal & y_pred_alarm).sum())
    fn = int((y_true_abnormal & ~y_pred_alarm).sum())
    tn = int((~y_true_abnormal & ~y_pred_alarm).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "healthy_component_false_alarm_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
    }


def alarm_metrics(
    alarms: Iterable[dict],
    manifest: pd.DataFrame,
    cycle_ids: Iterable[int] | None = None,
    budgets: Sequence[int] = ALARM_TIMES,
) -> dict:
    """Score formal alarms on (cycle, component) pairs.

    A pair is predicted abnormal if a formal alarm was issued.  The alarm
    state machine is deterministic and per-cycle; this function only compares
    its output with the manifest labels.
    """
    if not isinstance(alarms, list):
        alarms = list(alarms)
    lookup = {
        (int(record["cycle_id"]), str(record["component"])): record
        for record in alarms
    }
    if cycle_ids is None:
        cycle_subset = manifest.copy()
    else:
        cycle_ids = [int(c) for c in cycle_ids]
        cycle_subset = manifest.loc[manifest["cycle_id"].isin(cycle_ids)].copy()

    rows = []
    for _, cycle in cycle_subset.iterrows():
        cycle_id = int(cycle["cycle_id"])
        for component in COMPONENTS:
            true_label = int(cycle[component])
            true_abnormal = true_label != NORMAL_LEVELS[component]
            record = lookup.get((cycle_id, component))
            rows.append(
                {
                    "cycle_id": cycle_id,
                    "component": component,
                    "true_label": true_label,
                    "true_abnormal": bool(true_abnormal),
                    "alarmed": record is not None,
                    "first_alarm_time": (
                        int(record["first_alarm_time"]) if record else None
                    ),
                    "grade_at_first_alarm": (
                        int(record["grade_at_first_alarm"]) if record else None
                    ),
                }
            )
    pairs = pd.DataFrame(rows)
    y_true = pairs["true_abnormal"].to_numpy(dtype=bool)
    y_alarm = pairs["alarmed"].to_numpy(dtype=bool)
    overall = _counts(y_true, y_alarm)

    # Grade accuracy is evaluated on formal alarms, independently of location.
    alarm_pairs = pairs.loc[pairs["alarmed"]].copy()
    if len(alarm_pairs):
        grade_correct = (
            alarm_pairs["grade_at_first_alarm"].to_numpy(dtype=int)
            == alarm_pairs["true_label"].to_numpy(dtype=int)
        )
        grade_accuracy_all = float(grade_correct.mean())
        true_abnormal_alarm_pairs = alarm_pairs.loc[alarm_pairs["true_abnormal"]]
        if len(true_abnormal_alarm_pairs):
            grade_accuracy_location_correct = float(
                (
                    true_abnormal_alarm_pairs["grade_at_first_alarm"].to_numpy(dtype=int)
                    == true_abnormal_alarm_pairs["true_label"].to_numpy(dtype=int)
                ).mean()
            )
        else:
            grade_accuracy_location_correct = 0.0
    else:
        grade_accuracy_all = 0.0
        grade_accuracy_location_correct = 0.0

    # Correct alarms: location-correct and grade-correct.
    correct = pairs.loc[
        pairs["alarmed"]
        & pairs["true_abnormal"]
        & (pairs["grade_at_first_alarm"] == pairs["true_label"])
    ]
    correct_by_time = {
        str(time): int((correct["first_alarm_time"] == int(time)).sum())
        for time in budgets
    }
    all_by_time = {
        str(time): int((pairs["first_alarm_time"] == int(time)).sum())
        for time in budgets
    }
    by_component = {}
    for component in COMPONENTS:
        part = pairs.loc[pairs["component"] == component]
        if part.empty:
            by_component[component] = {
                "n_pairs": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "tn": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "healthy_component_false_alarm_rate": 0.0,
                "missed_abnormal_pairs": 0,
                "n_formal_alarms": 0,
            }
            continue
        counts = _counts(
            part["true_abnormal"].to_numpy(dtype=bool),
            part["alarmed"].to_numpy(dtype=bool),
        )
        counts["n_pairs"] = int(len(part))
        counts["missed_abnormal_pairs"] = int(
            (part["true_abnormal"] & ~part["alarmed"]).sum()
        )
        counts["n_formal_alarms"] = int(part["alarmed"].sum())
        by_component[component] = counts

    return {
        **overall,
        "n_cycles": int(len(cycle_subset)),
        "n_pairs": int(len(pairs)),
        "true_abnormal_pairs": int(y_true.sum()),
        "true_normal_pairs": int((~y_true).sum()),
        "n_formal_alarms": int(pairs["alarmed"].sum()),
        "n_formal_alarms_in_input": int(len(alarms)),
        "missed_abnormal_pairs": int(overall["fn"]),
        "correct_abnormal_pairs": int(overall["tp"]),
        "alarm_grade_accuracy": grade_accuracy_all,
        "alarm_grade_accuracy_on_true_abnormal": grade_accuracy_location_correct,
        "correct_alarm_counts_by_time": correct_by_time,
        "all_alarm_counts_by_time": all_by_time,
        "by_component": by_component,
    }


def alarms_to_dataframe(alarms: Iterable[dict], condition: str | None = None) -> pd.DataFrame:
    rows = []
    for record in alarms:
        row = {
            "cycle_id": int(record["cycle_id"]),
            "component": record["component"],
            "first_alarm_time": int(record["first_alarm_time"]),
            "grade_at_first_alarm": int(record["grade_at_first_alarm"]),
            "score_at_first_alarm": record.get("score_at_first_alarm"),
            "final_grade": int(record["final_grade"]),
            "updates": len(record.get("updates", [])),
        }
        if condition is not None:
            row["condition"] = condition
        rows.append(row)
    return pd.DataFrame(rows)
