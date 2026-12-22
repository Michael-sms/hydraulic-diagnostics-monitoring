"""Diagnostic, anomaly-localisation and healthy-combination metrics."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)

from .constants import COMPONENTS, HEALTHY_COMBO, LEVELS, NORMAL_LEVELS


def _binary_counts(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = y_true.astype(bool)
    y_pred = y_pred.astype(bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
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


def evaluate_diagnosis_for_budget(
    frame: pd.DataFrame,
    budget: int,
    components: Sequence[str] = COMPONENTS,
) -> dict:
    subset = frame.loc[frame["budget"].astype(int) == int(budget)].copy()
    if subset.empty:
        raise ValueError(f"no predictions for budget {budget}")
    result: dict = {
        "budget_seconds": int(budget),
        "n_cycles": int(len(subset)),
        "components": {},
        "average_macro_f1": 0.0,
    }
    per_component_scores = []
    joint_correct = np.ones(len(subset), dtype=bool)
    for component in components:
        y_true = subset[f"true_{component}"].to_numpy(dtype=int)
        y_pred = subset[f"pred_{component}"].to_numpy(dtype=int)
        labels = list(LEVELS[component])
        macro_f1 = f1_score(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        recalls = recall_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        class_f1 = f1_score(
            y_true, y_pred, labels=labels, average=None, zero_division=0
        )
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        support = {str(level): int((y_true == level).sum()) for level in labels}
        result["components"][component] = {
            "labels": labels,
            "macro_f1": float(macro_f1),
            "per_class_recall": {
                str(level): float(value) for level, value in zip(labels, recalls)
            },
            "per_class_f1": {
                str(level): float(value) for level, value in zip(labels, class_f1)
            },
            "support": support,
            "n": int(len(y_true)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "confusion_matrix": matrix.tolist(),
            "confusion_matrix_orientation": "rows=true, columns=predicted; label order in labels",
        }
        per_component_scores.append(float(macro_f1))
        joint_correct &= y_pred == y_true
    result["average_macro_f1"] = float(np.mean(per_component_scores))
    result["strict_joint_accuracy"] = float(joint_correct.mean()) if len(subset) else 0.0
    return result


def evaluate_diagnosis(frame: pd.DataFrame, budgets: Sequence[int]) -> dict:
    return {
        str(int(budget)): evaluate_diagnosis_for_budget(frame, int(budget))
        for budget in budgets
    }


def evaluate_anomaly_for_budget(
    frame: pd.DataFrame,
    budget: int,
    components: Sequence[str] = COMPONENTS,
) -> dict:
    subset = frame.loc[frame["budget"].astype(int) == int(budget)].copy()
    if subset.empty:
        raise ValueError(f"no predictions for budget {budget}")
    true_parts = []
    pred_parts = []
    per_component = {}
    for component in components:
        y_true = (
            subset[f"true_{component}"].to_numpy(dtype=int)
            != NORMAL_LEVELS[component]
        )
        y_pred = (
            subset[f"pred_{component}"].to_numpy(dtype=int)
            != NORMAL_LEVELS[component]
        )
        true_parts.append(y_true)
        pred_parts.append(y_pred)
        per_component[component] = {
            **_binary_counts(y_true, y_pred),
            "n_pairs": int(len(y_true)),
        }
    y_true_all = np.concatenate(true_parts)
    y_pred_all = np.concatenate(pred_parts)
    overall = _binary_counts(y_true_all, y_pred_all)
    overall.update(
        {
            "budget_seconds": int(budget),
            "n_pairs": int(y_true_all.size),
            "true_abnormal_pairs": int(y_true_all.sum()),
            "true_normal_pairs": int((~y_true_all).sum()),
            "by_component": per_component,
        }
    )
    return overall


def evaluate_anomaly(frame: pd.DataFrame, budgets: Sequence[int]) -> dict:
    return {
        str(int(budget)): evaluate_anomaly_for_budget(frame, int(budget))
        for budget in budgets
    }


def evaluate_healthy_combo_for_budget(frame: pd.DataFrame, budget: int) -> dict:
    subset = frame.loc[frame["budget"].astype(int) == int(budget)].copy()
    healthy_mask = np.ones(len(subset), dtype=bool)
    for component, level in zip(COMPONENTS, HEALTHY_COMBO):
        healthy_mask &= subset[f"true_{component}"].to_numpy(dtype=int) == int(level)
    healthy = subset.loc[healthy_mask].copy()
    n_healthy = int(len(healthy))
    if n_healthy == 0:
        return {
            "budget_seconds": int(budget),
            "n_healthy_cycles": 0,
            "cycles_with_any_false_alarm": 0,
            "false_alarm_rate": None,
            "by_component_false_alarm_cycles": {
                component: 0 for component in COMPONENTS
            },
            "component_false_alarm_rate": {
                component: None for component in COMPONENTS
            },
        }
    any_false = np.zeros(n_healthy, dtype=bool)
    per_component_counts = {}
    for component in COMPONENTS:
        false = (
            healthy[f"pred_{component}"].to_numpy(dtype=int)
            != NORMAL_LEVELS[component]
        )
        per_component_counts[component] = int(false.sum())
        any_false |= false
    n_any = int(any_false.sum())
    return {
        "budget_seconds": int(budget),
        "n_healthy_cycles": n_healthy,
        "cycles_with_any_false_alarm": n_any,
        "false_alarm_rate": float(n_any / n_healthy),
        "by_component_false_alarm_cycles": per_component_counts,
        "component_false_alarm_rate": {
            component: float(count / n_healthy)
            for component, count in per_component_counts.items()
        },
    }


def evaluate_healthy_combo(frame: pd.DataFrame, budgets: Sequence[int]) -> dict:
    return {
        str(int(budget)): evaluate_healthy_combo_for_budget(frame, int(budget))
        for budget in budgets
    }

