from __future__ import annotations

import pandas as pd

from hydraulic_diag.constants import COMPONENTS, NORMAL_LEVELS
from hydraulic_diag.metrics import (
    evaluate_anomaly_for_budget,
    evaluate_diagnosis_for_budget,
    evaluate_healthy_combo_for_budget,
)


def make_frame(truth, prediction, budget=60):
    rows = []
    for i, (true_row, pred_row) in enumerate(zip(truth, prediction), start=1):
        row = {"cycle_id": i, "budget": budget}
        for component, value in zip(COMPONENTS, true_row):
            row[f"true_{component}"] = value
        for component, value in zip(COMPONENTS, pred_row):
            row[f"pred_{component}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def test_strict_joint_and_healthy_combo():
    healthy = tuple(NORMAL_LEVELS[c] for c in COMPONENTS)
    truth = [healthy, healthy, (100, 90, 0, 130)]
    prediction = [healthy, (100, 90, 0, 130), (100, 90, 0, 130)]
    frame = make_frame(truth, prediction)
    diagnosis = evaluate_diagnosis_for_budget(frame, 60)
    assert diagnosis["strict_joint_accuracy"] == 2 / 3
    assert diagnosis["average_macro_f1"] > 0
    healthy_combo = evaluate_healthy_combo_for_budget(frame, 60)
    assert healthy_combo["n_healthy_cycles"] == 2
    assert healthy_combo["cycles_with_any_false_alarm"] == 1
    assert healthy_combo["false_alarm_rate"] == 0.5


def test_anomaly_pair_metrics():
    truth = [
        (100, 100, 0, 130),
        (20, 100, 1, 130),
    ]
    prediction = [
        (20, 100, 0, 130),
        (20, 100, 1, 130),
    ]
    frame = make_frame(truth, prediction)
    anomaly = evaluate_anomaly_for_budget(frame, 60)
    assert anomaly["n_pairs"] == 8
    assert anomaly["tp"] == 2
    assert anomaly["fp"] == 1
    assert anomaly["fn"] == 0
    assert anomaly["tn"] == 5


def test_macro_f1_uses_fixed_labels():
    truth = [(100, 100, 0, 130)] * 3
    prediction = [(100, 90, 0, 130)] * 3
    frame = make_frame(truth, prediction)
    diagnosis = evaluate_diagnosis_for_budget(frame, 60)
    cooler = diagnosis["components"]["cooler"]
    # Every other level has zero support; fixed-label macro-F1 still includes
    # those absent classes (their F1 is 0 by the task-book convention).
    assert cooler["labels"] == [100, 20, 3]
    assert cooler["macro_f1"] == 1 / 3
    assert cooler["per_class_recall"]["100"] == 1.0
    assert cooler["per_class_recall"]["20"] == 0.0
    assert cooler["per_class_recall"]["3"] == 0.0
