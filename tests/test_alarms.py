from __future__ import annotations

import pandas as pd

from hydraulic_diag.alarms import alarm_metrics, generate_alarms
from hydraulic_diag.constants import COMPONENTS, NORMAL_LEVELS


def make_df(rows):
    data = []
    for cycle_id, budget, overrides in rows:
        row = {
            "cycle_id": cycle_id,
            "budget": budget,
            **{f"pred_{component}": NORMAL_LEVELS[component] for component in COMPONENTS},
        }
        for component, label in overrides.items():
            row[f"pred_{component}"] = label
        data.append(row)
    return pd.DataFrame(data)


def test_alarm_once_on_two_consecutive_same_non_normal():
    df = make_df(
        [
            (1, 10, {"valve": 90}),
            (1, 30, {"valve": 90}),
            (1, 60, {"valve": 80}),
        ]
    )
    alarms = generate_alarms(df)
    assert len(alarms) == 1
    alarm = alarms[0]
    assert alarm["component"] == "valve"
    assert alarm["first_alarm_time"] == 30
    assert alarm["grade_at_first_alarm"] == 90
    assert alarm["final_grade"] == 80
    assert len(alarm["updates"]) == 1
    assert alarm["updates"][0]["time"] == 60
    assert alarm["updates"][0]["grade"] == 80


def test_no_alarm_without_consecutive_same_grade():
    df = make_df(
        [
            (2, 10, {"pump": 1}),
            (2, 30, {"pump": 0}),
            (2, 60, {"pump": 1}),
        ]
    )
    assert generate_alarms(df) == []


def test_multiple_components_can_alarm_separately():
    df = make_df(
        [
            (3, 10, {"cooler": 20, "pump": 2}),
            (3, 30, {"cooler": 20, "pump": 2}),
            (3, 60, {"cooler": 20, "pump": 2}),
        ]
    )
    alarms = generate_alarms(df)
    assert {(a["component"], a["first_alarm_time"]) for a in alarms} == {
        ("cooler", 30),
        ("pump", 30),
    }


def test_alarm_at_60_and_reset_between_cycles():
    df = make_df(
        [
            (4, 10, {"accumulator": 115}),
            (4, 30, {"accumulator": 115}),
            (4, 60, {"accumulator": 115}),
            (5, 10, {"accumulator": 115}),
            (5, 30, {"accumulator": 130}),
            (5, 60, {"accumulator": 115}),
        ]
    )
    alarms = {a["cycle_id"]: a for a in generate_alarms(df)}
    assert set(alarms) == {4}
    assert alarms[4]["first_alarm_time"] == 30
    # cycle 5 has no two consecutive equal non-normal grades


def test_alarm_metrics_counts():
    manifest = pd.DataFrame(
        {
            "cycle_id": [1, 2, 3],
            "cooler": [100, 20, 20],
            "valve": [90, 100, 100],
            "pump": [0, 0, 0],
            "accumulator": [130, 130, 130],
        }
    )
    alarms = [
        {
            "cycle_id": 2,
            "component": "cooler",
            "first_alarm_time": 30,
            "grade_at_first_alarm": 20,
        },
        {
            "cycle_id": 1,
            "component": "valve",
            "first_alarm_time": 60,
            "grade_at_first_alarm": 90,
        },
    ]
    metrics = alarm_metrics(alarms, manifest, cycle_ids=[1, 2, 3])
    assert metrics["n_formal_alarms"] == 2
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["fn"] == 1
    assert metrics["tn"] == 9
    assert metrics["correct_alarm_counts_by_time"] == {"10": 0, "30": 1, "60": 1}
