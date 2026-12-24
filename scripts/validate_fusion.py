"""Compare prefix probability fusion with saved validation runs only."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    ANALYSIS_DIR, BUDGETS, COMPONENTS, CONDITION_ORDER, LEVELS, METRICS_DIR,
    PREDICTIONS_DIR,
)
from hydraulic_diag.data import load_manifest
from hydraulic_diag.evaluation import check_prediction_coverage, evaluate_predictions
from hydraulic_diag.utils import read_json


def fuse_prefixes(frame: pd.DataFrame, flow_weight: int, valve_weight: int) -> pd.DataFrame:
    """Weights are relative to the current output, whose weight is always one."""
    result = frame.copy()
    early = frame.loc[frame.budget == 10].set_index(["condition", "cycle_id"])
    later = frame.budget.isin([30, 60])
    missing_fs1 = frame.missing_channels.str.contains(r"(?:^|;)FS1(?:;|$)", na=False)
    for component, weight in [
        ("pump", flow_weight), ("accumulator", flow_weight), ("valve", valve_weight)
    ]:
        if not weight:
            continue
        selected = later if component == "valve" else later & missing_fs1
        if not selected.any():
            continue
        current = frame.loc[selected]
        keys = pd.MultiIndex.from_frame(current[["condition", "cycle_id"]])
        # Resolve ties in ascending class order, as in the forest's predict_proba.
        labels = np.array(sorted(LEVELS[component]))
        columns = [f"proba_{component}_{label}" for label in labels]
        first = early.loc[keys, columns].to_numpy()
        now = current[columns].to_numpy()
        mixed = (weight * first + now) / (weight + 1)
        result.loc[selected, columns] = mixed
        result.loc[selected, f"pred_{component}"] = labels[mixed.argmax(axis=1)]
        result.loc[selected, f"score_{component}"] = mixed.max(axis=1)
    return result


def paired_changes(original: pd.DataFrame, candidate: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Count paired gains/losses in joint accuracy and affected validation groups."""
    targets = val.set_index("cycle_id").loc[original.cycle_id]
    truth = targets[COMPONENTS].to_numpy()
    columns = [f"pred_{component}" for component in COMPONENTS]
    before = original[columns].to_numpy() == truth
    after = candidate[columns].to_numpy() == truth
    delta = after.all(axis=1).astype(int) - before.all(axis=1).astype(int)
    counts = original[["condition", "budget"]].copy()
    counts["group_id"] = targets.group_id.to_numpy()
    counts["joint_fixed"] = delta > 0
    counts["joint_lost"] = delta < 0
    counts["delta"] = delta
    for index, component in enumerate(COMPONENTS):
        counts[f"{component}_fixed"] = ~before[:, index] & after[:, index]
        counts[f"{component}_lost"] = before[:, index] & ~after[:, index]
    keys = ["condition", "budget"]
    grouped = counts.groupby([*keys, "group_id"]).sum()
    grouped["groups_improved"] = grouped.delta > 0
    grouped["groups_worse"] = grouped.delta < 0
    return grouped.drop(columns="delta").groupby(level=keys).sum()


def main() -> None:
    manifest = load_manifest()
    val = manifest.loc[manifest.split == "val"].copy()
    rows = []
    for scheme in ("B0", "B1", "B2"):
        key = scheme.lower()
        frame = pd.read_csv(PREDICTIONS_DIR / f"predictions_{key}_val.csv", float_precision="round_trip")
        if not (frame.split.eq("val") & frame.scheme.eq(scheme)).all():
            raise ValueError(f"Expected only {scheme} validation rows")
        check_prediction_coverage(frame, val, "val", BUDGETS, CONDITION_ORDER)
        for component, levels in LEVELS.items():
            cols = [f"proba_{component}_{level}" for level in levels]
            probabilities = frame[cols].to_numpy()
            np.testing.assert_allclose(probabilities.sum(axis=1), 1)
            np.testing.assert_allclose(probabilities.max(axis=1), frame[f"score_{component}"])

        variants = [(0, 0)]
        if scheme != "B0":
            variants.extend([(1, 0), (2, 0), (0, 1), (2, 1)])
        for flow_weight, valve_weight in variants:
            candidate = fuse_prefixes(frame, flow_weight, valve_weight)
            changes = paired_changes(frame, candidate, val)
            metrics, _ = evaluate_predictions(candidate, val, "val", BUDGETS, CONDITION_ORDER)
            if (flow_weight, valve_weight) == (0, 0):
                saved = read_json(METRICS_DIR / f"metrics_{key}_val.json")["metrics"]
                if saved != metrics:
                    raise ValueError(f"Recomputed metrics disagree with saved {scheme} validation")
            for condition, block in metrics.items():
                alarm = block["alarm_metrics"]
                for budget, diag in block["diagnosis"].items():
                    rows.append({
                        "scheme": scheme, "flow_weight": flow_weight, "valve_weight": valve_weight,
                        "condition": condition, "budget": int(budget),
                        "average_macro_f1": diag["average_macro_f1"],
                        "strict_joint_accuracy": diag["strict_joint_accuracy"],
                        **{c: diag["components"][c]["macro_f1"] for c in COMPONENTS},
                        **{f"stable_{s}": group["diagnosis"][budget]["average_macro_f1"]
                           for s, group in block["stability"].items()},
                        "alarm_f1": alarm["f1"], "alarm_grade_accuracy": alarm["alarm_grade_accuracy"],
                        "alarm_fp": alarm["fp"], "alarm_fn": alarm["fn"],
                        **changes.loc[(condition, int(budget))].to_dict(),
                    })
            print(f"Validated {scheme} flow={flow_weight} valve={valve_weight}", flush=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ANALYSIS_DIR / "fusion_val.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
