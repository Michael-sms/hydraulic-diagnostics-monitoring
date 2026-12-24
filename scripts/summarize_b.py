"""Verify member B's frozen artifacts and export test evidence without running inference."""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    ALARMS_DIR, ANALYSIS_DIR, BUDGETS, COMPONENTS, CONDITION_ORDER,
    CONFIG_DIR, FIGURES_DIR, FREEZE_DIR, LEVELS, METRICS_DIR, MODELS_DIR,
    PERTURBATION_DIR, PREDICTIONS_DIR, PROCESSED_DIR, SIGNAL_INFO,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.evaluation import check_prediction_coverage
from hydraulic_diag.fusion import FusionWeights
from hydraulic_diag.integrity import verify_freeze_record
from hydraulic_diag.models import load_yaml
from hydraulic_diag.utils import read_json, sha256_file


def verify_scheme(key: str) -> None:
    frozen = FREEZE_DIR / f"{key}_freeze.json"
    marker = read_json(FREEZE_DIR / f"{key}_test_run.json")
    config = load_yaml(CONFIG_DIR / "b0.yaml")
    config["features"]["segments"] = load_yaml(CONFIG_DIR / f"{key}.yaml")["segments"]
    config["fusion"] = vars(FusionWeights.load())
    config["fusion_code_sha256"] = sha256_file(ROOT / "src/hydraulic_diag/fusion.py")
    record = verify_freeze_record(
        frozen, config, BUDGETS, PROCESSED_DIR / "manifest.csv", MODELS_DIR,
        scheme=key.upper(),
    )
    if marker["test_evaluations_recorded"] != 1:
        raise ValueError(f"Unexpected formal test count for {key}")
    for path, expected in [
        (frozen, marker["freeze_record_sha256"]),
        (PERTURBATION_DIR / "perturbation_meta.json", record["perturbation_sha256"]),
        (METRICS_DIR / f"metrics_{key}_fused_val.json", record["validation_metrics_sha256"]),
        (METRICS_DIR / f"metrics_{key}_test.json", marker["metrics_sha256"]),
        (PREDICTIONS_DIR / f"predictions_{key}_test.csv", marker["predictions_sha256"]),
        (ALARMS_DIR / f"alarms_{key}_test.json", marker["alarms_sha256"]),
    ]:
        if sha256_file(path) != expected:
            raise ValueError(f"Archived file changed: {path}")


def read_predictions(scheme, split, manifest):
    path = PREDICTIONS_DIR / f"predictions_{scheme.lower()}_{split}.csv"
    frame = pd.read_csv(path, float_precision="round_trip")
    check_prediction_coverage(frame, manifest, split, BUDGETS, CONDITION_ORDER)
    if not (frame.scheme.eq(scheme) & frame.split.eq(split)).all():
        raise ValueError(f"Incorrect scheme or split in {path}")
    if set(frame.budget) != set(BUDGETS):
        raise ValueError(f"Incorrect observation times in {path}")
    for component in COMPONENTS:
        labels = np.array(LEVELS[component])
        probs = frame[[f"proba_{component}_{i}" for i in labels]].to_numpy()
        match = labels == frame[f"pred_{component}"].to_numpy()[:, None]
        if not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError(f"Invalid probabilities in {path}")
        np.testing.assert_allclose(probs.sum(axis=1), 1)
        np.testing.assert_allclose(probs.max(axis=1), frame[f"score_{component}"])
        np.testing.assert_allclose((probs * match).sum(axis=1), probs.max(axis=1))
    print(f"{scheme} {split}: {len(frame)} rows verified")
    return frame.loc[frame.condition == "original"].set_index(["cycle_id", "budget"])


def export_cases(manifest, predictions):
    cases = [
        (1465, "cooler", "TS4"), (385, "pump", "FS1"),
        (630, "pump", "FS1"), (694, "accumulator", "FS2"),
        (1066, "accumulator", "FS2"), (1788, "accumulator", "FS2"),
    ]
    signals = load_signals(channels=sorted({case[2] for case in cases}))
    truth = manifest.loc[manifest.split == "test"].set_index("cycle_id")
    fig, axes = plt.subplots(3, 2, figsize=(11.8, 8.3), layout="constrained")
    records = []
    for ax, (cycle, component, channel) in zip(axes.flat, cases):
        actual = int(truth.at[cycle, component])
        fs = SIGNAL_INFO[channel]["fs"]
        means = signals[channel][cycle - 1].reshape(60, fs).mean(axis=1)
        grades = []
        for t in BUDGETS:
            row = {
                "cycle_id": cycle, "stable": truth.at[cycle, "stable"],
                "component": component, "true_grade": actual, "budget": t,
                "channel": channel, "prefix_mean": float(means[:t].mean()),
            }
            for key, frame in predictions.items():
                row[f"{key}_grade"] = int(frame.at[(cycle, t), f"pred_{component}"])
                row[f"{key}_score"] = frame.at[(cycle, t), f"score_{component}"]
            grades.append(row["b1_grade"])
            records.append(row)
        if grades[-1] == actual:
            raise ValueError(f"Expected an error case for cycle {cycle}")
        ax.plot(np.arange(1, 61), means, color="#087e79", linewidth=1.6)
        for t in BUDGETS:
            ax.axvline(t, color="#9cabb8", linestyle="--", linewidth=0.8)
            ax.scatter(t, means[t-1], color="#c45d28", zorder=3, s=28)
        ax.set(xlim=(0, 62), xticks=[0, 10, 20, 30, 40, 50, 60])
        ax.set_ylabel(f"{channel} ({SIGNAL_INFO[channel]['unit']})")
        ax.set_title(f"Cycle {cycle}   /   {component.capitalize()}   /   True {actual}",
                     loc="left", weight="bold", color="#163148", fontsize=12, pad=23)
        ax.text(0, 1.035, "B1 at 10, 30, 60 s     " + "  →  ".join(map(str, grades)),
                transform=ax.transAxes, color="#9c491c", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bfcad1")
        ax.tick_params(colors="#536679", labelsize=9)
        ax.grid(axis="y", alpha=0.22)
    fig.supxlabel("Source time (s)    /    One-second signal means", fontsize=11)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "b_test_cases.png", dpi=155)
    plt.close(fig)
    pd.DataFrame(records).to_csv(ANALYSIS_DIR / "b_test_cases.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    manifest = load_manifest()
    predictions = {"b0": read_predictions("B0", "test", manifest)}
    for key in ("b1", "b2"):
        verify_scheme(key)
        read_predictions(key.upper(), "val", manifest)
        read_predictions(key.upper() + "_fused", "val", manifest)
        predictions[key] = read_predictions(key.upper(), "test", manifest)
    export_cases(manifest, predictions)
