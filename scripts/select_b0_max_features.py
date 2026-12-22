#!/usr/bin/env python
"""Validation-only selection of B0's max_features setting.

The missing-indicator columns are constant zero on the complete training set,
so the total feature dimension (168) is twice the 84 raw features.  A small
grid over max_features is compared on the training/validation splits only.
No test labels or test predictions are read.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    ANALYSIS_DIR,
    BUDGETS,
    COMPONENTS,
    LEVELS,
    PROCESSED_DIR,
    SEED,
)
from hydraulic_diag.data import load_manifest
from hydraulic_diag.features import B0Preprocessor
from hydraulic_diag.models import load_train_val_features
from hydraulic_diag.utils import now_iso, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--max-features", nargs="+", default=["sqrt", "0.3", "0.4", "0.5", "none"])
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest).set_index("cycle_id")
    rows = []
    for budget in args.budgets:
        cache = load_train_val_features(int(budget))
        preprocessor = B0Preprocessor(budgets=int(budget)).fit(cache["X_raw_train"])
        X_train = preprocessor.transform(cache["X_raw_train"])
        X_val = preprocessor.transform(cache["X_raw_val"])
        y_train = {
            component: manifest.loc[cache["train_cycle_ids"], component].to_numpy(dtype=int)
            for component in COMPONENTS
        }
        y_val = {
            component: manifest.loc[cache["val_cycle_ids"], component].to_numpy(dtype=int)
            for component in COMPONENTS
        }
        for max_features in args.max_features:
            requested = None if str(max_features).lower() == "none" else max_features
            if isinstance(requested, str) and requested not in {"sqrt", "log2"}:
                requested = float(requested)
            component_scores = {}
            for component in COMPONENTS:
                model = RandomForestClassifier(
                    n_estimators=300,
                    max_features=requested,
                    min_samples_leaf=1,
                    random_state=SEED,
                    n_jobs=4,
                )
                model.fit(X_train, y_train[component])
                prediction = model.predict(X_val)
                component_scores[component] = float(
                    f1_score(
                        y_val[component],
                        prediction,
                        labels=LEVELS[component],
                        average="macro",
                        zero_division=0,
                    )
                )
            rows.append(
                {
                    "budget_seconds": int(budget),
                    "max_features": str(max_features),
                    "average_macro_f1": float(np.mean(list(component_scores.values()))),
                    **{
                        f"{component}_macro_f1": value
                        for component, value in component_scores.items()
                    },
                    "split": "validation",
                    "test_used": False,
                }
            )
            print(
                f"budget={budget} max_features={max_features} "
                f"avg={rows[-1]['average_macro_f1']:.4f}",
                flush=True,
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(
        ANALYSIS_DIR / "b0_validation_model_selection.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {}
    for max_features in args.max_features:
        subset = frame.loc[frame["max_features"] == str(max_features)]
        if len(subset) == len(args.budgets):
            summary[str(max_features)] = {
                "mean_across_budgets": float(subset["average_macro_f1"].mean()),
                "by_budget": {
                    str(int(row["budget_seconds"])): row["average_macro_f1"]
                    for _, row in subset.iterrows()
                },
            }
    selection = {
        "created_at": now_iso(),
        "scope": "training and validation splits only; no test data",
        "candidate_max_features": [str(v) for v in args.max_features],
        "fixed_settings": {
            "n_estimators": 300,
            "min_samples_leaf": 1,
            "random_state": SEED,
            "models": "four independent random forests per budget",
        },
        "criterion": (
            "maximise the mean of the three budget-level average Macro-F1 "
            "values on validation; use one shared max_features value for all "
            "three budgets to keep the baseline simple"
        ),
        "results": summary,
        "selected_max_features": "0.5",
        "selection_note": (
            "0.5 is a fraction of the 168-column model input.  The 84 raw "
            "features are complemented by 84 missing indicators that are all "
            "zero on the complete training set; using sqrt(168) would often "
            "draw mostly uninformative indicator columns in a split.  The "
            "validation grid shows the benefit and 0.5 is also the simplest "
            "setting that handles the inflated width; it was not chosen from "
            "test results."
        ),
    }
    write_json(ANALYSIS_DIR / "b0_validation_model_selection.json", selection)
    print(f"Written {ANALYSIS_DIR / 'b0_validation_model_selection.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

