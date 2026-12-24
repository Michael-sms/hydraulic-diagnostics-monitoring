#!/usr/bin/env python
"""Evaluate frozen B0 predictions on validation or the held-out test split.

Validation is used for diagnostics.  Test evaluation is refused unless a
freeze record exists and matches the current config/manifest/model artifacts.
The 10/30/60 s predictions for a condition are generated from the same raw
perturbation instance, which makes the alarm state machine meaningful.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.alarms import ALARM_TIMES
from hydraulic_diag.constants import (
    ALARMS_DIR,
    BUDGETS,
    CACHE_DIR,
    COMPONENTS,
    CONDITION_INFO,
    CONDITION_ORDER,
    CONFIG_DIR,
    FREEZE_DIR,
    LEVELS,
    METRICS_DIR,
    MODELS_DIR,
    PERTURBATION_DIR,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    SEED,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.fusion import FusionWeights, PrefixFusion
from hydraulic_diag.evaluation import (
    alarm_records_dataframe,
    evaluate_predictions,
)
from hydraulic_diag.integrity import verify_freeze_record, write_test_run_marker
from hydraulic_diag.models import (
    B0Bundle,
    load_yaml,
)
from hydraulic_diag.perturbations import (
    build_condition_data,
    compute_train_channel_std,
    condition_metadata,
)
from hydraulic_diag.utils import (
    environment_info,
    git_commit,
    now_iso,
    read_json,
    sha256_file,
    stable_hash_json,
    write_json,
)


def ensure_perturbation_metadata(
    signals: dict[str, np.ndarray],
    manifest: pd.DataFrame,
    seed: int,
) -> dict:
    path = PERTURBATION_DIR / "perturbation_meta.json"
    if path.exists():
        meta = read_json(path)
        train_std = meta.get("train_channel_std", {})
        if not train_std:
            raise ValueError(f"{path} lacks train_channel_std")
        return meta
    train_ids = manifest.loc[manifest["split"] == "train", "cycle_id"].to_numpy()
    train_std = compute_train_channel_std(signals, train_ids)
    meta = condition_metadata(train_std, seed=seed)
    write_json(path, meta)
    return meta


def generate_b0_predictions(
    signals: dict[str, np.ndarray],
    manifest: pd.DataFrame,
    budgets: list[int],
    conditions: list[str],
    train_std: dict[str, float],
    split: str,
    models_dir: Path,
    seed: int = SEED,
    *,
    scheme: str = "B0",
    fusion_weights: FusionWeights | None = None,
) -> pd.DataFrame:
    cycle_ids = manifest.loc[
        manifest["split"] == split, "cycle_id"
    ].to_numpy(dtype=int)
    if cycle_ids.size == 0:
        raise ValueError(f"no cycles for split {split!r}")
    bundles = {
        int(budget): B0Bundle(budget=int(budget), models_dir=models_dir, scheme=scheme)
        for budget in budgets
    }
    frames = []
    for condition in conditions:
        fusion = PrefixFusion(fusion_weights) if fusion_weights is not None else None
        print(f"  condition {condition}:", flush=True)
        conditioned_signals, missing_mask = build_condition_data(
            signals=signals,
            cycle_ids=cycle_ids,
            condition=condition,
            train_channel_std=train_std,
            seed=seed,
        )
        for budget in budgets:
            print(f"    budget {budget}s ...", flush=True)
            bundle = bundles[int(budget)]
            X_raw = bundle.extractor.extract(
                conditioned_signals,
                missing_mask=missing_mask,
            )
            frame = bundle.prediction_frame(
                X_raw=X_raw,
                cycle_ids=cycle_ids,
                condition=condition,
                split=split,
                missing_mask=missing_mask,
                fusion=fusion,
            )
            frames.append(frame)
        del conditioned_signals
        gc.collect()
    predictions = pd.concat(frames, ignore_index=True)
    condition_order = {name: i for i, name in enumerate(conditions)}
    budget_order = {int(b): i for i, b in enumerate(budgets)}
    predictions["_condition_order"] = predictions["condition"].map(condition_order)
    predictions["_budget_order"] = predictions["budget"].map(budget_order)
    predictions = predictions.sort_values(
        ["_condition_order", "_budget_order", "cycle_id"]
    ).drop(columns=["_condition_order", "_budget_order"])
    predictions = predictions.reset_index(drop=True)
    # Sanity check: every predicted level must belong to the fixed label set.
    for component in COMPONENTS:
        allowed = set(LEVELS[component])
        observed = set(predictions[f"pred_{component}"].astype(int).unique())
        if not observed.issubset(allowed):
            raise ValueError(
                f"{component}: unexpected predicted labels {sorted(observed - allowed)}"
            )
    return predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--budgets", nargs="+", type=int, default=None)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "b0.yaml")
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Write validation predictions, metrics and alarms to this directory",
    )
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument(
        "--rerun-final-test",
        action="store_true",
        help="explicitly allow replacing an existing final-test record",
    )
    args = parser.parse_args()
    if args.output_dir is not None and args.split != "val":
        parser.error("--output-dir is only available for validation")
    started_wall = now_iso()
    started = time.perf_counter()

    config = load_yaml(args.config)
    budgets = (
        [int(b) for b in args.budgets]
        if args.budgets
        else [int(b) for b in config.get("budgets", BUDGETS)]
    )
    conditions = (
        list(args.conditions)
        if args.conditions
        else (list(CONDITION_ORDER) if args.split == "test" else ["original"])
    )
    if args.split == "test":
        if not args.final_test:
            raise SystemExit(
                "Refusing test evaluation without --final-test. "
                "Freeze B0 first and use --final-test for the single held-out run."
            )
        if budgets != list(ALARM_TIMES):
            raise SystemExit("Final test evaluation requires budgets 10, 30, 60")
        if conditions != list(CONDITION_ORDER):
            raise SystemExit(
                "Final test evaluation requires all five conditions: "
                + ", ".join(CONDITION_ORDER)
            )
        freeze_path = FREEZE_DIR / "b0_freeze.json"
        freeze = verify_freeze_record(
            freeze_path=freeze_path,
            config=config,
            budgets=budgets,
            manifest_path=args.manifest,
            models_dir=args.models_dir,
        )
        marker_path = FREEZE_DIR / "b0_test_run.json"
        if marker_path.exists() and not args.rerun_final_test:
            raise SystemExit(
                f"Final test evaluation already recorded at {marker_path}. "
                "Refusing a second run without --rerun-final-test."
            )
    else:
        freeze = None
        marker_path = None

    for condition in conditions:
        if condition not in CONDITION_INFO:
            raise SystemExit(f"unknown condition {condition!r}")
    manifest = load_manifest(args.manifest)
    signals = load_signals(args.cache_dir)
    perturbation_meta = ensure_perturbation_metadata(
        signals, manifest, seed=int(config.get("seed", SEED))
    )
    train_std = perturbation_meta["train_channel_std"]

    print(
        f"Generating B0 predictions split={args.split} "
        f"budgets={budgets} conditions={conditions}",
        flush=True,
    )
    predictions = generate_b0_predictions(
        signals=signals,
        manifest=manifest,
        budgets=budgets,
        conditions=conditions,
        train_std=train_std,
        split=args.split,
        models_dir=args.models_dir,
        seed=int(config.get("seed", SEED)),
    )
    print("Computing metrics and alarms ...", flush=True)
    metrics, alarms_by_condition = evaluate_predictions(
        predictions=predictions,
        manifest=manifest,
        split=args.split,
        budgets=budgets,
        conditions=conditions,
        scheme="B0",
    )

    # ---- persistence -------------------------------------------------
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = (args.output_dir or PREDICTIONS_DIR) / f"predictions_b0_{args.split}.csv"
    metrics_path = (args.output_dir or METRICS_DIR) / f"metrics_b0_{args.split}.json"
    alarms_path = (args.output_dir or ALARMS_DIR) / f"alarms_b0_{args.split}.json"
    alarms_csv_path = (args.output_dir or ALARMS_DIR) / f"alarms_b0_{args.split}.csv"
    predictions.to_csv(predictions_path, index=False, encoding="utf-8-sig")

    data_version_path = PROCESSED_DIR / "data_version.json"
    data_version = read_json(data_version_path) if data_version_path.exists() else None
    run_meta = {
        "scheme": "B0",
        "split": args.split,
        "started_at": started_wall,
        "finished_at": now_iso(),
        "duration_seconds": time.perf_counter() - started,
        "config": config,
        "config_sha256": stable_hash_json(config),
        "budgets": budgets,
        "conditions": conditions,
        "n_cycles": int(
            manifest.loc[manifest["split"] == args.split, "cycle_id"].nunique()
        ),
        "manifest_sha256": sha256_file(args.manifest),
        "predictions_file": str(predictions_path.relative_to(PROJECT_ROOT))
        if predictions_path.is_relative_to(PROJECT_ROOT)
        else str(predictions_path),
        "alarm_rule": (
            "non-normal candidate; formal alarm once per component when the same "
            "non-normal grade appears at two consecutive output times (10->30 or "
            "30->60 s); first time recorded in source-cycle seconds"
        ),
        "environment": environment_info(),
        "git_commit": git_commit(PROJECT_ROOT),
        "data_version": data_version,
        "frozen": freeze is not None,
        "freeze_sha256": sha256_file(FREEZE_DIR / "b0_freeze.json")
        if freeze is not None and (FREEZE_DIR / "b0_freeze.json").exists()
        else None,
        "test_labels_used": args.split == "test",
        "notes": [
            "60 s unperturbed is the primary diagnostic result.",
            "The 10/30/60 s alarm sequence uses one perturbation instance per cycle.",
            "Every cycle is an independent unit; alarm state is reset at cycle boundaries.",
            "Healthy combination cycles are kept in the denominator (21 cycles in test).",
        ],
    }
    metrics_payload = {
        "meta": run_meta,
        "metrics": metrics,
    }
    write_json(metrics_path, metrics_payload)
    alarms_payload = {
        "meta": {
            "scheme": "B0",
            "split": args.split,
            "budgets": budgets,
            "conditions": conditions,
            "alarm_rule": run_meta["alarm_rule"],
            "created_at": now_iso(),
            "freeze_sha256": run_meta["freeze_sha256"],
        },
        "by_condition": alarms_by_condition,
    }
    write_json(alarms_path, alarms_payload)
    alarm_df = alarm_records_dataframe(alarms_by_condition)
    alarm_df.to_csv(alarms_csv_path, index=False, encoding="utf-8-sig")

    if args.split == "test":
        previous_count = 0
        if marker_path.exists():
            previous_count = int(read_json(marker_path).get("test_evaluations_recorded", 0))
        write_test_run_marker(
            marker_path=marker_path,
            freeze_path=FREEZE_DIR / "b0_freeze.json",
            config=config,
            predictions_path=predictions_path,
            metrics_path=metrics_path,
            alarms_path=alarms_path,
            test_evaluations=previous_count + 1,
        )

    summary = {}
    for condition in conditions:
        block = metrics[condition]
        summary[condition] = {
            str(budget): {
                "average_macro_f1": block["diagnosis"][str(budget)]["average_macro_f1"],
                "strict_joint_accuracy": block["diagnosis"][str(budget)][
                    "strict_joint_accuracy"
                ],
            }
            for budget in budgets
        }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Predictions: {predictions_path}")
    print(f"Metrics:     {metrics_path}")
    print(f"Alarms:      {alarms_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
