#!/usr/bin/env python
"""Train, validate, freeze, or formally test B1 and B2."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from evaluate_b0 import ensure_perturbation_metadata, generate_b0_predictions
from hydraulic_diag.constants import (
    BUDGETS, CACHE_DIR, CONDITION_ORDER, CONFIG_DIR, FREEZE_DIR, METRICS_DIR,
    MODELS_DIR, PERTURBATION_DIR, PROCESSED_DIR,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.fusion import FusionWeights
from hydraulic_diag.integrity import build_freeze_record, verify_freeze_record
from hydraulic_diag.models import budget_model_dir, load_yaml, train_b0_budget
from hydraulic_diag.utils import read_json, sha256_file, stable_hash_json, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "val", "freeze", "test"])
    parser.add_argument("--scheme", choices=["B1", "B2"], required=True)
    parser.add_argument("--fusion", action="store_true", help="use configs/fusion.yaml at inference")
    args = parser.parse_args()

    scheme = args.scheme
    key = scheme.lower()
    config_path = CONFIG_DIR / f"{key}.yaml"
    config = load_yaml(CONFIG_DIR / "b0.yaml")
    config["features"]["segments"] = load_yaml(config_path)["segments"]
    budgets = list(BUDGETS)
    manifest_path = PROCESSED_DIR / "manifest.csv"
    validation_scheme = scheme + ("_fused" if args.fusion else "")
    val_key = validation_scheme.lower()
    metrics_path = METRICS_DIR / f"metrics_{val_key}_val.json"
    validation_record = FREEZE_DIR / f"{val_key}_validation.json"
    freeze_path = FREEZE_DIR / f"{key}_freeze.json"
    test_marker = FREEZE_DIR / f"{key}_test_run.json"
    perturbation_path = PERTURBATION_DIR / "perturbation_meta.json"

    if test_marker.exists() and args.action != "val":
        parser.error(f"{scheme} already has a formal test record at {test_marker}")

    if args.action == "train":
        if args.fusion:
            parser.error("Fusion reuses trained forests. Apply --fusion to val, freeze or test.")
        if freeze_path.exists():
            parser.error(f"{scheme} is already frozen at {freeze_path}")
        manifest = load_manifest(manifest_path)
        signals = load_signals(CACHE_DIR)
        for budget in budgets:
            print(f"Training {scheme} at {budget}s", flush=True)
            meta = train_b0_budget(signals, manifest, budget, config, scheme=scheme)
            print(f"  {meta['n_model_features']} features", flush=True)
        return 0

    for budget in budgets:
        model_meta = read_json(budget_model_dir(budget, scheme=scheme) / "model_meta.json")
        if model_meta["config_sha256"] != stable_hash_json(config):
            parser.error(f"Retrain {scheme}: model config differs at {budget}s")

    weights = FusionWeights.load() if args.fusion else None
    if weights is not None:
        config["fusion"] = vars(weights)
        config["fusion_code_sha256"] = sha256_file(ROOT / "src" / "hydraulic_diag" / "fusion.py")

    if args.action == "freeze":
        record = verify_freeze_record(
            validation_record, config, budgets, manifest_path, MODELS_DIR, scheme=scheme
        )
        if (record["validation_metrics_sha256"] != sha256_file(metrics_path)
                or record["perturbation_sha256"] != sha256_file(perturbation_path)):
            parser.error(f"Validation inputs or results changed. Run {scheme} validation again.")
        record = build_freeze_record(
            config, budgets, manifest_path, MODELS_DIR, config_path,
            metrics_path, scheme=scheme,
        ) | {"perturbation_sha256": sha256_file(perturbation_path)}
        write_json(freeze_path, record)
        print(f"Freeze record: {freeze_path}")
        return 0

    if args.action == "test":
        record = verify_freeze_record(
            freeze_path, config, budgets, manifest_path, MODELS_DIR, scheme=scheme
        )
        if record["perturbation_sha256"] != sha256_file(perturbation_path):
            parser.error("Perturbation metadata changed after freezing")

    manifest = load_manifest(manifest_path)
    signals = load_signals(CACHE_DIR)
    perturbation = ensure_perturbation_metadata(signals, manifest, config["seed"])
    predictions = generate_b0_predictions(
        signals, manifest, budgets, list(CONDITION_ORDER),
        perturbation["train_channel_std"], args.action, MODELS_DIR,
        seed=perturbation["seed"], scheme=scheme, fusion_weights=weights,
    )
    output_scheme = validation_scheme if args.action == "val" else scheme
    predictions["scheme"] = output_scheme
    staging = CACHE_DIR / f"{output_scheme.lower()}_{args.action}_predictions.csv"
    predictions.to_csv(staging, index=False, encoding="utf-8-sig")
    command = [
        sys.executable, str(ROOT / "scripts" / "evaluate_predictions.py"),
        "--predictions", str(staging), "--scheme", output_scheme, "--split", args.action,
    ]
    if args.action == "test":
        command.extend(["--final-test", "--freeze-record", str(freeze_path)])
    subprocess.run(command, check=True)
    if args.action == "val":
        record = build_freeze_record(
            config, budgets, manifest_path, MODELS_DIR, config_path,
            metrics_path, scheme=scheme,
        ) | {"perturbation_sha256": sha256_file(perturbation_path)}
        write_json(validation_record, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
