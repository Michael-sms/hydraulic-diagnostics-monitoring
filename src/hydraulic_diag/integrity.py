"""Freeze records and hashes used to separate validation from final testing."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .constants import PROJECT_ROOT
from .models import REQUIRED_MODEL_FILES, budget_model_dir
from .utils import now_iso, read_json, sha256_file, stable_hash_json, write_json


def _relative(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(PROJECT_ROOT.resolve()))
    except Exception:
        return str(path)


def _model_artifacts(
    budgets: Iterable[int],
    models_dir: Path,
    scheme: str = "B0",
) -> dict[str, dict]:
    artifacts = {}
    for budget in budgets:
        directory = budget_model_dir(budget, models_dir, scheme)
        for name in REQUIRED_MODEL_FILES:
            path = directory / name
            if not path.exists():
                raise FileNotFoundError(f"missing {scheme} artifact {path}")
            artifacts[f"budget_{int(budget)}/{name}"] = {
                "path": _relative(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
    return artifacts


def build_freeze_record(
    config: dict,
    budgets: Iterable[int],
    manifest_path: Path,
    models_dir: Path,
    config_path: Path | None = None,
    val_metrics_path: Path | None = None,
    *,
    scheme: str = "B0",
) -> dict:
    budgets = [int(b) for b in budgets]
    val_summary = None
    val_hash = None
    if val_metrics_path is not None and Path(val_metrics_path).exists():
        val_metrics = read_json(val_metrics_path)
        val_hash = sha256_file(val_metrics_path)
        conditions = val_metrics.get("metrics", {})
        val_summary = {}
        original = conditions.get("original", {})
        for budget in budgets:
            block = original.get("diagnosis", {}).get(str(budget))
            if block:
                val_summary[str(budget)] = {
                    "average_macro_f1": block.get("average_macro_f1"),
                    "strict_joint_accuracy": block.get("strict_joint_accuracy"),
                    "by_component_macro_f1": {
                        component: values.get("macro_f1")
                        for component, values in block.get("components", {}).items()
                    },
                }
    record = {
        "scheme": scheme,
        "frozen_at": now_iso(),
        "config": config,
        "config_sha256": stable_hash_json(config),
        "config_path": _relative(config_path) if config_path else None,
        "manifest_sha256": sha256_file(manifest_path),
        "manifest_path": _relative(manifest_path),
        "budgets": budgets,
        "model_artifacts": _model_artifacts(budgets, models_dir, scheme),
        "validation_metrics_path": _relative(val_metrics_path) if val_metrics_path else None,
        "validation_metrics_sha256": val_hash,
        "validation_summary_used_for_diagnostics_only": val_summary,
        "test_labels_used_in_freeze": False,
        "freeze_notes": (
            "B0 features, four-forest structure, seed and remaining settings "
            "were fixed before validation; max_features was selected on "
            "validation only.  Validation was used for diagnostics.  Test "
            "evaluation must start only after this record exists and must not "
            "change any parameter, feature, imputer, scaler or threshold."
        ) if scheme == "B0" else "Experiment configuration and models frozen after validation.",
    }
    return record


def verify_freeze_record(
    freeze_path: Path,
    config: dict,
    budgets: Iterable[int],
    manifest_path: Path,
    models_dir: Path,
    *,
    scheme: str = "B0",
) -> dict:
    freeze_path = Path(freeze_path)
    if not freeze_path.exists():
        raise FileNotFoundError(f"Missing {scheme} validation or freeze record: {freeze_path}")
    record = read_json(freeze_path)
    if record.get("scheme") != scheme:
        raise ValueError(f"freeze record is not for {scheme}")
    if record.get("config_sha256") != stable_hash_json(config):
        raise ValueError(f"current {scheme} config differs from the frozen config")
    if record.get("manifest_sha256") != sha256_file(manifest_path):
        raise ValueError("current manifest differs from the frozen manifest")
    expected_budgets = [int(b) for b in budgets]
    if record.get("budgets") != expected_budgets:
        raise ValueError("frozen budgets differ from requested budgets")
    expected_artifacts = record.get("model_artifacts", {})
    required = {f"budget_{budget}/{name}" for budget in expected_budgets
                for name in REQUIRED_MODEL_FILES}
    if set(expected_artifacts) != required:
        raise ValueError("freeze record has an incomplete artifact list")
    for key, info in expected_artifacts.items():
        path = models_dir / scheme.lower() / key
        if not path.exists():
            raise FileNotFoundError(f"frozen artifact is missing: {path}")
        if sha256_file(path) != info["sha256"]:
            raise ValueError(f"frozen artifact changed: {path}")
    return record


def write_test_run_marker(
    marker_path: Path,
    freeze_path: Path,
    config: dict,
    predictions_path: Path,
    metrics_path: Path,
    alarms_path: Path | None = None,
    test_evaluations: int = 1,
) -> dict:
    marker = {
        "scheme": "B0",
        "test_evaluation_finished_at": now_iso(),
        "freeze_sha256": sha256_file(freeze_path),
        "config_sha256": stable_hash_json(config),
        "predictions_sha256": sha256_file(predictions_path),
        "metrics_sha256": sha256_file(metrics_path),
        "alarms_sha256": sha256_file(alarms_path) if alarms_path and Path(alarms_path).exists() else None,
        "test_evaluations_recorded": int(test_evaluations),
        "note": (
            "This marker records the final held-out test evaluation. "
            "All model/feature/preprocessing parameters were frozen first."
        ),
    }
    write_json(marker_path, marker)
    return marker
