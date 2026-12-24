"""B0 random-forest training, persistence and prediction."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
import psutil
import yaml
from sklearn.ensemble import RandomForestClassifier

from .constants import (
    CHANNELS,
    COMPONENTS,
    CONDITION_INFO,
    FEATURE_STATS,
    FEATURES_DIR,
    LEVELS,
    MODELS_DIR,
    SEED,
)
from .features import B0FeatureExtractor, B0Preprocessor, prefix_length
from .fusion import PrefixFusion
from .utils import Timer, environment_info, now_iso, stable_hash_json, write_json


REQUIRED_MODEL_FILES = [
    "preprocessor.json",
    "model_meta.json",
    *[f"{component}.joblib" for component in COMPONENTS],
]


def load_yaml(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def budget_model_dir(
    budget: int, models_dir: Path = MODELS_DIR, scheme: str = "B0"
) -> Path:
    return Path(models_dir) / scheme.lower() / f"budget_{int(budget)}"


def _memory_snapshot() -> dict:
    process = psutil.Process()
    info = process.memory_info()
    snapshot = {"rss_bytes": int(info.rss)}
    peak = getattr(info, "peak_wset", None)
    if peak is not None:
        snapshot["peak_working_set_bytes"] = int(peak)
    elif hasattr(info, "peak_wset"):
        snapshot["peak_working_set_bytes"] = int(info.peak_wset)
    return snapshot


def train_b0_budget(
    signals: dict[str, np.ndarray],
    manifest: pd.DataFrame,
    budget: int,
    config: dict,
    models_dir: Path = MODELS_DIR,
    features_dir: Path = FEATURES_DIR,
    *,
    scheme: str = "B0",
) -> dict:
    """Train and persist four forests for one budget using training labels only."""
    budget = int(budget)
    if budget not in (10, 30, 60):
        raise ValueError("B0 budget must be 10, 30 or 60 seconds")
    train = manifest.loc[manifest["split"] == "train"]
    val = manifest.loc[manifest["split"] == "val"]
    if train.empty or val.empty:
        raise ValueError("manifest must contain train and val splits")
    train_indices = train["cycle_id"].to_numpy() - 1
    val_indices = val["cycle_id"].to_numpy() - 1
    combined_indices = np.concatenate([train_indices, val_indices])

    segments = config.get("features", {}).get("segments", 0)
    extractor = B0FeatureExtractor(budget_seconds=budget, segments=segments)
    out_dir = budget_model_dir(budget, models_dir, scheme)
    out_dir.mkdir(parents=True, exist_ok=True)
    features_dir = Path(features_dir) / scheme.lower()
    features_dir.mkdir(parents=True, exist_ok=True)

    timings: dict[str, float] = {}
    t0 = time.perf_counter()
    with Timer() as timer:
        X_all = extractor.extract(signals, sample_indices=combined_indices)
    timings["feature_extraction_seconds"] = timer.elapsed
    X_train = X_all[: len(train_indices)]
    X_val = X_all[len(train_indices) :]

    np.savez_compressed(
        features_dir / f"budget_{budget}_train_val_raw.npz",
        X_raw_train=X_train,
        X_raw_val=X_val,
        train_cycle_ids=train["cycle_id"].to_numpy(),
        val_cycle_ids=val["cycle_id"].to_numpy(),
        feature_names=np.asarray(extractor.raw_feature_names, dtype=str),
        budget_seconds=np.asarray([budget], dtype=int),
    )

    prep_cfg = config.get("preprocessing", {})
    preprocessor = B0Preprocessor(
        budgets=budget,
        near_constant_abs_tol=prep_cfg.get("near_constant_abs_tol", 1e-8),
        near_constant_rel_tol=prep_cfg.get("near_constant_rel_tol", 1e-8),
        degenerate_scale_tol=prep_cfg.get("degenerate_scale_tol", 1e-12),
        include_missing_indicators=config.get("features", {}).get(
            "include_missing_indicators", True
        ),
        segments=segments,
    )
    with Timer() as timer:
        X_train_model = preprocessor.fit_transform(X_train)
    timings["preprocessing_fit_seconds"] = timer.elapsed

    model_cfg = dict(config.get("model", {}))
    if model_cfg.get("type", "random_forest") != "random_forest":
        raise ValueError("B0 is defined as four independent random forests")
    model_cfg["random_state"] = int(model_cfg.get("random_state", config.get("seed", SEED)))
    model_cfg.setdefault("n_estimators", 300)
    model_cfg.setdefault("max_features", "sqrt")
    model_cfg.setdefault("min_samples_leaf", 1)
    model_cfg.setdefault("max_depth", None)
    model_cfg.setdefault("class_weight", None)
    model_cfg.setdefault("n_jobs", 4)
    model_cfg["n_jobs"] = int(model_cfg["n_jobs"])

    preprocessor.save(out_dir / "preprocessor.json")

    models: dict[str, RandomForestClassifier] = {}
    importances = []
    per_component_times = {}
    for component in COMPONENTS:
        y_train = train[component].to_numpy(dtype=int)
        component_timer = time.perf_counter()
        model = RandomForestClassifier(
            n_estimators=int(model_cfg["n_estimators"]),
            max_features=model_cfg["max_features"],
            min_samples_leaf=int(model_cfg["min_samples_leaf"]),
            max_depth=model_cfg["max_depth"],
            class_weight=model_cfg["class_weight"],
            n_jobs=model_cfg["n_jobs"],
            random_state=int(model_cfg["random_state"]),
            oob_score=False,
        )
        model.fit(X_train_model, y_train)
        per_component_times[component] = time.perf_counter() - component_timer
        models[component] = model
        joblib.dump(model, out_dir / f"{component}.joblib", compress=3)
        feature_importances = model.feature_importances_
        order = np.argsort(feature_importances)[::-1]
        for rank, index in enumerate(order, start=1):
            importances.append(
                {
                    "budget_seconds": budget,
                    "component": component,
                    "rank": rank,
                    "feature": preprocessor.feature_order_model[index],
                    "importance": float(feature_importances[index]),
                }
            )
    timings["model_fit_seconds"] = float(sum(per_component_times.values()))
    timings["per_component_fit_seconds"] = per_component_times
    timings["total_training_pipeline_seconds"] = time.perf_counter() - t0

    importance_df = pd.DataFrame(importances)
    importance_df.to_csv(
        out_dir / "feature_importances.csv", index=False, encoding="utf-8-sig"
    )

    model_file_sizes = {
        path.name: int(path.stat().st_size)
        for path in out_dir.iterdir()
        if path.is_file()
    }
    memory = _memory_snapshot()
    meta = {
        "scheme": scheme,
        "budget_seconds": budget,
        "trained_at": now_iso(),
        "config": config,
        "config_sha256": stable_hash_json(config),
        "seed": int(config.get("seed", SEED)),
        "label_mapping": {component: list(LEVELS[component]) for component in COMPONENTS},
        "feature_extractor": {
            "stats": list(FEATURE_STATS),
            "segments": segments,
            "channels": list(CHANNELS),
            "prefix_samples": {
                channel: prefix_length(channel, budget) for channel in CHANNELS
            },
            "budget_seconds": budget,
            "raw_feature_names": extractor.raw_feature_names,
        },
        "feature_order_model": preprocessor.feature_order_model,
        "n_raw_features": preprocessor.n_raw_features,
        "n_model_features": preprocessor.n_model_features,
        "n_train_cycles": int(len(train)),
        "n_val_cycles": int(len(val)),
        "class_distribution_train": {
            component: {
                str(int(k)): int(v)
                for k, v in train[component].value_counts().sort_index().items()
            }
            for component in COMPONENTS
        },
        "component_models": {
            component: {
                "file": f"{component}.joblib",
                "classes": [int(v) for v in models[component].classes_],
                "n_features_in": int(models[component].n_features_in_),
                "n_estimators": int(models[component].n_estimators),
                "feature_importances_file": "feature_importances.csv",
            }
            for component in COMPONENTS
        },
        "preprocessor_file": "preprocessor.json",
        "timings": timings,
        "memory": memory,
        "model_file_sizes_bytes": model_file_sizes,
        "environment": environment_info(),
        "notes": [
            "Random forests are trained independently for the four components.",
            "Features, imputation medians and standardization statistics were fitted on the training split only.",
            "The forest hyperparameters reuse the B0 protocol.",
            "The held-out test split was not used for training or model selection.",
        ],
    }
    write_json(out_dir / "model_meta.json", meta)
    return meta


class B0Bundle:
    """Loaded forest and feature artifacts for one observation budget."""

    def __init__(
        self, budget: int, models_dir: Path = MODELS_DIR, *, scheme: str = "B0"
    ) -> None:
        self.budget = int(budget)
        self.model_dir = budget_model_dir(budget, models_dir, scheme)
        self.meta = _read_json(self.model_dir / "model_meta.json")
        if self.meta["scheme"] != scheme or self.meta["budget_seconds"] != self.budget:
            raise ValueError(f"Model metadata does not match {scheme}, {self.budget}s")
        self.preprocessor = B0Preprocessor.load(
            self.model_dir / self.meta["preprocessor_file"]
        )
        self.models = {
            component: joblib.load(self.model_dir / f"{component}.joblib")
            for component in COMPONENTS
        }
        # Training uses several threads, but single-cycle replay predicts one
        # row at a time.  sklearn's joblib thread-pool overhead dominates at
        # that batch size, so inference is run single-threaded; the fitted
        # forest (and therefore all predictions) is unchanged.
        for model in self.models.values():
            model.n_jobs = 1
        self.extractor = B0FeatureExtractor(
            budget_seconds=budget, segments=self.preprocessor.segments
        )
        for component, model in self.models.items():
            if int(model.n_features_in_) != self.preprocessor.n_model_features:
                raise ValueError(
                    f"{component} model expects {model.n_features_in_} features, "
                    f"preprocessor has {self.preprocessor.n_model_features}"
                )
            if sorted(map(int, model.classes_)) != sorted(LEVELS[component]):
                raise ValueError(
                    f"{component} labels {model.classes_} do not match {LEVELS[component]}"
                )

    def predict_raw(self, X_raw: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
        X_model = self.preprocessor.transform(X_raw)
        result: dict[str, dict[str, np.ndarray]] = {}
        for component in COMPONENTS:
            model = self.models[component]
            proba = model.predict_proba(X_model)
            classes = np.asarray(model.classes_, dtype=int)
            labels = classes[np.argmax(proba, axis=1)]
            result[component] = {
                "label": labels,
                "score": proba.max(axis=1),
                "proba": proba,
                "classes": classes,
            }
        return result

    def prediction_frame(
        self,
        X_raw: np.ndarray,
        cycle_ids: Iterable[int],
        condition: str = "original",
        split: str = "test",
        scheme: str | None = None,
        missing_mask: np.ndarray | None = None,
        fusion: PrefixFusion | None = None,
    ) -> pd.DataFrame:
        predictions = self.predict_raw(X_raw)
        cycle_ids = np.asarray(list(cycle_ids), dtype=int)
        if cycle_ids.size != X_raw.shape[0]:
            raise ValueError("cycle_ids length must match X_raw rows")
        info = CONDITION_INFO[condition]
        if fusion is not None:
            missing_fs1 = (
                "FS1" in info["masked_channels"] if missing_mask is None
                else np.asarray(missing_mask, dtype=bool)[..., CHANNELS.index("FS1")]
            )
            fusion.update(self.budget, cycle_ids, condition, missing_fs1, predictions)
        if missing_mask is None:
            missing_channels_string = ";".join(info["masked_channels"])
        else:
            mask = np.asarray(missing_mask, dtype=bool)
            if mask.ndim == 2:
                channels_with_missing = [
                    CHANNELS[i]
                    for i in range(mask.shape[1])
                    if bool(mask[:, i].any())
                ]
            else:
                channels_with_missing = [
                    CHANNELS[i] for i in range(mask.size) if bool(mask[i])
                ]
            missing_channels_string = ";".join(channels_with_missing)
        quality = info["quality"]
        if missing_channels_string:
            quality = f"masked:{missing_channels_string}"
        frame = pd.DataFrame(
            {
                "scheme": scheme or self.meta["scheme"],
                "split": split,
                "condition": condition,
                "budget": self.budget,
                "cycle_id": cycle_ids,
                "input_quality": quality,
                "missing_channels": missing_channels_string if missing_channels_string else "none",
            }
        )
        for component in COMPONENTS:
            p = predictions[component]
            labels_order = list(LEVELS[component])
            class_to_col = {
                int(cls): j for j, cls in enumerate(p["classes"].tolist())
            }
            ordered_proba = p["proba"][
                :, [class_to_col[level] for level in labels_order]
            ]
            frame[f"pred_{component}"] = p["label"].astype(int)
            frame[f"score_{component}"] = p["score"].astype(float)
            for j, level in enumerate(labels_order):
                frame[f"proba_{component}_{level}"] = ordered_proba[:, j]
        return frame


def _read_json(path: Path):
    import json

    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_b0_bundle(budget: int, models_dir: Path = MODELS_DIR) -> B0Bundle:
    return B0Bundle(budget=budget, models_dir=models_dir)


def load_train_val_features(
    budget: int,
    features_dir: Path = FEATURES_DIR,
) -> dict:
    path = Path(features_dir) / "b0" / f"budget_{int(budget)}_train_val_raw.npz"
    if not path.exists():
        raise FileNotFoundError(f"Missing feature cache {path}; train B0 first")
    data = np.load(path, allow_pickle=True)
    return {
        "X_raw_train": data["X_raw_train"],
        "X_raw_val": data["X_raw_val"],
        "train_cycle_ids": data["train_cycle_ids"],
        "val_cycle_ids": data["val_cycle_ids"],
        "feature_names": [str(x) for x in data["feature_names"]],
        "budget_seconds": int(data["budget_seconds"][0]),
    }


def model_file_size_total(budget: int, models_dir: Path = MODELS_DIR) -> int:
    out_dir = budget_model_dir(budget, models_dir)
    return int(
        sum(
            path.stat().st_size
            for path in out_dir.iterdir()
            if path.is_file() and path.suffix in {".joblib", ".json", ".csv"}
        )
    )


__all__ = [
    "B0Bundle",
    "load_b0_bundle",
    "train_b0_budget",
    "load_yaml",
    "budget_model_dir",
    "load_train_val_features",
    "model_file_size_total",
]
