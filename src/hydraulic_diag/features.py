"""B0 feature extractor and train-fitted preprocessing.

B0 uses six interpretable statistics per measured channel for a given
observation prefix.  Every budget (10/30/60 s) has its own extractor and
preprocessing parameters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

from .constants import (
    CHANNELS,
    FEATURE_STATS,
    SIGNAL_INFO,
)


def prefix_length(channel: str, budget_seconds: int) -> int:
    return int(round(SIGNAL_INFO[channel]["fs"] * budget_seconds))


def _finite_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("cannot compute training median: all values are non-finite")
    return float(np.median(finite))


class B0FeatureExtractor:
    """Extract mean/std/min/max/RMS/linear-trend features from raw prefixes."""

    def __init__(
        self,
        budget_seconds: int,
        channels: Iterable[str] = CHANNELS,
        stats: Iterable[str] = FEATURE_STATS,
        segments: int = 0,
    ) -> None:
        self.budget = int(budget_seconds)
        self.channels = list(channels)
        self.stats = list(stats)
        if self.stats != FEATURE_STATS:
            raise ValueError(
                f"B0 feature extractor must use exactly {FEATURE_STATS}; got {self.stats}"
            )
        if self.budget not in (10, 30, 60):
            raise ValueError("budget must be one of 10, 30, 60 seconds")
        if segments not in (0, 2, 4):
            raise ValueError("segments must be 0, 2 or 4")
        self.segments = segments
        global_names = [
            f"{channel}_{stat}" for channel in self.channels for stat in self.stats
        ]
        self.raw_feature_names = global_names + [
            f"{name}_seg{segment + 1}"
            for segment in range(segments)
            for name in global_names
        ]
        self.channel_slices = {
            channel: slice(i * len(self.stats), (i + 1) * len(self.stats))
            for i, channel in enumerate(self.channels)
        }

    def extract(
        self,
        signals: dict[str, np.ndarray],
        sample_indices: np.ndarray | None = None,
        missing_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return raw B0 features ``(n_cycles, n_channels * 6)``.

        Parameters
        ----------
        signals:
            Mapping channel -> array of shape ``(n_cycles, full_cycle_samples)``.
        sample_indices:
            Optional indices used to select cycles.  The feature code uses only
            the first ``budget * fs`` samples of each selected cycle.
        missing_mask:
            Optional boolean array ``(n_selected, n_channels)`` or
            ``(n_channels,)``.  ``True`` means the channel is treated as
            missing for the cycle; all six features become NaN.  No raw future
            samples are touched when these features are extracted.
        """
        if sample_indices is None:
            n_selected = int(np.asarray(next(iter(signals.values()))).shape[0])
            selected = None
        else:
            selected = np.asarray(sample_indices, dtype=int)
            n_selected = int(selected.size)
        n_channels = len(self.channels)

        if missing_mask is None:
            missing = np.zeros((n_selected, n_channels), dtype=bool)
        else:
            missing = np.asarray(missing_mask, dtype=bool)
            if missing.ndim == 1:
                if missing.size != n_channels:
                    raise ValueError("1-D missing_mask must have one value per channel")
                missing = np.broadcast_to(missing, (n_selected, n_channels)).copy()
            if missing.shape != (n_selected, n_channels):
                raise ValueError(
                    f"missing_mask shape {missing.shape} does not match "
                    f"({n_selected}, {n_channels})"
                )

        features = np.full(
            (n_selected, len(self.raw_feature_names)), np.nan, dtype=np.float64
        )

        for channel_index, channel in enumerate(self.channels):
            n_samples = prefix_length(channel, self.budget)
            fs = SIGNAL_INFO[channel]["fs"]
            source = np.asarray(signals[channel])
            if selected is None:
                raw = np.array(source[:, :n_samples], dtype=np.float64, copy=True)
            else:
                raw = np.array(source[selected, :n_samples], dtype=np.float64, copy=True)

            valid = np.isfinite(raw).all(axis=1) & ~missing[:, channel_index]
            if not valid.any():
                continue
            x = raw[valid]
            windows = [x]
            if self.segments:
                # Split the visible prefix, distributing leftover samples across
                # the first segments when budget * sample rate is indivisible.
                windows.extend(np.array_split(x, self.segments, axis=1))
            for index, window in enumerate(windows):
                start = (index * n_channels + channel_index) * len(self.stats)
                features[valid, start : start + len(self.stats)] = _statistics(window, fs)

        return features


def _statistics(x: np.ndarray, fs: float) -> np.ndarray:
    mean = x.mean(axis=1)
    t = np.arange(x.shape[1], dtype=np.float64) / fs
    t_centered = t - t.mean()
    denominator = float(np.dot(t_centered, t_centered))
    trend = (
        (x - mean[:, None]) @ t_centered / denominator
        if denominator > 0.0 else np.zeros_like(mean)
    )
    return np.column_stack([
        mean, x.std(axis=1), x.min(axis=1), x.max(axis=1),
        np.sqrt(np.mean(x * x, axis=1)), trend,
    ])


class B0Preprocessor:
    """Train-fitted median imputation, standardization and missing indicators."""

    def __init__(
        self,
        budgets: int = 60,
        near_constant_abs_tol: float = 1e-8,
        near_constant_rel_tol: float = 1e-8,
        degenerate_scale_tol: float = 1e-12,
        include_missing_indicators: bool = True,
        segments: int = 0,
    ) -> None:
        self.budget = int(budgets)
        self.near_constant_abs_tol = float(near_constant_abs_tol)
        self.near_constant_rel_tol = float(near_constant_rel_tol)
        self.degenerate_scale_tol = float(degenerate_scale_tol)
        self.include_missing_indicators = bool(include_missing_indicators)
        self.channels = list(CHANNELS)
        self.segments = segments
        extractor = B0FeatureExtractor(self.budget, segments=segments)
        self.raw_feature_names = extractor.raw_feature_names
        self.missing_feature_names = [
            f"{name}__missing" for name in self.raw_feature_names
        ]
        self.feature_order_model = self.raw_feature_names + (
            self.missing_feature_names if self.include_missing_indicators else []
        )
        self.channel_slices = {
            channel: slice(i * len(FEATURE_STATS), (i + 1) * len(FEATURE_STATS))
            for i, channel in enumerate(self.channels)
        }
        self._fitted = False

    @property
    def n_raw_features(self) -> int:
        return len(self.raw_feature_names)

    @property
    def n_model_features(self) -> int:
        return len(self.feature_order_model)

    def fit(self, X_raw: np.ndarray) -> "B0Preprocessor":
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if X_raw.ndim != 2 or X_raw.shape[1] != self.n_raw_features:
            raise ValueError(
                f"X_raw must have shape (n, {self.n_raw_features}); got {X_raw.shape}"
            )
        if X_raw.shape[0] == 0:
            raise ValueError("cannot fit preprocessor on an empty training set")

        medians = np.array(
            [_finite_median(X_raw[:, j]) for j in range(self.n_raw_features)],
            dtype=np.float64,
        )
        missing_train = ~np.isfinite(X_raw) | np.isinf(X_raw)
        imputed = np.where(missing_train, medians, X_raw)
        mean = imputed.mean(axis=0)
        std = imputed.std(axis=0)
        scale = np.where(std > self.degenerate_scale_tol, std, 1.0)
        degenerate = std <= self.degenerate_scale_tol

        # Near-constant detection is based on within-cycle variation in the
        # training set for each channel.  It is a diagnostic and a safeguard:
        # zero-variance derived features receive a unit scale rather than
        # causing division by zero.
        near_constant_stats = {}
        near_constant_channels = []
        mean_index = {stat: i for i, stat in enumerate(FEATURE_STATS)}
        for channel in self.channels:
            sl = self.channel_slices[channel]
            std_column = imputed[:, sl.start + mean_index["std"]]
            mean_column = imputed[:, sl.start + mean_index["mean"]]
            median_std = float(np.median(np.abs(std_column)))
            median_abs_mean = float(np.median(np.abs(mean_column)))
            threshold = max(
                self.near_constant_abs_tol,
                self.near_constant_rel_tol * max(1.0, median_abs_mean),
            )
            is_near_constant = bool(median_std <= threshold)
            near_constant_stats[channel] = {
                "median_within_cycle_std": median_std,
                "median_abs_mean": median_abs_mean,
                "threshold": threshold,
                "near_constant": is_near_constant,
            }
            if is_near_constant:
                near_constant_channels.append(channel)

        self.train_median = medians
        self.train_mean = mean
        self.train_scale = scale
        self.train_feature_std = std
        self.degenerate_features = [
            name for name, flag in zip(self.raw_feature_names, degenerate) if flag
        ]
        self.near_constant_channels = near_constant_channels
        self.near_constant_stats = near_constant_stats
        self.training_missing_count = int(missing_train.sum())
        self._fitted = True
        return self

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        self._check_fitted()
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if X_raw.ndim != 2 or X_raw.shape[1] != self.n_raw_features:
            raise ValueError(
                f"X_raw must have shape (n, {self.n_raw_features}); got {X_raw.shape}"
            )
        missing = ~np.isfinite(X_raw)
        imputed = np.where(missing, self.train_median, X_raw)
        standardized = (imputed - self.train_mean) / self.train_scale
        # Defensive: zero-variance training features become exactly zero
        # instead of retaining numerical noise.
        if self.degenerate_features:
            indices = [
                self.raw_feature_names.index(name)
                for name in self.degenerate_features
            ]
            standardized[:, indices] = 0.0
        if self.include_missing_indicators:
            return np.hstack(
                [standardized, missing.astype(np.float64)]
            )
        return standardized

    def fit_transform(self, X_raw: np.ndarray) -> np.ndarray:
        return self.fit(X_raw).transform(X_raw)

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("B0Preprocessor has not been fitted")

    def to_dict(self) -> dict:
        self._check_fitted()
        return {
            "budget_seconds": self.budget,
            "segments": self.segments,
            "raw_feature_names": self.raw_feature_names,
            "missing_feature_names": (
                self.missing_feature_names if self.include_missing_indicators else []
            ),
            "feature_order_model": self.feature_order_model,
            "train_median": self.train_median.tolist(),
            "train_mean": self.train_mean.tolist(),
            "train_scale": self.train_scale.tolist(),
            "train_feature_std": self.train_feature_std.tolist(),
            "degenerate_features": self.degenerate_features,
            "near_constant_channels": self.near_constant_channels,
            "near_constant_stats": self.near_constant_stats,
            "near_constant_abs_tol": self.near_constant_abs_tol,
            "near_constant_rel_tol": self.near_constant_rel_tol,
            "degenerate_scale_tol": self.degenerate_scale_tol,
            "include_missing_indicators": self.include_missing_indicators,
            "training_missing_count": self.training_missing_count,
            "notes": (
                "missing raw features are replaced by training medians; "
                "missing indicators are appended; standardization statistics "
                "and all medians are fitted on the training split only"
            ),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "B0Preprocessor":
        obj = cls(
            budgets=data["budget_seconds"],
            near_constant_abs_tol=data.get("near_constant_abs_tol", 1e-8),
            near_constant_rel_tol=data.get("near_constant_rel_tol", 1e-8),
            degenerate_scale_tol=data.get("degenerate_scale_tol", 1e-12),
            include_missing_indicators=data.get("include_missing_indicators", True),
            segments=data.get("segments", 0),
        )
        if obj.raw_feature_names != data["raw_feature_names"]:
            raise ValueError("feature order in preprocessor JSON does not match B0")
        obj.train_median = np.asarray(data["train_median"], dtype=np.float64)
        obj.train_mean = np.asarray(data["train_mean"], dtype=np.float64)
        obj.train_scale = np.asarray(data["train_scale"], dtype=np.float64)
        obj.train_feature_std = np.asarray(
            data.get("train_feature_std", np.ones(obj.n_raw_features)),
            dtype=np.float64,
        )
        obj.degenerate_features = list(data.get("degenerate_features", []))
        obj.near_constant_channels = list(data.get("near_constant_channels", []))
        obj.near_constant_stats = data.get("near_constant_stats", {})
        obj.training_missing_count = int(data.get("training_missing_count", 0))
        if obj.feature_order_model != data["feature_order_model"]:
            raise ValueError("model feature order does not match saved preprocessor")
        obj._fitted = True
        return obj

    def save(self, path: Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path) -> "B0Preprocessor":
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)


def channel_feature_matrix(
    X_model: np.ndarray,
    raw_feature_names: list[str],
    channel: str,
) -> list[int]:
    """Indices of all raw and missing-indicator columns belonging to a channel."""
    prefix = f"{channel}_"
    return [
        i
        for i, name in enumerate(raw_feature_names)
        if name.startswith(prefix)
    ]

