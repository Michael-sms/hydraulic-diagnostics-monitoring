"""Causal probability fusion for one ordered batch of cycles and one condition."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import yaml

from .constants import BUDGETS, CONFIG_DIR


@dataclass(frozen=True)
class FusionWeights:
    valve_10: float
    missing_fs1_10: float
    accumulator_60_history: float

    def __post_init__(self):
        for value in vars(self).values():
            if not isfinite(value) or value < 0:
                raise ValueError("Fusion weights must be finite and non-negative")

    @classmethod
    def load(cls) -> "FusionWeights":
        return cls(**yaml.safe_load((CONFIG_DIR / "fusion.yaml").read_text(encoding="utf-8")))


class PrefixFusion:
    """Keep raw probabilities only until the 60 s prediction of this batch."""

    def __init__(self, weights: FusionWeights):
        self.weights = weights
        self._history = {}

    def update(self, budget, cycle_ids, condition, missing_fs1, predictions):
        """Update fresh predict_raw results in place, in ascending forest class order."""
        if budget != BUDGETS[len(self._history)]:
            raise ValueError("Fusion requires consecutive 10, 30 and 60 s outputs")
        ids = np.asarray(cycle_ids)
        mask = np.broadcast_to(np.asarray(missing_fs1, dtype=bool), ids.shape)
        if budget == 10:
            self._ids = ids.copy()
            self._condition = condition
            self._mask = mask.copy()
            self._history[10] = {
                part: predictions[part]["proba"].copy()
                for part in ("valve", "pump", "accumulator")
            }
            return
        if (condition != self._condition or not np.array_equal(ids, self._ids)
                or not np.array_equal(mask, self._mask)):
            raise ValueError("Fusion cannot mix cycles, row order or missing conditions")

        if budget == 30:
            self._history[30] = predictions["accumulator"]["proba"].copy()
        first = self._history[10]
        for part, early in first.items():
            output = predictions[part]
            current = output["proba"]
            if part == "valve":
                w = self.weights.valve_10
                mixed = (current + w * early) / (1 + w)
            else:
                w = self.weights.missing_fs1_10
                mixed = current.copy()
                mixed[mask] = (current[mask] + w * early[mask]) / (1 + w)
                if part == "accumulator" and budget == 60:
                    h = self.weights.accumulator_60_history
                    history = early[~mask] + self._history[30][~mask]
                    mixed[~mask] = (current[~mask] + h * history) / (1 + 2 * h)
            output["proba"] = mixed
            output["label"] = output["classes"][mixed.argmax(axis=1)]
            output["score"] = mixed.max(axis=1)
        if budget == 60:
            self._history.clear()
