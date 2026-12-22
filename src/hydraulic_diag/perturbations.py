"""Deterministic test-time perturbations shared by B0/B1/B2.

The two Gaussian-noise conditions use the same underlying standard-normal
draws for a given cycle and channel, scaled by 0.05 sigma and 0.10 sigma.
This makes the two noise levels nested and keeps every scheme comparable.
The noise generator is keyed by (seed, cycle_id, channel_index), not by
the order in which cycles are processed.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from .constants import CHANNELS, CONDITION_INFO, CONDITION_ORDER, SEED


def _validate_condition(condition: str) -> dict:
    if condition not in CONDITION_INFO:
        raise ValueError(
            f"unknown condition {condition!r}; expected one of {CONDITION_ORDER}"
        )
    return CONDITION_INFO[condition]


def compute_train_channel_std(
    signals: dict[str, np.ndarray],
    train_cycle_ids: Iterable[int],
) -> dict[str, float]:
    """Standard deviation of each raw channel on the training split (full 60 s)."""
    indices = np.asarray(list(train_cycle_ids), dtype=int) - 1
    result = {}
    for channel in CHANNELS:
        arr = np.asarray(signals[channel])[indices]
        result[channel] = float(np.std(arr, dtype=np.float64))
    return result


def noise_for_cycle(
    cycle_id: int,
    channel_index: int,
    n_samples: int,
    seed: int = SEED,
) -> np.ndarray:
    """Unit-variance deterministic noise, same draw for both noise strengths."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(cycle_id), int(channel_index)]))
    return rng.standard_normal(n_samples, dtype=np.float32)


def build_condition_data(
    signals: dict[str, np.ndarray],
    cycle_ids: Iterable[int],
    condition: str,
    train_channel_std: dict[str, float],
    seed: int = SEED,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Return raw signals and a per-cycle/channel missing mask for a condition.

    The returned arrays always cover the complete 60 s cycle.  Prefix-specific
    feature extraction slices them afterwards, so predictions at 10/30/60 s
    are consistent under the same perturbation.
    """
    info = _validate_condition(condition)
    cycle_ids = np.asarray(list(cycle_ids), dtype=int)
    if cycle_ids.ndim != 1 or cycle_ids.size == 0:
        raise ValueError("cycle_ids must be a non-empty 1-D sequence")
    selected = cycle_ids - 1
    n_cycles = int(cycle_ids.size)
    missing = np.zeros((n_cycles, len(CHANNELS)), dtype=bool)
    for channel in info["masked_channels"]:
        missing[:, CHANNELS.index(channel)] = True

    factor = float(info["noise_factor"])
    conditioned: dict[str, np.ndarray] = {}
    for channel_index, channel in enumerate(CHANNELS):
        base = np.asarray(signals[channel])
        subset = np.array(base[selected], dtype=np.float32, copy=True)
        if factor > 0.0:
            sigma = float(train_channel_std[channel])
            n_samples = int(subset.shape[1])
            for row, cycle_id in enumerate(cycle_ids):
                z = noise_for_cycle(int(cycle_id), channel_index, n_samples, seed=seed)
                subset[row] += (factor * sigma) * z
        conditioned[channel] = subset
    return conditioned, missing


def condition_metadata(
    train_channel_std: dict[str, float],
    seed: int = SEED,
) -> dict:
    return {
        "seed": int(seed),
        "noise_base": "independent standard-normal z per (cycle_id, channel); "
        "noise005 = 0.05 * train_channel_std * z; "
        "noise010 = 0.10 * train_channel_std * z",
        "noise_seed_key": ["seed", "cycle_id", "channel_index"],
        "train_channel_std": {
            channel: float(train_channel_std[channel]) for channel in CHANNELS
        },
        "conditions": {
            condition: {
                **CONDITION_INFO[condition],
                "channel_sigma": (
                    {
                        channel: float(
                            CONDITION_INFO[condition]["noise_factor"]
                            * train_channel_std[channel]
                        )
                        for channel in CHANNELS
                    }
                    if CONDITION_INFO[condition]["noise_factor"] > 0.0
                    else {}
                ),
            }
            for condition in CONDITION_ORDER
        },
        "note": "sigma for each channel is 0.05 or 0.10 times that channel's "
        "training-set standard deviation (all 1,128 training cycles, full 60 s)",
    }
