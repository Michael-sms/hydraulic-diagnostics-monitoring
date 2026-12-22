#!/usr/bin/env python
"""Summarise channel scales and near-constant checks for documentation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    ANALYSIS_DIR,
    BUDGETS,
    CACHE_DIR,
    CHANNELS,
    PROCESSED_DIR,
    SIGNAL_INFO,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.features import B0FeatureExtractor, B0Preprocessor
from hydraulic_diag.utils import now_iso, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    signals = load_signals(args.cache_dir)
    train = manifest.loc[manifest["split"] == "train"]
    train_indices = train["cycle_id"].to_numpy() - 1
    profile: dict = {
        "created_at": now_iso(),
        "scope": "training split (1,128 cycles, full 60 s)",
        "channels": {},
        "near_constant_by_budget": {},
    }
    print(f"{'channel':8s} {'fs':>4s} {'unit':>6s} {'min':>12s} {'max':>12s} {'mean':>12s} {'std':>10s}")
    for channel in CHANNELS:
        arr = np.asarray(signals[channel])[train_indices]
        per_cycle_std = arr.std(axis=1, dtype=np.float64)
        per_cycle_range = arr.max(axis=1) - arr.min(axis=1)
        info = SIGNAL_INFO[channel]
        profile["channels"][channel] = {
            "file": f"{channel}.txt",
            "fs": info["fs"],
            "unit": info["unit"],
            "physical": info["physical"],
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr, dtype=np.float64)),
            "std": float(np.std(arr, dtype=np.float64)),
            "median_within_cycle_std": float(np.median(per_cycle_std)),
            "median_within_cycle_range": float(np.median(per_cycle_range)),
        }
        print(
            f"{channel:8s} {info['fs']:4d} {info['unit']:>6s} "
            f"{profile['channels'][channel]['min']:12.4g} "
            f"{profile['channels'][channel]['max']:12.4g} "
            f"{profile['channels'][channel]['mean']:12.4g} "
            f"{profile['channels'][channel]['std']:10.4g}"
        )

    for budget in BUDGETS:
        extractor = B0FeatureExtractor(budget)
        X = extractor.extract(signals, sample_indices=train_indices)
        preprocessor = B0Preprocessor(budgets=budget).fit(X)
        profile["near_constant_by_budget"][str(budget)] = {
            "budget_seconds": budget,
            "near_constant_channels": preprocessor.near_constant_channels,
            "near_constant_stats": preprocessor.near_constant_stats,
            "degenerate_features": preprocessor.degenerate_features,
        }
        print(
            f"budget {budget}s near-constant channels: "
            f"{preprocessor.near_constant_channels or 'none'}; "
            f"degenerate features: {len(preprocessor.degenerate_features)}"
        )
        # A compact table of medians for all channels to make the threshold audit easy.
        rows = []
        for channel in CHANNELS:
            stat = preprocessor.near_constant_stats[channel]
            rows.append(
                {
                    "budget": budget,
                    "channel": channel,
                    "median_within_cycle_std": stat["median_within_cycle_std"],
                    "median_abs_mean": stat["median_abs_mean"],
                    "threshold": stat["threshold"],
                    "near_constant": stat["near_constant"],
                }
            )
        pd.DataFrame(rows).to_csv(
            ANALYSIS_DIR / f"near_constant_check_budget_{budget}.csv",
            index=False,
            encoding="utf-8-sig",
        )
    write_json(ANALYSIS_DIR / "channel_profile.json", profile)
    print(f"Written: {ANALYSIS_DIR / 'channel_profile.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
