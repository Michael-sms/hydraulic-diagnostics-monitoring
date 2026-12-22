#!/usr/bin/env python
"""Train the B0 four-component random forests for 10/30/60 s budgets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import CACHE_DIR, CONFIG_DIR, FEATURES_DIR, MODELS_DIR, PROCESSED_DIR
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.models import load_yaml, train_b0_budget


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "b0.yaml")
    parser.add_argument("--budgets", nargs="+", type=int, default=None)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--features-dir", type=Path, default=FEATURES_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    args = parser.parse_args()

    config = load_yaml(args.config)
    budgets = args.budgets if args.budgets else [int(b) for b in config.get("budgets", [10, 30, 60])]
    manifest = load_manifest(args.manifest)
    signals = load_signals(args.cache_dir)
    for budget in budgets:
        print(f"=== training B0 budget {budget}s ===", flush=True)
        meta = train_b0_budget(
            signals=signals,
            manifest=manifest,
            budget=budget,
            config=config,
            models_dir=args.models_dir,
            features_dir=args.features_dir,
        )
        print(
            json.dumps(
                {
                    "budget": budget,
                    "n_model_features": meta["n_model_features"],
                    "total_seconds": meta["timings"]["total_training_pipeline_seconds"],
                    "fit_seconds": meta["timings"]["model_fit_seconds"],
                    "model_dir": str(Path(args.models_dir) / "b0" / f"budget_{budget}"),
                },
                ensure_ascii=False,
                indent=2,
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

