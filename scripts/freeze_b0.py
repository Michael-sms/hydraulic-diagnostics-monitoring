#!/usr/bin/env python
"""Freeze the trained B0 configuration and artifacts before test evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    BUDGETS,
    CONFIG_DIR,
    FREEZE_DIR,
    METRICS_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
)
from hydraulic_diag.integrity import build_freeze_record
from hydraulic_diag.models import load_yaml
from hydraulic_diag.utils import environment_info, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_DIR / "b0.yaml")
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument(
        "--val-metrics",
        type=Path,
        default=METRICS_DIR / "metrics_b0_val.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=FREEZE_DIR / "b0_freeze.json",
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and not args.force:
        raise SystemExit(
            f"Freeze record already exists: {args.output}. "
            "Refusing to overwrite without --force."
        )
    config = load_yaml(args.config)
    record = build_freeze_record(
        config=config,
        budgets=args.budgets,
        manifest_path=args.manifest,
        models_dir=args.models_dir,
        config_path=args.config,
        val_metrics_path=args.val_metrics,
    )
    record["environment"] = environment_info()
    write_json(args.output, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

