#!/usr/bin/env python
"""Audit the UCI files, build the fixed split, and write raw caches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import CACHE_DIR, PROCESSED_DIR, RAW_DIR
from hydraulic_diag.data import prepare_all
from hydraulic_diag.utils import now_iso, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--force-cache",
        action="store_true",
        help="rewrite the float32 raw-signal cache even if it already exists",
    )
    args = parser.parse_args()
    result = prepare_all(
        raw_dir=args.raw_dir,
        cache_dir=args.cache_dir,
        processed_dir=args.processed_dir,
        force_cache=args.force_cache,
    )
    summary = result["split_summary"]
    log = {
        "finished_at": now_iso(),
        "raw_dir": str(args.raw_dir),
        "processed_dir": str(args.processed_dir),
        "split_summary": summary,
        "audit_file": str(Path(args.processed_dir) / "data_audit.json"),
    }
    write_json(Path(args.processed_dir) / "prepare_run.json", log)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Manifest: {Path(args.processed_dir) / 'manifest.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

