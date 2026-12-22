"""Dataset audit, fixed group split, and raw-signal cache handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .constants import (
    CACHE_DIR,
    CHANNELS,
    COMPONENTS,
    EXPECTED_CYCLES,
    EXPECTED_GROUPS,
    EXPECTED_HEALTHY_CYCLES,
    EXPECTED_SPLIT_CYCLES,
    EXPECTED_SPLIT_SIZES,
    HEALTHY_COMBO,
    LEVELS,
    PROCESSED_DIR,
    PROJECT_ROOT,
    PROFILE_FILE,
    RAW_DIR,
    SEED,
    SIGNAL_FILES,
    SIGNAL_INFO,
    UCI_DATASET,
)
from .utils import now_iso, sha256_file, write_json


def _as_int(value) -> int:
    return int(value)


def read_text_lines(path: Path) -> list[str]:
    """Read a text file and strip line endings."""
    data = Path(path).read_bytes()
    return [line.decode("utf-8").rstrip("\r\n") for line in data.splitlines()]


def read_profile(path: Path = RAW_DIR / PROFILE_FILE) -> pd.DataFrame:
    """Read profile.txt with one row per 60 s working cycle."""
    lines = []
    widths = set()
    for raw_line in read_text_lines(path):
        tokens = raw_line.split()
        if not tokens:
            continue
        widths.add(len(tokens))
        lines.append([int(token) for token in tokens])
    if widths != {5}:
        raise ValueError(f"profile.txt should have 5 columns, observed widths={sorted(widths)}")
    if len(lines) != EXPECTED_CYCLES:
        raise ValueError(f"profile.txt should have {EXPECTED_CYCLES} rows, found {len(lines)}")
    profile = pd.DataFrame(
        lines,
        columns=["cooler", "valve", "pump", "accumulator", "stable"],
    )
    if profile[["cooler", "valve", "pump", "accumulator", "stable"]].isna().any().any():
        raise ValueError("profile.txt contains missing values")
    return profile


def expected_sample_counts() -> dict[str, int]:
    return {channel: SIGNAL_INFO[channel]["fs"] * 60 for channel in CHANNELS}


def audit_signal_file(
    path: Path,
    channel: str,
    cache_dir: Path | None = None,
    write_cache: bool = False,
) -> tuple[dict, np.ndarray]:
    """Validate one signal text file and optionally write its float32 .npy cache.

    The UCI release has one line per cycle.  We verify every line's field count,
    total row count, the expected number of samples, and the absence of
    non-finite values before caching.  A single non-finite value is also a
    data-quality defect and stops preparation.
    """
    expected_cols = expected_sample_counts()[channel]
    raw = path.read_bytes()
    text_lines = raw.splitlines()
    if len(text_lines) != EXPECTED_CYCLES:
        raise ValueError(
            f"{path.name}: expected {EXPECTED_CYCLES} cycles, found {len(text_lines)}"
        )

    widths = []
    for line in text_lines:
        widths.append(len(line.split()))
    if any(width != expected_cols for width in widths):
        bad = sorted({w for w in widths if w != expected_cols})
        raise ValueError(
            f"{path.name}: expected {expected_cols} samples per cycle, found widths {bad[:10]}"
        )

    values = np.fromstring(raw, dtype=np.float32, sep=" ")
    expected_values = EXPECTED_CYCLES * expected_cols
    if values.size != expected_values:
        raise ValueError(
            f"{path.name}: parsed {values.size} values, expected {expected_values}"
        )
    matrix = values.reshape(EXPECTED_CYCLES, expected_cols)
    nonfinite = int((~np.isfinite(matrix)).sum())
    if nonfinite:
        raise ValueError(f"{path.name}: {nonfinite} non-finite values found")

    audit = {
        "channel": channel,
        "file": path.name,
        "source_sha256": sha256_file(path),
        "file_size_bytes": len(raw),
        "rows": int(matrix.shape[0]),
        "expected_rows": EXPECTED_CYCLES,
        "samples_per_cycle": int(matrix.shape[1]),
        "expected_samples_per_cycle": expected_cols,
        "line_widths_consistent": True,
        "nonfinite_values": nonfinite,
        "dtype_after_parse": "float32",
        "min": float(np.min(matrix)),
        "max": float(np.max(matrix)),
        "mean": float(np.mean(matrix, dtype=np.float64)),
        "std": float(np.std(matrix, dtype=np.float64)),
        "sampling_rate_hz": SIGNAL_INFO[channel]["fs"],
        "unit": SIGNAL_INFO[channel]["unit"],
    }
    if write_cache:
        cache_dir = Path(cache_dir or CACHE_DIR)
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(cache_dir / f"{channel}.npy", matrix, allow_pickle=False)
    return audit, matrix


def _label_count_dict(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts().sort_index()
    return {str(int(k)): int(v) for k, v in counts.items()}


def build_manifest(profile: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Apply the task-book split exactly and return manifest, groups, summary."""
    if len(profile) != EXPECTED_CYCLES:
        raise ValueError("profile length mismatch")
    label_matrix = profile[["cooler", "valve", "pump", "accumulator"]].to_numpy()
    group_tuples = sorted({tuple(int(v) for v in row[:4]) for row in label_matrix})
    if len(group_tuples) != EXPECTED_GROUPS:
        raise ValueError(
            f"expected {EXPECTED_GROUPS} label combinations, found {len(group_tuples)}"
        )
    healthy = tuple(HEALTHY_COMBO)
    if healthy not in group_tuples:
        raise ValueError("healthy combination is absent from profile.txt")

    # The exact protocol from task book section 5.1:
    groups = group_tuples.copy()
    groups.remove(healthy)
    rng = np.random.default_rng(SEED)
    groups = [groups[i] for i in rng.permutation(len(groups))]
    train_groups = groups[:86]
    val_groups = groups[86:115]
    test_groups = groups[115:] + [healthy]

    if len(train_groups) != EXPECTED_SPLIT_SIZES["train"]:
        raise ValueError("train group count mismatch")
    if len(val_groups) != EXPECTED_SPLIT_SIZES["val"]:
        raise ValueError("validation group count mismatch")
    if len(test_groups) != EXPECTED_SPLIT_SIZES["test"]:
        raise ValueError("test group count mismatch")

    split_of_group: dict[tuple[int, int, int, int], str] = {}
    for group in train_groups:
        split_of_group[group] = "train"
    for group in val_groups:
        split_of_group[group] = "val"
    for group in test_groups:
        split_of_group[group] = "test"

    group_code_of = {
        group: f"G{index:03d}" for index, group in enumerate(group_tuples, start=1)
    }

    manifest = pd.DataFrame(
        {
            "cycle_id": np.arange(1, len(profile) + 1, dtype=int),
            "profile_row": np.arange(1, len(profile) + 1, dtype=int),
            "cooler": label_matrix[:, 0].astype(int),
            "valve": label_matrix[:, 1].astype(int),
            "pump": label_matrix[:, 2].astype(int),
            "accumulator": label_matrix[:, 3].astype(int),
            "stable": profile["stable"].astype(int).to_numpy(),
            "group_id": ["-".join(str(int(v)) for v in row[:4]) for row in label_matrix],
            "group_no": [
                group_tuples.index(tuple(int(v) for v in row[:4])) + 1
                for row in label_matrix
            ],
            "group_code": [
                group_code_of[tuple(int(v) for v in row[:4])] for row in label_matrix
            ],
            "split": [
                split_of_group[tuple(int(v) for v in row[:4])] for row in label_matrix
            ],
            "is_healthy_combo": [
                tuple(int(v) for v in row[:4]) == healthy for row in label_matrix
            ],
        }
    )

    group_rows = []
    for index, group in enumerate(group_tuples, start=1):
        mask = (
            (manifest["cooler"] == group[0])
            & (manifest["valve"] == group[1])
            & (manifest["pump"] == group[2])
            & (manifest["accumulator"] == group[3])
        )
        subset = manifest.loc[mask]
        group_rows.append(
            {
                "group_no": index,
                "group_code": group_code_of[group],
                "group_id": "-".join(str(v) for v in group),
                "cooler": group[0],
                "valve": group[1],
                "pump": group[2],
                "accumulator": group[3],
                "split": split_of_group[group],
                "n_cycles": int(len(subset)),
                "n_stable0": int((subset["stable"] == 0).sum()),
                "n_stable1": int((subset["stable"] == 1).sum()),
            }
        )
    groups_df = pd.DataFrame(group_rows)

    # ----- hard checks -------------------------------------------------
    value_counts = manifest["split"].value_counts().to_dict()
    cycle_counts = {
        split: int(value_counts.get(split, 0)) for split in ("train", "val", "test")
    }
    if cycle_counts != EXPECTED_SPLIT_CYCLES:
        raise ValueError(f"split cycle counts mismatch: {cycle_counts}")

    split_summary = {
        "seed": SEED,
        "n_cycles": int(len(manifest)),
        "n_groups": int(len(group_tuples)),
        "healthy_combo": "-".join(str(v) for v in healthy),
        "healthy_cycles": int(manifest["is_healthy_combo"].sum()),
        "healthy_cycles_expected": EXPECTED_HEALTHY_CYCLES,
        "splits": {},
    }
    if split_summary["healthy_cycles"] != EXPECTED_HEALTHY_CYCLES:
        raise ValueError("full-healthy cycle count mismatch")

    for split in ("train", "val", "test"):
        subset = manifest.loc[manifest["split"] == split]
        class_counts = {
            component: _label_count_dict(subset[component]) for component in COMPONENTS
        }
        levels_complete = {
            component: sorted(subset[component].unique().tolist())
            == sorted(LEVELS[component])
            for component in COMPONENTS
        }
        if not all(levels_complete.values()):
            raise ValueError(f"split {split} does not cover all levels: {levels_complete}")
        split_summary["splits"][split] = {
            "n_groups": int(subset["group_id"].nunique()),
            "n_cycles": int(len(subset)),
            "n_cycles_expected": int(EXPECTED_SPLIT_CYCLES[split]),
            "stable_counts": _label_count_dict(subset["stable"]),
            "class_counts": class_counts,
            "levels_complete": levels_complete,
            "healthy_combo_cycles": int(subset["is_healthy_combo"].sum()),
        }
        if split_summary["splits"][split]["n_groups"] != EXPECTED_SPLIT_SIZES[split]:
            raise ValueError(f"split {split} group count mismatch")
        if split_summary["splits"][split]["n_cycles"] != EXPECTED_SPLIT_CYCLES[split]:
            raise ValueError(f"split {split} cycle count mismatch")

    split_summary["checks"] = {
        "group_count_144": True,
        "split_group_counts_86_29_29": True,
        "split_cycle_counts_1128_518_559": True,
        "healthy_combo_only_in_test": bool(
            manifest.loc[manifest["is_healthy_combo"], "split"].eq("test").all()
        ),
        "each_split_covers_all_levels": True,
    }
    return manifest, groups_df, split_summary


def build_raw_cache(
    raw_dir: Path = RAW_DIR,
    cache_dir: Path = CACHE_DIR,
    force: bool = False,
) -> tuple[dict, dict[str, tuple[int, int]]]:
    """Audit all raw files and write float32 row-major caches.

    Returns the audit dictionary and a dictionary of cache shapes.
    """
    raw_dir = Path(raw_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    needed = [PROFILE_FILE, *SIGNAL_FILES, "documentation.txt", "description.txt"]
    missing = [name for name in needed if not (raw_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw data files under {raw_dir}: {missing}")

    audit: dict = {
        "created_at": now_iso(),
        "uci_dataset": UCI_DATASET,
        "raw_dir": str(raw_dir),
        "expected_cycles": EXPECTED_CYCLES,
        "files": {},
    }
    shapes: dict[str, tuple[int, int]] = {}

    for channel in CHANNELS:
        cache_path = cache_dir / f"{channel}.npy"
        # Always re-audit the raw file so data_audit.json is complete even
        # when an old cache is reused.  The cache is rewritten only when
        # missing or when force=True.
        write_cache = force or not cache_path.exists()
        if cache_path.exists() and not force:
            matrix = np.load(cache_path, mmap_mode="r")
            expected_shape = (EXPECTED_CYCLES, expected_sample_counts()[channel])
            if matrix.shape != expected_shape:
                raise ValueError(f"Bad cache shape for {channel}: {matrix.shape}")
        file_audit, _matrix = audit_signal_file(
            raw_dir / f"{channel}.txt",
            channel,
            cache_dir=cache_dir,
            write_cache=write_cache,
        )
        file_audit["cache_written"] = bool(write_cache)
        audit["files"][channel] = file_audit
        shapes[channel] = (EXPECTED_CYCLES, expected_sample_counts()[channel])

    profile = read_profile(raw_dir / PROFILE_FILE)
    audit["profile"] = {
        "file": PROFILE_FILE,
        "sha256": sha256_file(raw_dir / PROFILE_FILE),
        "rows": int(len(profile)),
        "columns": 5,
        "nonfinite_values": int(profile.isna().sum().sum()),
        "stable_counts": _label_count_dict(profile["stable"]),
        "healthy_cycles": int(
            (
                (profile["cooler"] == HEALTHY_COMBO[0])
                & (profile["valve"] == HEALTHY_COMBO[1])
                & (profile["pump"] == HEALTHY_COMBO[2])
                & (profile["accumulator"] == HEALTHY_COMBO[3])
            ).sum()
        ),
    }
    audit["cache"] = {
        "dir": str(cache_dir),
        "shape": list(next(iter(shapes.values()))) if shapes else None,
        "note": "float32 row-major .npy per channel; rows are cycles in profile order",
    }
    audit["checks"] = {
        "all_14_signal_files_present": True,
        "rows_2205_each": True,
        "sample_counts_6000_600_60": True,
        "no_nonfinite_values": True,
        "profile_rows_2205": True,
        "profile_5_columns": True,
    }
    write_json(cache_dir / "cache_meta.json", audit)
    return audit, shapes


def load_signals(
    cache_dir: Path = CACHE_DIR,
    channels: Iterable[str] | None = None,
    mmap_mode: str | None = "r",
) -> dict[str, np.ndarray]:
    """Load cached raw signals (defaults to memory-mapped float32 arrays)."""
    cache_dir = Path(cache_dir)
    wanted = list(channels) if channels is not None else list(CHANNELS)
    signals: dict[str, np.ndarray] = {}
    for channel in wanted:
        path = cache_dir / f"{channel}.npy"
        if not path.exists():
            raise FileNotFoundError(
                f"Raw cache {path} is missing. Run scripts/prepare.py first."
            )
        signals[channel] = np.load(path, mmap_mode=mmap_mode)
    return signals


def load_manifest(path: Path = PROCESSED_DIR / "manifest.csv") -> pd.DataFrame:
    manifest = pd.read_csv(path)
    if "cycle_id" not in manifest.columns:
        raise ValueError(f"Manifest {path} has no cycle_id column")
    return manifest


def load_audit(path: Path = PROCESSED_DIR / "data_audit.json") -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def prepare_all(
    raw_dir: Path = RAW_DIR,
    cache_dir: Path = CACHE_DIR,
    processed_dir: Path = PROCESSED_DIR,
    force_cache: bool = False,
) -> dict:
    """Audit data, build cache and manifest, and write all data artifacts."""
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit, _shapes = build_raw_cache(raw_dir=raw_dir, cache_dir=cache_dir, force=force_cache)
    profile = read_profile(Path(raw_dir) / PROFILE_FILE)
    manifest, groups, split_summary = build_manifest(profile)

    manifest.to_csv(processed_dir / "manifest.csv", index=False, encoding="utf-8-sig")
    groups.to_csv(processed_dir / "groups.csv", index=False, encoding="utf-8-sig")
    write_json(processed_dir / "data_audit.json", audit)
    write_json(processed_dir / "split_summary.json", split_summary)

    source_files = {}
    for name in [PROFILE_FILE, *SIGNAL_FILES, "documentation.txt", "description.txt"]:
        source_files[name] = sha256_file(Path(raw_dir) / name)
    archive = PROJECT_ROOT / "data" / "_download" / "cms_full.zip"
    data_version = {
        "created_at": now_iso(),
        "dataset": UCI_DATASET,
        "raw_file_sha256": source_files,
        "archive": (
            {
                "path": str(archive),
                "sha256": sha256_file(archive),
                "size_bytes": archive.stat().st_size,
            }
            if archive.exists()
            else None
        ),
        "manifest_sha256": sha256_file(processed_dir / "manifest.csv"),
        "split_summary": split_summary,
    }
    write_json(processed_dir / "data_version.json", data_version)

    return {
        "audit": audit,
        "manifest": manifest,
        "groups": groups,
        "split_summary": split_summary,
        "data_version": data_version,
    }


if __name__ == "__main__":  # pragma: no cover
    result = prepare_all(force_cache=True)
    print(json.dumps(result["split_summary"], ensure_ascii=False, indent=2))
