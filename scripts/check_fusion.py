"""Check single-cycle fused predictions against batch validation and time each prefix."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from benchmark import summarize_latency
from hydraulic_diag.constants import (
    BENCHMARK_DIR, BUDGETS, CONDITION_ORDER, PERTURBATION_DIR, PREDICTIONS_DIR, SIGNAL_INFO,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.fusion import FusionWeights, PrefixFusion
from hydraulic_diag.models import B0Bundle
from hydraulic_diag.perturbations import build_condition_data
from hydraulic_diag.utils import environment_info, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", required=True, choices=["B1", "B2"])
    scheme = parser.parse_args().scheme
    key = scheme.lower() + "_fused"
    reference = pd.read_csv(PREDICTIONS_DIR / f"predictions_{key}_val.csv").set_index(
        ["condition", "cycle_id", "budget"], verify_integrity=True
    )
    columns = [c for c in reference if c.startswith(("pred_", "score_", "proba_"))]
    manifest = load_manifest()
    ids = manifest.loc[manifest.split == "val", "cycle_id"].to_list()
    signals = load_signals()
    noise = read_json(PERTURBATION_DIR / "perturbation_meta.json")
    bundles = {t: B0Bundle(t, scheme=scheme) for t in BUDGETS}
    weights = FusionWeights.load()
    timings = {t: [] for t in BUDGETS}
    checked = {}
    for condition in CONDITION_ORDER:
        cases = ids if condition == "original" else [2, 7, 215, 477, 560, 673]
        for cycle_id in cases:
            cycle, mask = build_condition_data(
                signals, [cycle_id], condition, noise["train_channel_std"], seed=noise["seed"]
            )
            fusion = PrefixFusion(weights)
            for t, bundle in bundles.items():
                prefix = {c: x[:, : t * SIGNAL_INFO[c]["fs"]] for c, x in cycle.items()}
                start = time.perf_counter()
                raw = bundle.extractor.extract(prefix, missing_mask=mask)
                frame = bundle.prediction_frame(
                    raw, [cycle_id], condition, "val", missing_mask=mask, fusion=fusion
                )
                if condition == "original":
                    timings[t].append(time.perf_counter() - start)
                expected = reference.loc[(condition, cycle_id, t), columns]
                np.testing.assert_allclose(
                    frame[columns].to_numpy(dtype=float)[0], expected.to_numpy(dtype=float),
                    rtol=0, atol=1e-12, err_msg=f"{scheme} {condition} cycle {cycle_id} at {t}s",
                )
        checked[condition] = len(cases)
        print(f"{scheme} {condition}: {len(cases)} cycles matched", flush=True)
    memory = psutil.Process().memory_info()
    write_json(BENCHMARK_DIR / "round2" / f"performance_{key}.json", {
        "scheme": scheme, "fusion": vars(weights), "environment": environment_info(),
        "checked_validation_cycles": checked,
        "scope": "Original input, one cycle at a time. Includes features, preprocessing, "
                 "forests, probability fusion and prediction frame. Excludes IO, alarms and UI.",
        "latency_ms": {str(t): summarize_latency(samples) for t, samples in timings.items()},
        "peak_working_set_bytes": getattr(memory, "peak_wset", None),
    })


if __name__ == "__main__":
    main()
