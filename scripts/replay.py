#!/usr/bin/env python
"""Replay hydraulic cycles with B0 or optionally fused B1/B2 models."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.alarms import ALARM_TIMES, generate_alarms
from hydraulic_diag.constants import (
    CACHE_DIR,
    CHANNEL_INDEX,
    COMPONENT_CN,
    COMPONENTS,
    LEVEL_CN,
    MODELS_DIR,
    NORMAL_LEVELS,
    SIGNAL_INFO,
)
from hydraulic_diag.data import load_signals
from hydraulic_diag.fusion import FusionWeights, PrefixFusion
from hydraulic_diag.models import B0Bundle
from hydraulic_diag.perturbations import build_condition_data


def print_signal(channel: str, prefix: dict[str, np.ndarray]) -> None:
    info = SIGNAL_INFO[channel]
    # One point per second, scaled using only the currently visible range.
    means = prefix[channel][0].reshape(-1, info["fs"]).mean(axis=1)
    low, high = float(means.min()), float(means.max())
    levels = "▁▂▃▄▅▆▇█"
    if high > low:
        scaled = np.rint((means - low) / (high - low) * (len(levels) - 1))
        curve = "".join(levels[index] for index in scaled.astype(int))
    else:
        curve = levels[0] * len(means)
    print(f"  {channel} {info['group']} [{info['unit']}]  {curve}  {low:.3f}–{high:.3f}")


def replay_cycle(
    cycle_id: int,
    signals: dict[str, np.ndarray],
    bundles: dict[int, B0Bundle],
    condition: str,
    speed: float,
    no_wait: bool,
    fusion_weights: FusionWeights | None = None,
) -> None:
    cycle, missing = build_condition_data(
        signals, [cycle_id], condition, train_channel_std={}
    )
    fs1_missing = bool(missing[0, CHANNEL_INDEX["FS1"]])
    frames = []
    fusion = PrefixFusion(fusion_weights) if fusion_weights is not None else None
    name = bundles[10].meta["scheme"] + (" 融合" if fusion else "")
    print(f"\n=== {name} 周期 {cycle_id} | 缺失传感器: {'FS1' if fs1_missing else '无'} ===", flush=True)
    started = time.monotonic()
    for count, seconds in enumerate(ALARM_TIMES, start=1):
        if not no_wait:
            time.sleep(max(0.0, seconds / speed - (time.monotonic() - started)))

        prefix = {
            name: waveform[:, : seconds * SIGNAL_INFO[name]["fs"]]
            for name, waveform in cycle.items()
        }
        bundle = bundles[seconds]
        features = bundle.extractor.extract(prefix, missing_mask=missing)
        frame = bundle.prediction_frame(
            features, [cycle_id], condition=condition, split="replay", missing_mask=missing,
            fusion=fusion,
        )
        frames.append(frame)
        # The offline rule also accepts a prefix of the diagnosis times.
        alarms = {
            alarm["component"]: alarm
            for alarm in generate_alarms(pd.concat(frames, ignore_index=True), ALARM_TIMES[:count])
        }

        print(f"\n[源时间 {seconds:02d} s] 0–{seconds} s 信号（每秒均值）")
        for channel in ("PS1", "FS2" if fs1_missing else "FS1", "TS1"):
            print_signal(channel, prefix)
        row = frame.iloc[0]
        for part in COMPONENTS:
            grade = int(row[f"pred_{part}"])
            score = float(row[f"score_{part}"])
            status = "正常" if grade == NORMAL_LEVELS[part] else "异常候选"
            alarm = alarms.get(part)
            if alarm:
                first = alarm["first_alarm_time"]
                if first == seconds:
                    status = f"正式告警（首次 {first} s）"
                else:
                    updated = alarm["updates"] and alarm["updates"][-1]["time"] == seconds
                    status += f" | 已告警（首次 {first} s）"
                    if updated:
                        status += " | 等级更新"
            print(f"  {COMPONENT_CN[part]}: {grade} {LEVEL_CN[part][grade]} | 得分 {score:.4f} | {status}")
        sys.stdout.flush()
    print(f"周期 {cycle_id} 结束，告警状态已重置。", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=["B0", "B1", "B2"], default="B0")
    parser.add_argument("--fusion", action="store_true", help="apply B1/B2 prefix fusion")
    parser.add_argument("--cycle", type=int, nargs="+", required=True, help="one or more 1-based cycle IDs")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (default: 1)")
    parser.add_argument("--no-wait", action="store_true", help="show all replay steps immediately")
    parser.add_argument("--mask-fs1", action="store_true", help="mark FS1 missing throughout the cycle")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    if args.fusion and args.scheme == "B0":
        parser.error("--fusion requires --scheme B1 or B2")
    weights = FusionWeights.load() if args.fusion else None
    if not math.isfinite(args.speed) or args.speed <= 0:
        parser.error("--speed must be a positive finite number")
    try:
        signals = load_signals(args.cache_dir)
        cycle_count = signals["PS1"].shape[0]
        for cycle_id in args.cycle:
            if not 1 <= cycle_id <= cycle_count:
                parser.error(f"--cycle {cycle_id} is outside 1–{cycle_count}")
        bundles = {
            seconds: B0Bundle(seconds, args.models_dir, scheme=args.scheme)
            for seconds in ALARM_TIMES
        }
    except FileNotFoundError as exc:
        parser.exit(1, f"回放输入缺失: {exc}\n")

    condition = "mask_fs1" if args.mask_fs1 else "original"
    for cycle_id in args.cycle:
        replay_cycle(cycle_id, signals, bundles, condition, args.speed, args.no_wait, weights)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
