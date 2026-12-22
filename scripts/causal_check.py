#!/usr/bin/env python
"""Validation-only causal checks for prefix features, imputation, model and alarms.

For each validation cycle we replace the raw data *after* 10 s and, in a
separate run, *after* 30 s.  Outputs computed at or before the cutoff must not
change.  We also repeat the check with FS1 masked to exercise median
imputation + missing indicators, and verify that alarm state up to the cutoff
is unchanged.  Replay-rate invariance is checked with a virtual scheduler
(wall-clock waiting does not enter any feature or model computation).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.alarms import generate_alarms
from hydraulic_diag.constants import (
    CACHE_DIR,
    CAUSAL_DIR,
    CHANNELS,
    COMPONENTS,
    NORMAL_LEVELS,
    PREDICTIONS_DIR,
    PROCESSED_DIR,
    SEED,
    SIGNAL_INFO,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.models import B0Bundle
from hydraulic_diag.utils import now_iso, write_json


def extract_and_predict(
    bundle: B0Bundle,
    signals_subset: dict[str, np.ndarray],
    cycle_ids: np.ndarray,
    missing_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, np.ndarray]]]:
    X_raw = bundle.extractor.extract(
        signals_subset,
        missing_mask=missing_mask,
    )
    X_model = bundle.preprocessor.transform(X_raw)
    prediction = bundle.predict_raw(X_raw)
    return X_raw, X_model, prediction


def minimal_prediction_frame(
    prediction: dict[str, dict[str, np.ndarray]],
    cycle_ids: np.ndarray,
    budget: int,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "cycle_id": np.asarray(cycle_ids, dtype=int),
            "budget": int(budget),
        }
    )
    for component in COMPONENTS:
        frame[f"pred_{component}"] = prediction[component]["label"].astype(int)
        frame[f"score_{component}"] = prediction[component]["score"].astype(float)
    return frame


def candidate_map(frame: pd.DataFrame) -> dict[tuple[int, str], bool]:
    result = {}
    for _, row in frame.iterrows():
        for component in COMPONENTS:
            result[(int(row["cycle_id"]), component)] = (
                int(row[f"pred_{component}"]) != NORMAL_LEVELS[component]
            )
    return result


def alarm_signature(alarms: list[dict], cutoff: int) -> dict[tuple[int, str], tuple]:
    """Alarm state up to a cutoff, ignoring later updates/final grade."""
    result = {}
    for record in alarms:
        if int(record["first_alarm_time"]) > cutoff:
            continue
        history = tuple(
            (int(h["time"]), int(h["predicted_grade"]))
            for h in record["prediction_history"]
            if int(h["time"]) <= cutoff
        )
        result[(int(record["cycle_id"]), record["component"])] = (
            int(record["first_alarm_time"]),
            int(record["grade_at_first_alarm"]),
            history,
        )
    return result


def compare_prediction(pred_a, pred_b) -> dict:
    label_mismatch = 0
    max_abs_diff = 0.0
    per_component = {}
    for component in COMPONENTS:
        a = pred_a[component]
        b = pred_b[component]
        label_equal = np.array_equal(a["label"], b["label"])
        diff = float(np.max(np.abs(a["proba"] - b["proba"])))
        per_component[component] = {
            "label_arrays_equal": bool(label_equal),
            "max_abs_proba_diff": diff,
        }
        label_mismatch += int(np.sum(a["label"] != b["label"]))
        max_abs_diff = max(max_abs_diff, diff)
    return {
        "labels_equal": label_mismatch == 0,
        "n_label_mismatches": int(label_mismatch),
        "max_abs_proba_diff": max_abs_diff,
        "by_component": per_component,
    }


def make_tampered_signals(
    base: dict[str, np.ndarray],
    cutoff_seconds: int,
    seed: int = SEED,
) -> dict[str, np.ndarray]:
    """Copy raw validation cycles and replace data strictly after the cutoff."""
    result = {}
    for channel_index, channel in enumerate(CHANNELS):
        arr = np.array(base[channel], dtype=np.float32, copy=True)
        n_prefix = int(round(cutoff_seconds * SIGNAL_INFO[channel]["fs"]))
        tail = arr[:, n_prefix:]
        if tail.size:
            rng = np.random.default_rng(
                np.random.SeedSequence([int(seed), int(cutoff_seconds), channel_index, 4242])
            )
            mean = float(np.mean(base[channel], dtype=np.float64))
            std = float(np.std(base[channel], dtype=np.float64))
            replacement = rng.normal(
                loc=mean + 8.0 * max(std, 1e-6),
                scale=2.0 * max(std, 1e-6),
                size=tail.shape,
            ).astype(np.float32)
            arr[:, n_prefix:] = replacement
        result[channel] = arr
    return result


def compare_case(
    name: str,
    cutoff: int,
    missing_mask: np.ndarray | None,
    base_signals: dict[str, np.ndarray],
    base_x: dict[int, np.ndarray],
    base_model_x: dict[int, np.ndarray],
    base_pred: dict[int, dict],
    base_frames: dict[int, pd.DataFrame],
    bundles: dict[int, B0Bundle],
    cycle_ids: np.ndarray,
) -> dict:
    tampered = make_tampered_signals(base_signals, cutoff)
    print(f"  tampered case {name} (after {cutoff}s) ...", flush=True)
    tampered_x = {}
    tampered_model_x = {}
    tampered_pred = {}
    tampered_frames = {}
    for budget in (10, 30, 60):
        x_raw, x_model, pred = extract_and_predict(
            bundles[budget], tampered, cycle_ids, missing_mask=missing_mask
        )
        tampered_x[budget] = x_raw
        tampered_model_x[budget] = x_model
        tampered_pred[budget] = pred
        tampered_frames[budget] = minimal_prediction_frame(pred, cycle_ids, budget)
    invariants = []
    sensitivities = []
    for budget in (10, 30, 60):
        if budget <= cutoff:
            feature_equal = bool(
                np.array_equal(base_x[budget], tampered_x[budget], equal_nan=True)
            )
            model_input_equal = bool(
                np.array_equal(base_model_x[budget], tampered_model_x[budget])
            )
            pred_cmp = compare_prediction(base_pred[budget], tampered_pred[budget])
            invariants.append(
                {
                    "budget_seconds": budget,
                    "raw_features_equal": feature_equal,
                    "model_input_equal": model_input_equal,
                    "prediction": pred_cmp,
                }
            )
        else:
            feature_changed = not np.allclose(
                base_x[budget], tampered_x[budget], equal_nan=True
            )
            model_input_changed = not np.array_equal(
                base_model_x[budget], tampered_model_x[budget]
            )
            pred_cmp = compare_prediction(base_pred[budget], tampered_pred[budget])
            sensitivities.append(
                {
                    "budget_seconds": budget,
                    "features_changed": bool(feature_changed),
                    "model_input_changed": bool(model_input_changed),
                    "prediction": pred_cmp,
                }
            )

    # Alarm state up to the cutoff.  For cutoff 10 s a formal alarm is
    # impossible by the two-consecutive-point rule; we still compare the
    # candidate status (normal vs non-normal) at 10 s.
    alarm_checks = {}
    if cutoff == 10:
        base_candidates = candidate_map(base_frames[10])
        tampered_candidates = candidate_map(tampered_frames[10])
        alarm_checks = {
            "candidate_state_equal_at_10": bool(base_candidates == tampered_candidates),
            "formal_alarm_possible_at_10": False,
            "n_candidate_true_base": int(sum(base_candidates.values())),
            "n_candidate_true_tampered": int(sum(tampered_candidates.values())),
        }
    elif cutoff == 30:
        base_alarms = generate_alarms(
            pd.concat([base_frames[10], base_frames[30]], ignore_index=True),
            budgets=(10, 30),
        )
        tampered_alarms = generate_alarms(
            pd.concat(
                [tampered_frames[10], tampered_frames[30]], ignore_index=True
            ),
            budgets=(10, 30),
        )
        signature_base = alarm_signature(base_alarms, 30)
        signature_tampered = alarm_signature(tampered_alarms, 30)
        alarm_checks = {
            "alarm_state_equal_up_to_30": bool(
                signature_base == signature_tampered
            ),
            "candidate_state_equal_at_30": bool(
                candidate_map(base_frames[30])
                == candidate_map(tampered_frames[30])
            ),
            "n_alarms_at_or_before_30_base": int(len(signature_base)),
            "n_alarms_at_or_before_30_tampered": int(len(signature_tampered)),
        }
    passed = (
        all(
            item["raw_features_equal"]
            and item["model_input_equal"]
            and item["prediction"]["labels_equal"]
            and item["prediction"]["max_abs_proba_diff"] == 0.0
            for item in invariants
        )
        and all(
            value is True
            for key, value in alarm_checks.items()
            if key.startswith(("candidate", "alarm"))
        )
    )
    return {
        "case": name,
        "cutoff_seconds": cutoff,
        "n_cycles": int(len(cycle_ids)),
        "invariant_checks": invariants,
        "sensitivity_demonstration": sensitivities,
        "alarm_state_checks": alarm_checks,
        "passed": bool(passed),
    }


def replay_for_speed(
    base_signals: dict[str, np.ndarray],
    cycle_position: int,
    cycle_id: int,
    speed: float,
    bundles: dict[int, B0Bundle],
    virtual_wait_log: list,
) -> tuple[pd.DataFrame, list[dict], dict]:
    """One-cycle virtual replay; speed only affects scheduled waiting."""
    subset = {
        channel: np.asarray(base_signals[channel][cycle_position : cycle_position + 1])
        for channel in CHANNELS
    }
    frames = []
    prediction_by_time = {}
    previous_source_time = 0
    for source_time in (10, 30, 60):
        # The only use of replay speed is the source-to-wall-clock mapping.
        # Waiting is virtual here so the causal test stays fast; no model or
        # feature function receives the speed.
        wait_seconds = (source_time - previous_source_time) / float(speed)
        virtual_wait_log.append(
            {
                "cycle_id": int(cycle_id),
                "speed": float(speed),
                "source_time": int(source_time),
                "virtual_wall_wait": float(wait_seconds),
            }
        )
        previous_source_time = source_time
        bundle = bundles[source_time]
        x_raw, _x_model, pred = extract_and_predict(bundle, subset, np.array([cycle_id]))
        prediction_by_time[source_time] = pred
        frames.append(minimal_prediction_frame(pred, np.array([cycle_id]), source_time))
    frame = pd.concat(frames, ignore_index=True)
    alarms = generate_alarms(frame, budgets=(10, 30, 60))
    labels = {
        source_time: {
            component: int(prediction_by_time[source_time][component]["label"][0])
            for component in COMPONENTS
        }
        for source_time in (10, 30, 60)
    }
    return frame, alarms, labels


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-cycles", type=int, default=20)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    args = parser.parse_args()
    started = now_iso()

    manifest = load_manifest(args.manifest)
    val = manifest.loc[manifest["split"] == "val"].copy()
    cycle_ids = val["cycle_id"].to_numpy(dtype=int)
    signals = load_signals(args.cache_dir)
    base_signals = {
        channel: np.array(signals[channel][cycle_ids - 1], dtype=np.float32, copy=True)
        for channel in CHANNELS
    }
    bundles = {budget: B0Bundle(budget=budget) for budget in (10, 30, 60)}

    # Baseline (no missing channels), recomputed from raw validation signals.
    base_x = {}
    base_model_x = {}
    base_pred = {}
    base_frames = {}
    for budget in (10, 30, 60):
        x_raw, x_model, pred = extract_and_predict(bundles[budget], base_signals, cycle_ids)
        base_x[budget] = x_raw
        base_model_x[budget] = x_model
        base_pred[budget] = pred
        base_frames[budget] = minimal_prediction_frame(pred, cycle_ids, budget)

    # Cross-check against the validation predictions written by evaluate_b0.py.
    predictions_path = PREDICTIONS_DIR / "predictions_b0_val.csv"
    csv_mismatch = None
    if predictions_path.exists():
        saved = pd.read_csv(predictions_path)
        saved = saved.loc[saved["condition"] == "original"]
        csv_mismatch = {}
        for budget in (10, 30, 60):
            part = saved.loc[saved["budget"] == budget].sort_values("cycle_id")
            mismatches = 0
            for component in COMPONENTS:
                mismatches += int(
                    np.sum(
                        part[f"pred_{component}"].to_numpy(dtype=int)
                        != base_pred[budget][component]["label"]
                    )
                )
            csv_mismatch[str(budget)] = mismatches

    # Missing-compensation baseline: FS1 masked for every validation cycle.
    missing_fs1 = np.zeros((len(cycle_ids), len(CHANNELS)), dtype=bool)
    missing_fs1[:, CHANNELS.index("FS1")] = True
    masked_x = {}
    masked_model_x = {}
    masked_pred = {}
    masked_frames = {}
    for budget in (10, 30, 60):
        x_raw, x_model, pred = extract_and_predict(
            bundles[budget], base_signals, cycle_ids, missing_mask=missing_fs1
        )
        masked_x[budget] = x_raw
        masked_model_x[budget] = x_model
        masked_pred[budget] = pred
        masked_frames[budget] = minimal_prediction_frame(pred, cycle_ids, budget)

    checks = []
    checks.append(
        compare_case(
            "original_tamper_after_10s",
            cutoff=10,
            missing_mask=None,
            base_signals=base_signals,
            base_x=base_x,
            base_model_x=base_model_x,
            base_pred=base_pred,
            base_frames=base_frames,
            bundles=bundles,
            cycle_ids=cycle_ids,
        )
    )
    checks.append(
        compare_case(
            "original_tamper_after_30s",
            cutoff=30,
            missing_mask=None,
            base_signals=base_signals,
            base_x=base_x,
            base_model_x=base_model_x,
            base_pred=base_pred,
            base_frames=base_frames,
            bundles=bundles,
            cycle_ids=cycle_ids,
        )
    )
    checks.append(
        compare_case(
            "fs1_masked_tamper_after_10s",
            cutoff=10,
            missing_mask=missing_fs1,
            base_signals=base_signals,
            base_x=masked_x,
            base_model_x=masked_model_x,
            base_pred=masked_pred,
            base_frames=masked_frames,
            bundles=bundles,
            cycle_ids=cycle_ids,
        )
    )
    checks.append(
        compare_case(
            "fs1_masked_tamper_after_30s",
            cutoff=30,
            missing_mask=missing_fs1,
            base_signals=base_signals,
            base_x=masked_x,
            base_model_x=masked_model_x,
            base_pred=masked_pred,
            base_frames=masked_frames,
            bundles=bundles,
            cycle_ids=cycle_ids,
        )
    )

    # Replay-rate invariance with a virtual scheduler.
    virtual_wait_log = []
    replay_ids = cycle_ids[: int(min(args.replay_cycles, len(cycle_ids)))]
    replay_checks = []
    for position, cycle_id in enumerate(replay_ids):
        outputs = {}
        for speed in (1.0, 4.0, 16.0):
            frame, alarms, labels = replay_for_speed(
                base_signals=base_signals,
                cycle_position=position,
                cycle_id=int(cycle_id),
                speed=speed,
                bundles=bundles,
                virtual_wait_log=virtual_wait_log,
            )
            outputs[speed] = (frame, alarms, labels)
        reference_frame, reference_alarms, reference_labels = outputs[1.0]
        labels_equal = all(
            outputs[speed][2] == reference_labels for speed in (4.0, 16.0)
        )
        alarms_equal = all(
            [
                {
                    "component": r["component"],
                    "first_alarm_time": r["first_alarm_time"],
                    "grade": r["grade_at_first_alarm"],
                }
                for r in outputs[speed][1]
            ]
            == [
                {
                    "component": r["component"],
                    "first_alarm_time": r["first_alarm_time"],
                    "grade": r["grade_at_first_alarm"],
                }
                for r in reference_alarms
            ]
            for speed in (4.0, 16.0)
        )
        replay_checks.append(
            {
                "cycle_id": int(cycle_id),
                "labels_equal_across_speeds": bool(labels_equal),
                "alarms_equal_across_speeds": bool(alarms_equal),
            }
        )
    replay_passed = all(
        check["labels_equal_across_speeds"] and check["alarms_equal_across_speeds"]
        for check in replay_checks
    )

    all_passed = bool(all(check["passed"] for check in checks) and replay_passed)
    result = {
        "created_at": started,
        "finished_at": now_iso(),
        "scope": (
            "validation split only (518 cycles); test labels and test signals were not used"
        ),
        "n_cycles": int(len(cycle_ids)),
        "tamper_method": (
            "replace all raw samples strictly after the cutoff with deterministic "
            "Gaussian values shifted far from the original channel distribution; "
            "the same cycle prefix is left byte-for-byte unchanged"
        ),
        "missing_compensation_method": (
            "FS1 is masked for the complete cycle via a boolean missing mask; "
            "the preprocessor applies training-fold medians and appends six "
            "missing indicators for the channel"
        ),
        "checks": checks,
        "replay_speed_check": {
            "speeds": [1.0, 4.0, 16.0],
            "n_cycles": int(len(replay_checks)),
            "method": (
                "virtual replay scheduler: replay speed affects only the planned "
                "wall-clock wait; features/models are evaluated from source-time "
                "prefixes, and first alarm times are source-cycle seconds"
            ),
            "per_cycle": replay_checks,
            "passed": bool(replay_passed),
        },
        "csv_cross_check_mismatch_by_budget": csv_mismatch,
        "passed": all_passed,
        "notes": [
            "For each tampered run, outputs at and before the cutoff are compared exactly: raw features, model input (after imputation/standardization), labels, probabilities and alarm state.",
            "Outputs after the cutoff are also counted and changed, demonstrating that the tamper is effective; they are not part of the invariance requirement.",
            "Replay-rate waiting is virtual in this automated check to avoid a 60 s wall-clock run; no prediction or feature function receives the speed value.",
        ],
    }
    write_json(CAUSAL_DIR / "causal_check.json", result)

    # Markdown summary.
    rows = []
    for check in checks:
        invariant_desc = ", ".join(
            f"{item['budget_seconds']}s" for item in check["invariant_checks"]
        )
        max_diff = max(
            item["prediction"]["max_abs_proba_diff"]
            for item in check["invariant_checks"]
        )
        sensitive = ", ".join(
            f"{item['budget_seconds']}s"
            for item in check["sensitivity_demonstration"]
            if item["prediction"]["n_label_mismatches"] > 0
        )
        alarm_ok = "是"
        if "alarm_state_equal_up_to_30" in check["alarm_state_checks"]:
            alarm_ok = "是" if check["alarm_state_checks"]["alarm_state_equal_up_to_30"] else "否"
        elif "candidate_state_equal_at_10" in check["alarm_state_checks"]:
            alarm_ok = (
                "是"
                if check["alarm_state_checks"]["candidate_state_equal_at_10"]
                else "否"
            )
        rows.append(
            [
                check["case"],
                invariant_desc,
                f"{max_diff:.3g}",
                alarm_ok,
                "通过" if check["passed"] else "未通过",
                sensitive if sensitive else "—",
            ]
        )
    md_lines = [
        "# 因果检查报告",
        "",
        f"生成时间：{result['finished_at']}",
        "",
        f"范围：验证集 {len(cycle_ids)} 个周期；未使用测试集标签或测试集信号。",
        "",
        "## 方法",
        "",
        "- **未来输入篡改**：分别把一个周期 10 s 之后、30 s 之后的原始采样全部替换为远离原分布的确定性数值；截断点之前的原始采样保持不变。",
        "- **不变量**：截断点及之前所有输出（原始特征、缺失补偿/标准化后的模型输入、模型标签与概率、告警候选/正式告警状态）必须完全不变。",
        "- **缺失补偿**：完整屏蔽 FS1（布尔缺失掩码）后重复同样检查，覆盖训练集中位数补偿与缺失标记。",
        "- **覆盖层次**：特征计算、预处理、模型、告警状态逐一比较；同时记录截断点之后的输出确实发生变化，证明篡改有效。",
        "- **回放倍率**：虚拟调度下以 1x/4x/16x 回放；倍率只改变调度等待，不进入特征、模型或告警状态。报警时间记录为源周期秒数。",
        "",
        "## 结果",
        "",
        "| 检查 | 必须不变的预算 | 最大概率差 | 截断点前告警状态一致 | 通过 | 截断点后确实变化 |",
        "|---|---|---|---|---|---|",
        *[
            "| " + " | ".join(str(v) for v in row) + " |"
            for row in rows
        ],
        "",
        f"- 回放倍率检查：{len(replay_checks)} 个验证周期，1x/4x/16x 下标签与完整告警记录均一致 = **{'通过' if replay_passed else '未通过'}**。",
        f"- 验证集预测 CSV 交叉核对：{csv_mismatch if csv_mismatch else '无'}（不同预算下与重新从原始周期计算结果的标签不一致数；期望为 0）。",
        f"- 总结果：**{'全部通过' if all_passed else '存在未通过项'}**。",
        "",
        "## 边界说明",
        "",
        "- 本检查验证的是固定 B0 的特征/模型/参考告警状态机在验证集上的前缀因果性。最终回放界面还应由丙在真实系统中按源时间回放核查；界面不得在当前时点显示未来曲线或真值。",
        "- 本报告的回放倍率为虚拟调度；模型本身完全不接收倍率参数。",
        "- 原始数据集没有缺失值。缺失补偿专项检查使用显式 FS1 屏蔽掩码，而不是把缺失当作 0 或删除周期。",
        "",
        "详细机器可读结果：`outputs/causal/causal_check.json`。",
    ]
    (CAUSAL_DIR / "causal_check.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(json.dumps({"passed": all_passed, "checks": len(checks), "replay_passed": replay_passed}, ensure_ascii=False, indent=2))
    print(f"Written {CAUSAL_DIR / 'causal_check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
