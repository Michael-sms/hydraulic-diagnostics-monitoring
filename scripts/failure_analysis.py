#!/usr/bin/env python
"""Validation-set B0 failure analysis for handing off to member B (乙)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    ANALYSIS_DIR,
    BUDGETS,
    COMPONENT_CN,
    COMPONENTS,
    CHANNELS,
    CONDITION_ORDER,
    FIGURES_DIR,
    LEVELS,
    METRICS_DIR,
    PREDICTIONS_DIR,
    SEED,
)
from hydraulic_diag.data import load_manifest
from hydraulic_diag.evaluation import attach_truth
from hydraulic_diag.features import channel_feature_matrix
from hydraulic_diag.models import B0Bundle, load_train_val_features
from hydraulic_diag.utils import now_iso, read_json, write_json


def md_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines)


def grouped_permutation_importance(
    X_model: np.ndarray,
    model,
    y_true: np.ndarray,
    feature_order: list[str],
    component: str,
    budget_seconds: int,
    n_repeats: int = 5,
    seed: int = SEED,
) -> dict[str, dict]:
    """Macro-F1 drop when all features of one channel are permuted together."""
    labels = list(LEVELS[component])
    baseline = float(
        f1_score(
            y_true,
            model.predict(X_model),
            labels=labels,
            average="macro",
            zero_division=0,
        )
    )
    rows: dict[str, dict] = {}
    n_cycles = X_model.shape[0]
    for channel_index, channel in enumerate(CHANNELS):
        # Build the complete block of raw and missing-indicator columns of a channel.
        indices = channel_feature_matrix(X_model, feature_order, channel)
        drops = []
        for repeat in range(n_repeats):
            rng = np.random.default_rng(
                np.random.SeedSequence(
                    [
                        seed,
                        int(budget_seconds),
                        COMPONENTS.index(component),
                        channel_index,
                        repeat,
                    ]
                )
            )
            permutation = rng.permutation(n_cycles)
            permuted = X_model.copy()
            permuted[:, indices] = X_model[permutation][:, indices]
            score = float(
                f1_score(
                    y_true,
                    model.predict(permuted),
                    labels=labels,
                    average="macro",
                    zero_division=0,
                )
            )
            drops.append(baseline - score)
        rows[channel] = {
            "baseline_macro_f1": baseline,
            "mean_macro_f1_drop": float(np.mean(drops)),
            "std_macro_f1_drop": float(np.std(drops, ddof=0)),
            "repeats": int(n_repeats),
        }
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--permutation-budgets",
        nargs="+",
        type=int,
        default=[10, 30, 60],
    )
    args = parser.parse_args()

    manifest = load_manifest()
    predictions = pd.read_csv(PREDICTIONS_DIR / "predictions_b0_val.csv")
    if set(predictions["condition"].unique()) != {"original"}:
        predictions = predictions.loc[predictions["condition"] == "original"].copy()
    predictions = attach_truth(predictions, manifest)
    validation_metrics = read_json(METRICS_DIR / "metrics_b0_val.json")
    condition_metrics = validation_metrics["metrics"]["original"]
    validation_conditions_60s = {}
    for condition in CONDITION_ORDER:
        block = validation_metrics["metrics"].get(condition)
        if not block or "60" not in block.get("diagnosis", {}):
            continue
        diagnosis_60 = block["diagnosis"]["60"]
        validation_conditions_60s[condition] = {
            "display": block.get("display", condition),
            "average_macro_f1": diagnosis_60["average_macro_f1"],
            "component_macro_f1": {
                component: diagnosis_60["components"][component]["macro_f1"]
                for component in COMPONENTS
            },
            "alarm_f1": block["alarm_metrics"]["f1"],
            "alarm_grade_accuracy": block["alarm_metrics"]["alarm_grade_accuracy"],
        }

    # -------- per-budget diagnostic metrics ---------------------------
    budget_summary = {}
    for b in BUDGETS:
        block = condition_metrics["diagnosis"][str(b)]
        budget_summary[str(b)] = {
            "average_macro_f1": block["average_macro_f1"],
            "strict_joint_accuracy": block["strict_joint_accuracy"],
            "component_macro_f1": {
                c: block["components"][c]["macro_f1"] for c in COMPONENTS
            },
            "component_accuracy": {
                c: block["components"][c]["accuracy"] for c in COMPONENTS
            },
        }

    # -------- confusion pairs at 60 s --------------------------------
    val60 = predictions.loc[predictions["budget"] == 60].copy()
    confusion_rows = []
    component_confusion = {}
    for component in COMPONENTS:
        levels = LEVELS[component]
        matrix = pd.crosstab(
            pd.Categorical(val60[f"true_{component}"], categories=levels),
            pd.Categorical(val60[f"pred_{component}"], categories=levels),
            dropna=False,
        ).to_numpy()
        component_confusion[component] = {
            "labels": levels,
            "matrix": matrix.tolist(),
        }
        true_support = matrix.sum(axis=1)
        for i, true_label in enumerate(levels):
            for j, pred_label in enumerate(levels):
                if i == j or matrix[i, j] == 0:
                    continue
                confusion_rows.append(
                    {
                        "component": component,
                        "true_label": int(true_label),
                        "predicted_label": int(pred_label),
                        "count": int(matrix[i, j]),
                        "true_support": int(true_support[i]),
                        "rate_within_true_class": float(
                            matrix[i, j] / true_support[i]
                        )
                        if true_support[i]
                        else 0.0,
                    }
                )
    confusion_df = pd.DataFrame(confusion_rows).sort_values(
        ["count", "rate_within_true_class"], ascending=False
    )
    confusion_df.to_csv(
        ANALYSIS_DIR / "top_confusion_pairs_val_60s.csv",
        index=False,
        encoding="utf-8-sig",
    )
    top_pairs = confusion_df.head(12).to_dict(orient="records")

    worst_class_recall = []
    for component in COMPONENTS:
        for level, recall in condition_metrics["diagnosis"]["60"]["components"][
            component
        ]["per_class_recall"].items():
            worst_class_recall.append(
                {
                    "component": component,
                    "label": int(level),
                    "recall": float(recall),
                    "support": condition_metrics["diagnosis"]["60"]["components"][
                        component
                    ]["support"][level],
                }
            )
    worst_class_recall = sorted(worst_class_recall, key=lambda x: x["recall"])

    # -------- impurity- and permutation-based channel importance ------
    importance_frames = []
    for b in BUDGETS:
        path = ROOT / "outputs" / "models" / "b0" / f"budget_{b}" / "feature_importances.csv"
        imp = pd.read_csv(path)
        imp["channel"] = imp["feature"].str.split("_").str[0]
        grouped = (
            imp.groupby(["budget_seconds", "component", "channel"], as_index=False)[
                "importance"
            ]
            .sum()
            .sort_values(["component", "importance"], ascending=[True, False])
        )
        t = (
            grouped.groupby(["budget_seconds", "component"])["importance"]
            .transform("sum")
            .rename("total_importance")
        )
        grouped["importance_share"] = grouped["importance"] / t
        importance_frames.append(grouped)
    impurity_all = pd.concat(importance_frames, ignore_index=True)
    impurity_all.to_csv(
        ANALYSIS_DIR / "channel_impurity_importance_val.csv",
        index=False,
        encoding="utf-8-sig",
    )

    permutation_rows = []
    for b in args.permutation_budgets:
        budget = int(b)
        bundle = B0Bundle(budget=budget)
        cache = load_train_val_features(budget)
        X_val = bundle.preprocessor.transform(cache["X_raw_val"])
        val_cycle_ids = cache["val_cycle_ids"].astype(int)
        y_by_component = {
            comp: manifest.set_index("cycle_id").loc[val_cycle_ids, comp].to_numpy(dtype=int)
            for comp in COMPONENTS
        }
        for component in COMPONENTS:
            rows = grouped_permutation_importance(
                X_model=X_val,
                model=bundle.models[component],
                y_true=y_by_component[component],
                feature_order=bundle.preprocessor.feature_order_model,
                component=component,
                budget_seconds=budget,
                n_repeats=args.repeats,
                seed=SEED,
            )
            for channel, values in rows.items():
                permutation_rows.append(
                    {
                        "budget_seconds": budget,
                        "component": component,
                        "channel": channel,
                        **values,
                    }
                )
            print(f"permutation importance done: {budget}s {component}", flush=True)
    permutation_all = pd.DataFrame(permutation_rows)
    permutation_all.to_csv(
        ANALYSIS_DIR / "channel_permutation_importance_val.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # Mean across components for easy 10 vs 60 comparison.
    channel_budget = (
        permutation_all.groupby(["budget_seconds", "channel"], as_index=False)[
            "mean_macro_f1_drop"
        ]
        .mean()
        .rename(columns={"mean_macro_f1_drop": "mean_importance_drop"})
    )
    pivot = channel_budget.pivot(
        index="channel", columns="budget_seconds", values="mean_importance_drop"
    )
    if 10 in pivot.columns and 60 in pivot.columns:
        pivot["delta_60_minus_10"] = pivot[60] - pivot[10]
    pivot = pivot.sort_values(
        "delta_60_minus_10" if "delta_60_minus_10" in pivot.columns else pivot.columns[0],
        ascending=False,
    )
    pivot.to_csv(
        ANALYSIS_DIR / "channel_importance_10_vs_60_val.csv",
        encoding="utf-8-sig",
    )

    # -------- stability stratification -------------------------------
    stability_rows = []
    stable_block = condition_metrics["stability"]["0"]
    unstable_block = condition_metrics["stability"]["1"]
    for stable_value, block in (("0", stable_block), ("1", unstable_block)):
        diagnosis60 = block["diagnosis"].get("60", {})
        stability_rows.append(
            {
                "stable_flag": int(stable_value),
                "n_cycles": block["n_cycles"],
                "average_macro_f1_60": diagnosis60.get("average_macro_f1"),
                "strict_joint_accuracy_60": diagnosis60.get("strict_joint_accuracy"),
                **{
                    f"{comp}_macro_f1_60": diagnosis60.get("components", {})
                    .get(comp, {})
                    .get("macro_f1")
                    for comp in COMPONENTS
                },
            }
        )
    stability_df = pd.DataFrame(stability_rows)
    stability_df.to_csv(
        ANALYSIS_DIR / "stability_stratification_val.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # -------- error candidate cases at 60 s -------------------------
    keep = [
        "cycle_id",
        "stable",
        "group_id",
        *[
            col
            for col in val60.columns
            if col.startswith("pred_") or col.startswith("score_") or col.startswith("true_")
        ],
    ]
    keep = list(dict.fromkeys(keep))
    error_df = val60[keep].copy()
    error_df["errors"] = 0
    error_detail = []
    for component in COMPONENTS:
        wrong = (
            error_df[f"true_{component}"].astype(int)
            != error_df[f"pred_{component}"].astype(int)
        )
        error_df["errors"] += wrong.astype(int)
        error_detail.append(
            np.where(
                wrong,
                component + ":"
                + error_df[f"true_{component}"].astype(str)
                + "->"
                + error_df[f"pred_{component}"].astype(str),
                "",
            )
        )
    error_df["error_detail"] = [
        ";".join([part for part in row if part]) for row in zip(*error_detail)
    ]
    error_df = error_df.loc[error_df["errors"] > 0].sort_values(
        ["errors", "cycle_id"], ascending=[False, True]
    )
    error_df.to_csv(
        ANALYSIS_DIR / "error_cases_val_60s.csv",
        index=False,
        encoding="utf-8-sig",
    )
    top_errors = error_df.head(15).to_dict(orient="records")

    # -------- figures ------------------------------------------------
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, component in zip(axes.flat, COMPONENTS):
        levels = LEVELS[component]
        matrix = np.asarray(component_confusion[component]["matrix"])
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_title(f"Validation, 60 s: {component}")
        ax.set_xticks(range(len(levels)), labels=[str(v) for v in levels])
        ax.set_yticks(range(len(levels)), labels=[str(v) for v in levels])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black",
                    fontsize=8,
                )
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_confusion_val_60s.png", bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    avg = [budget_summary[str(b)]["average_macro_f1"] for b in BUDGETS]
    joint = [budget_summary[str(b)]["strict_joint_accuracy"] for b in BUDGETS]
    x = np.arange(len(BUDGETS))
    ax.plot(x, avg, marker="o", label="Average Macro-F1")
    ax.plot(x, joint, marker="s", label="Strict joint accuracy")
    ax.set_xticks(x, labels=[f"{b} s" for b in BUDGETS])
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Validation score")
    ax.set_title("B0 validation performance by observation budget")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_macro_f1_by_budget_val.png", bbox_inches="tight")
    plt.close(fig)

    p60 = permutation_all.loc[permutation_all["budget_seconds"] == 60]
    heat = p60.pivot(index="component", columns="channel", values="mean_macro_f1_drop")
    heat = heat.reindex(index=COMPONENTS, columns=[c for c in p60["channel"].unique()])
    fig, ax = plt.subplots(figsize=(12, 3.6))
    image = ax.imshow(heat.to_numpy(), aspect="auto", cmap="viridis")
    ax.set_xticks(range(heat.shape[1]), labels=heat.columns, rotation=45, ha="right")
    ax.set_yticks(range(heat.shape[0]), labels=heat.index)
    ax.set_title("Grouped permutation importance (Macro-F1 drop), validation 60 s")
    fig.colorbar(image, ax=ax, label="Macro-F1 drop")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_channel_importance_val_60s.png", bbox_inches="tight")
    plt.close(fig)

    if "delta_60_minus_10" in pivot.columns:
        change = pivot["delta_60_minus_10"].sort_values()
        fig, ax = plt.subplots(figsize=(9, 5))
        colors = ["#c0392b" if value < 0 else "#27ae60" for value in change.values]
        ax.barh(change.index, change.values, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Importance change (60 s minus 10 s), averaged over components")
        ax.set_title("Which channels change reliance with longer observation?")
        fig.tight_layout()
        fig.savefig(
            FIGURES_DIR / "fig_channel_importance_change_10_to_60_val.png",
            bbox_inches="tight",
        )
        plt.close(fig)

    # -------- conclusions -------------------------------------------
    comp_error_rate = {
        c: 1.0 - budget_summary["60"]["component_accuracy"][c] for c in COMPONENTS
    }
    comp_macro = {
        c: budget_summary["60"]["component_macro_f1"][c] for c in COMPONENTS
    }
    most_confused_by_accuracy = max(comp_error_rate, key=comp_error_rate.get)
    most_difficult_by_macro = min(comp_macro, key=comp_macro.get)
    same_component = most_confused_by_accuracy == most_difficult_by_macro
    component_delta_60_10 = {
        c: budget_summary["60"]["component_macro_f1"][c]
        - budget_summary["10"]["component_macro_f1"][c]
        for c in COMPONENTS
    }
    average_delta_60_10 = (
        budget_summary["60"]["average_macro_f1"]
        - budget_summary["10"]["average_macro_f1"]
    )
    joint_delta_60_10 = (
        budget_summary["60"]["strict_joint_accuracy"]
        - budget_summary["10"]["strict_joint_accuracy"]
    )
    increased_components = [
        c for c in sorted(COMPONENTS, key=component_delta_60_10.get, reverse=True)
        if component_delta_60_10[c] > 0
    ]
    decreased_components = [
        c for c in sorted(COMPONENTS, key=component_delta_60_10.get)
        if component_delta_60_10[c] < 0
    ]
    if same_component:
        component_confusion_sentence = (
            f"按**部件准确率**和**Macro-F1**两种口径，最易混淆的均为 "
            f"**{COMPONENT_CN[most_confused_by_accuracy]}（{most_confused_by_accuracy}，"
            f"错误率 {comp_error_rate[most_confused_by_accuracy]:.1%}，"
            f"Macro-F1={comp_macro[most_confused_by_accuracy]:.4f}）**。"
        )
    else:
        component_confusion_sentence = (
            f"按**部件准确率**看，最易混淆的是 "
            f"**{COMPONENT_CN[most_confused_by_accuracy]}（{most_confused_by_accuracy}，"
            f"错误率 {comp_error_rate[most_confused_by_accuracy]:.1%}）**；"
            f"按 Macro-F1 最低看是 **{COMPONENT_CN[most_difficult_by_macro]}"
            f"（{most_difficult_by_macro}，Macro-F1={comp_macro[most_difficult_by_macro]:.4f}）**。"
            "两种口径不完全一致，建议乙同时关注这两个部件。"
        )
    worst_recall_text = "、".join(
        f"{COMPONENT_CN[w['component']]} {w['label']} 档（Recall {w['recall']:.2f}，"
        f"支持 {w['support']}）"
        for w in worst_class_recall[:4]
    )
    top_tail = pivot.tail(3)["delta_60_minus_10"].to_dict() if "delta_60_minus_10" in pivot.columns else {}
    top_head = pivot.head(3)["delta_60_minus_10"].to_dict() if "delta_60_minus_10" in pivot.columns else {}
    conclusions = {
        "analysis_scope": "validation split only; test labels not used for this analysis",
        "most_confused_component_by_accuracy": {
            "component": most_confused_by_accuracy,
            "error_rate": comp_error_rate[most_confused_by_accuracy],
        },
        "most_difficult_component_by_macro_f1": {
            "component": most_difficult_by_macro,
            "macro_f1": comp_macro[most_difficult_by_macro],
        },
        "lowest_recall_levels": worst_class_recall[:6],
        "top_confusion_pairs": top_pairs,
        "largest_importance_increase_10_to_60": {
            str(k): float(v) for k, v in top_head.items()
        },
        "largest_importance_decrease_10_to_60": {
            str(k): float(v) for k, v in top_tail.items()
        },
        "budget_delta_60_minus_10": {
            "average_macro_f1": float(average_delta_60_10),
            "strict_joint_accuracy": float(joint_delta_60_10),
            "by_component_macro_f1": {
                c: float(component_delta_60_10[c]) for c in COMPONENTS
            },
        },
        "channel_importance_60s_top_by_component": {
            component: (
                p60.loc[p60["component"] == component]
                .sort_values("mean_macro_f1_drop", ascending=False)
                .head(3)[["channel", "mean_macro_f1_drop"]]
                .to_dict(orient="records")
            )
            for component in COMPONENTS
        },
        "interpretation_caveat": (
            "Feature and permutation importance describe model reliance under the "
            "training distribution; they are not proof of a physical causal mechanism."
        ),
    }

    payload = {
        "created_at": now_iso(),
        "scope": "validation (518 cycles); 60 s primary; no test labels used for this analysis",
        "metrics_by_budget": budget_summary,
        "component_confusion_60s": component_confusion,
        "top_confusion_pairs_60s": top_pairs,
        "worst_class_recall_60s": worst_class_recall,
        "permutation_importance": {
            "budgets": args.permutation_budgets,
            "repeats": args.repeats,
            "definition": "Macro-F1 drop from permuting all features of one channel",
            "rows": permutation_all.to_dict(orient="records"),
        },
        "channel_importance_10_vs_60": pivot.reset_index().to_dict(orient="records"),
        "stability": stability_rows,
        "error_case_count": int(len(error_df)),
        "top_error_cases": top_errors,
        "validation_conditions_60s": validation_conditions_60s,
        "conclusions": conclusions,
    }
    write_json(ANALYSIS_DIR / "failure_analysis.json", payload)

    # -------- markdown summary --------------------------------------
    top_pair_rows = [
        [
            p["component"],
            p["true_label"],
            p["predicted_label"],
            p["count"],
            p["true_support"],
            f"{p['rate_within_true_class']:.1%}",
        ]
        for p in top_pairs
    ]
    budget_rows = []
    for b in BUDGETS:
        s = budget_summary[str(b)]
        budget_rows.append(
            [
                f"{b} s",
                f"{s['average_macro_f1']:.4f}",
                f"{s['strict_joint_accuracy']:.4f}",
                *[f"{s['component_macro_f1'][c]:.4f}" for c in COMPONENTS],
            ]
        )
    channel10_60 = pivot.reset_index()
    ch_rows = []
    for _, row in channel10_60.iterrows():
        ch_rows.append(
            [
                row["channel"],
                f"{row.get(10, float('nan')):.4f}",
                f"{row.get(30, float('nan')):.4f}",
                f"{row.get(60, float('nan')):.4f}",
                f"{row.get('delta_60_minus_10', float('nan')):+.4f}",
            ]
        )
    top_ch_rows = []
    for component in COMPONENTS:
        part = (
            p60.loc[p60["component"] == component]
            .sort_values("mean_macro_f1_drop", ascending=False)
            .head(4)
        )
        top_ch_rows.append(
            [
                component,
                "; ".join(
                    f"{r['channel']} ({r['mean_macro_f1_drop']:.4f})"
                    for _, r in part.iterrows()
                ),
            ]
        )
    worst_rows = [
        [
            w["component"],
            w["label"],
            f"{w['recall']:.3f}",
            w["support"],
        ]
        for w in worst_class_recall[:8]
    ]
    stable_rows_md = [
        [
            row["stable_flag"],
            row["n_cycles"],
            f"{row['average_macro_f1_60']:.4f}",
            f"{row['strict_joint_accuracy_60']:.4f}",
        ]
        for row in stability_rows
    ]
    error_rows = []
    for row in top_errors[:10]:
        error_rows.append(
            [
                row["cycle_id"],
                row["errors"],
                row.get("error_detail", ""),
                row.get("stable", ""),
            ]
        )
    condition_rows = []
    for condition, values in validation_conditions_60s.items():
        condition_rows.append(
            [
                values["display"],
                f"{values['average_macro_f1']:.4f}",
                *[f"{values['component_macro_f1'][c]:.4f}" for c in COMPONENTS],
                f"{values['alarm_f1']:.4f}",
                f"{values['alarm_grade_accuracy']:.4f}",
            ]
        )
    md = f"""# B0 验证集失败分析（交接给乙）

生成时间：{payload['created_at']}  
范围：固定划分中的验证集 518 个周期；本分析在本轮 B0 测试之前完成，**未使用测试集标签**。60 秒为主结果，10/30 秒为前缀对照。测试集只用于事后复核，不参与本分析中的模型/特征选择。

## 1. 总体结论

- 验证集上四部件平均 Macro-F1：10 s={budget_summary['10']['average_macro_f1']:.4f}，30 s={budget_summary['30']['average_macro_f1']:.4f}，60 s={budget_summary['60']['average_macro_f1']:.4f}。
- 严格联合准确率：10 s={budget_summary['10']['strict_joint_accuracy']:.4f}，30 s={budget_summary['30']['strict_joint_accuracy']:.4f}，60 s={budget_summary['60']['strict_joint_accuracy']:.4f}。
- 60 秒下，{component_confusion_sentence}
- 最长观测（60 s）并不自动优于 10 s：平均 Macro-F1 的 60−10 差为 {average_delta_60_10:+.4f}，严格联合准确率的 60−10 差为 {joint_delta_60_10:+.4f}。并非所有部件都退化：{("上升的部件：" + "、".join(f"{COMPONENT_CN[c]}（{component_delta_60_10[c]:+.4f}）" for c in increased_components)) if increased_components else "没有部件上升"}；{("下降的部件：" + "、".join(f"{COMPONENT_CN[c]}（{component_delta_60_10[c]:+.4f}）" for c in decreased_components)) if decreased_components else "没有部件下降"}。应把这一差异作为 B1/B2 的改进依据，不要只挑验证集上好看的预算汇报。
- 这四类信号贡献最大的通道见第 4 节；通道重要性来自模型扰动实验，只说明模型依赖，不等同于已证明物理因果。

## 2. 三种观测预算下的 B0 验证指标

{md_table(['预算', '平均 Macro-F1', '严格联合准确率', *COMPONENTS], budget_rows)}

## 3. 部件混淆（验证集 60 s）

### 3.1 最主要的具体混淆方向

{md_table(['部件', '真实等级', '预测等级', '次数', '真实类支持数', '真实类内比例'], top_pair_rows)}

### 3.2 最低的逐类召回

{md_table(['部件', '等级', 'Recall', '支持数'], worst_rows)}

混淆矩阵图见 `outputs/figures/fig_confusion_val_60s.png`；完整数值见 `outputs/analysis/failure_analysis.json` 与 `top_confusion_pairs_val_60s.csv`。

## 4. 哪路信号贡献最大

分组置换重要性（把某通道六个特征及缺失标志一起置换，记录 Macro-F1 下降；验证集，{args.repeats} 次重复，60 s）：

{md_table(['部件', '贡献最大的通道（Macro-F1 下降）'], top_ch_rows)}

10 s 与 60 s 的平均通道重要性差（跨四部件平均）：

{md_table(['通道', '10 s', '30 s', '60 s', '60−10'], ch_rows)}

完整逐部件结果见 `outputs/analysis/channel_permutation_importance_val.csv`，图见 `outputs/figures/fig_channel_importance_val_60s.png` 与 `fig_channel_importance_change_10_to_60_val.png`。

解释边界：置换重要性会受到相关特征、划分样本量（验证集 518 个周期）和随机森林随机性的影响；它适合作为改进方向的证据，不应单独写成故障机理结论。

## 5. 10 s 到 60 s 的差异来自哪里

- 指标层面：60 s 相对 10 s 的平均 Macro-F1 差为 {average_delta_60_10:+.4f}，逐部件为：{ "、".join(f"{COMPONENT_CN[c]} {component_delta_60_10[c]:+.4f}" for c in COMPONENTS) }。60 s 并非在所有部件上都更好；总体略降主要由阀造成。
- 通道层面：60 s 相比 10 s 平均重要性上升最多的通道：{", ".join(f"{k} ({v:+.4f})" for k, v in top_head.items())}；下降最多的通道：{", ".join(f"{k} ({v:+.4f})" for k, v in top_tail.items())}。
- 对乙的直接提示：B0 只对整段前缀做全局均值/方差/极值/RMS/线性趋势；阀在 10 s 的验证 Macro-F1 较高、30/60 s 下降，提示其判别信息可能与早期阶段/切换过程有关，长窗口全局统计会将其稀释。建议优先验证“阶段划分 + 分段统计/差分/跨通道关系”的 B1，同时保持 10/30/60 s 使用完全相同的协议。
- FS1 预期影响：60 s 下泵的分组置换重要性最高通道是 FS1（见第 4 节），因此 FS1 失效应重点观察泵；最终影响应以乙的五条件测试结果为准，不能只凭重要性下结论。

### 5.1 附：五条件验证诊断（B0，验证集 60 s）

{md_table(['条件', '平均 Macro-F1', *COMPONENTS, '告警 F1', '告警等级准确率'], condition_rows)}

这是在**验证集**上、冻结参数之前的 B0 五条件基线诊断，不是正式测试结果。FS1 屏蔽后泵的 Macro-F1 明显下降，FS1+FS2 屏蔽还进一步影响蓄能器；这与第 4 节的通道重要性分析一致。正式测试组矩阵见冻结后的测试结果。

## 6. stable flag 分层（验证集，60 s）

{md_table(['stable', '周期数', '平均 Macro-F1', '严格联合准确率'], stable_rows_md)}

完整分层指标（含逐部件、异常定位与告警）见 `metrics_b0_val.json`。

## 7. 可直接交给乙的错误/退化候选周期

验证集 60 s 共有 {len(error_df)} 个周期至少一个部件出错。按错误部件数排序的前 10 个：

{md_table(['周期编号', '错误部件数', '错误详情（真值→预测）', 'stable'], error_rows)}

完整列表：`outputs/analysis/error_cases_val_60s.csv`（含四部件预测、得分、错误详情和 stable/组合信息）。乙可从中选取至少 5 个案例做真实信号图与证据分析；`outputs/analysis/recommended_cases_val.csv` 已给出 5 个覆盖不同部件的多样化候选（周期 2/7/215/560/673）。

## 8. 交接建议

1. **B1 方向一（主推）**：阶段化特征，解决长窗口全局统计稀释早期信息的问题；用验证集确认 60 s 是否恢复/超过 10 s。
2. **B2 消融/敏感性**：关闭阶段机制，或改变阶段数量/划分方式；除研究因素外保持特征、划分、14 路输入、观测预算、随机种子一致。
3. **部件优先级**：{component_confusion_sentence} 60 s 下最低的逐类召回为：{worst_recall_text}。其中阀在更长窗口下的退化尤其值得作为 B1 的切入口。
4. **告警等级**：验证集上 B0 正式告警的等级准确率见 metrics_b0_val.json 的 alarm_metrics（不要只看告警位置）；B1/B2 除异常定位外还应报告告警等级准确率。
5. **不要用测试集调参**：B1/B2 只在验证集选方案，冻结后再与 B0 一起测一次测试集。

"""
    (ANALYSIS_DIR / "failure_analysis.md").write_text(md, encoding="utf-8")
    print(f"Written {ANALYSIS_DIR / 'failure_analysis.json'}")
    print(f"Written {ANALYSIS_DIR / 'failure_analysis.md'}")
    print(json.dumps(conclusions, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
