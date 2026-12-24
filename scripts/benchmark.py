#!/usr/bin/env python
"""Same-machine performance measurement for one diagnostic scheme.

The latency of one cycle is measured from in-memory raw validation data:
feature extraction -> train-fitted preprocessing -> four random-forest
predict_proba calls.  Each budget is measured in a fresh worker process so
process peak memory is comparable.  File I/O and user-interface rendering are
excluded; those are recorded as scope notes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from hydraulic_diag.constants import (
    BENCHMARK_DIR,
    BUDGETS,
    CACHE_DIR,
    CHANNELS,
    COMPONENTS,
    MODELS_DIR,
    PROCESSED_DIR,
)
from hydraulic_diag.data import load_manifest, load_signals
from hydraulic_diag.models import B0Bundle, budget_model_dir
from hydraulic_diag.utils import environment_info, now_iso, read_json, write_json


def summarize_latency(samples_seconds: list[float]) -> dict:
    arr = np.asarray(samples_seconds, dtype=float)
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean_ms": float(np.mean(arr) * 1000.0),
        "p50_ms": float(np.percentile(arr, 50) * 1000.0),
        "p95_ms": float(np.percentile(arr, 95) * 1000.0),
        "min_ms": float(np.min(arr) * 1000.0),
        "max_ms": float(np.max(arr) * 1000.0),
    }


def run_worker(args) -> int:
    manifest = load_manifest(args.manifest)
    val = manifest.loc[manifest["split"] == "val"].copy()
    if args.cycles is not None:
        val = val.head(int(args.cycles))
    cycle_ids = val["cycle_id"].to_numpy(dtype=int)
    signals = load_signals(args.cache_dir)
    val_signals = {
        channel: np.asarray(signals[channel])[cycle_ids - 1]
        for channel in CHANNELS
    }
    t_load_start = time.perf_counter()
    bundle = B0Bundle(budget=args.budget, models_dir=args.models_dir, scheme=args.scheme)
    bundle_load_seconds = time.perf_counter() - t_load_start

    # Warm-up: model/JIT-like page caches and NumPy paths.
    warm = min(int(args.warmup), len(cycle_ids))
    for i in range(warm):
        single = {channel: val_signals[channel][i : i + 1] for channel in CHANNELS}
        x_raw = bundle.extractor.extract(single)
        _ = bundle.predict_raw(x_raw)

    feature_times = []
    preprocess_times = []
    inference_times = []
    total_times = []
    for i in range(len(cycle_ids)):
        single = {channel: val_signals[channel][i : i + 1] for channel in CHANNELS}
        t0 = time.perf_counter()
        x_raw = bundle.extractor.extract(single)
        t1 = time.perf_counter()
        x_model = bundle.preprocessor.transform(x_raw)
        t2 = time.perf_counter()
        for component in COMPONENTS:
            proba = bundle.models[component].predict_proba(x_model)
            _ = np.argmax(proba, axis=1)
        t3 = time.perf_counter()
        feature_times.append(t1 - t0)
        preprocess_times.append(t2 - t1)
        inference_times.append(t3 - t2)
        total_times.append(t3 - t0)

    info = psutil.Process().memory_info()
    peak_bytes = int(getattr(info, "peak_wset", getattr(info, "peak_rss", info.rss)))
    result = {
        "budget_seconds": int(args.budget),
        "n_cycles": int(len(cycle_ids)),
        "warmup_cycles": int(warm),
        "bundle_load_seconds": float(bundle_load_seconds),
        "latency_ms": {
            "feature_plus_preprocess_plus_inference": summarize_latency(total_times),
            "feature_extraction": summarize_latency(feature_times),
            "preprocessing": summarize_latency(preprocess_times),
            "inference_four_models": summarize_latency(inference_times),
        },
        "process_peak_working_set_bytes": peak_bytes,
        "process_peak_working_set_mb": peak_bytes / 1024**2,
        "scope": (
            "in-memory raw validation cycles; no disk I/O, no DataFrame/UI formatting; "
            "one cycle per measurement; four random forests per budget"
        ),
    }
    write_json(Path(args.output), result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scheme", choices=["B0", "B1", "B2"], default="B0")
    parser.add_argument("--output-dir", type=Path, default=BENCHMARK_DIR)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--budget", type=int, default=60)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cycles", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--manifest", type=Path, default=PROCESSED_DIR / "manifest.csv")
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = parser.parse_args()
    if args.worker:
        if args.output is None:
            raise SystemExit("--output is required in worker mode")
        return run_worker(args)

    started = now_iso()
    key = args.scheme.lower()
    worker_dir = args.output_dir / "workers"
    if args.scheme != "B0":
        worker_dir /= key
    worker_dir.mkdir(parents=True, exist_ok=True)
    worker_results = {}
    for budget in BUDGETS:
        output = worker_dir / f"budget_{budget}.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--scheme",
            args.scheme,
            "--budget",
            str(budget),
            "--output",
            str(output),
            "--warmup",
            str(args.warmup),
            "--cache-dir",
            str(args.cache_dir),
            "--manifest",
            str(args.manifest),
            "--models-dir",
            str(args.models_dir),
        ]
        if args.cycles is not None:
            command.extend(["--cycles", str(args.cycles)])
        print(f"Running latency worker for budget {budget}s ...", flush=True)
        completed = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            print(completed.stdout)
            print(completed.stderr, file=sys.stderr)
            raise SystemExit(
                f"benchmark worker for budget {budget} failed with code {completed.returncode}"
            )
        worker_results[str(budget)] = read_json(output)

    # Training timings and model sizes are read from persisted artifacts.
    budget_results = {}
    for budget in BUDGETS:
        directory = budget_model_dir(budget, args.models_dir, args.scheme)
        meta = read_json(directory / "model_meta.json")
        joblib_files = sorted(directory.glob("*.joblib"))
        joblib_size = int(sum(path.stat().st_size for path in joblib_files))
        all_artifacts_size = int(
            sum(path.stat().st_size for path in directory.iterdir() if path.is_file())
        )
        training_peak = meta.get("memory", {}).get("peak_working_set_bytes")
        budget_results[str(budget)] = {
            "budget_seconds": int(budget),
            "training": {
                "total_pipeline_seconds": meta["timings"][
                    "total_training_pipeline_seconds"
                ],
                "feature_extraction_seconds": meta["timings"][
                    "feature_extraction_seconds"
                ],
                "model_fit_seconds": meta["timings"]["model_fit_seconds"],
                "process_peak_working_set_bytes": training_peak,
                "process_peak_working_set_mb": (
                    training_peak / 1024**2 if training_peak else None
                ),
            },
            "model_size_bytes": {
                "joblib_only": joblib_size,
                "all_files": all_artifacts_size,
                "joblib_only_mb": joblib_size / 1024**2,
                "all_files_mb": all_artifacts_size / 1024**2,
            },
            "latency": worker_results[str(budget)]["latency_ms"],
            "latency_scope": worker_results[str(budget)]["scope"],
            "n_cycles_measured": worker_results[str(budget)]["n_cycles"],
            "worker_peak_working_set_bytes": worker_results[str(budget)][
                "process_peak_working_set_bytes"
            ],
            "worker_peak_working_set_mb": worker_results[str(budget)][
                "process_peak_working_set_mb"
            ],
            "bundle_load_seconds": worker_results[str(budget)][
                "bundle_load_seconds"
            ],
        }
    payload = {
        "scheme": args.scheme,
        "created_at": started,
        "finished_at": now_iso(),
        "environment": environment_info(),
        "methodology": {
            "same_machine": True,
            "cpu_only": True,
            "latency_data": "in-memory raw validation cycles",
            "latency_excludes": ["disk I/O", "prediction DataFrame construction", "UI rendering"],
            "memory_measurement": "process peak working set (psutil); inference runs in a fresh process per budget",
            "model_size": "sum of four compressed .joblib files; all_files also includes metadata/CSV",
            "training_time": "measured while training features+four forests and persisted in model_meta.json",
            "test_split_used": False,
        },
        "budgets": budget_results,
    }
    json_path = args.output_dir / f"performance_{key}.json"
    write_json(json_path, payload)

    rows = []
    for budget in BUDGETS:
        r = budget_results[str(budget)]
        lat = r["latency"]["feature_plus_preprocess_plus_inference"]
        rows.append(
            [
                f"{budget} s",
                f"{r['training']['total_pipeline_seconds']:.2f}",
                f"{r['training']['model_fit_seconds']:.2f}",
                f"{r['model_size_bytes']['joblib_only_mb']:.3f}",
                f"{lat['p50_ms']:.2f}",
                f"{lat['p95_ms']:.2f}",
                (
                    f"{r['worker_peak_working_set_mb']:.1f}"
                    if r["worker_peak_working_set_mb"] is not None
                    else "n/a"
                ),
                f"{r['n_cycles_measured']}",
            ]
        )
    md = [
        f"# 同机性能测量（{args.scheme}）",
        "",
        f"生成时间：{payload['finished_at']}",
        "",
        f"环境：Python {payload['environment'].get('python')}，"
        f"scikit-learn {payload['environment'].get('scikit_learn')}，"
        f"CPU {payload['environment'].get('cpu_count')} 逻辑核，"
        f"内存约 {payload['environment'].get('memory_gb')} GB。",
        "",
        "## 方法",
        "",
        "- 训练耗时：特征提取 + 四个独立随机森林的训练流水线（训练集 1,128 周期）；模型拟合与特征提取分别记录。",
        "- 模型大小：四个部件模型压缩 `.joblib` 文件合计；另列出包含 JSON/CSV 元数据的全部文件大小。",
        "- 单周期时延：验证集周期（默认 518 个）在内存中逐个执行“特征计算 → 训练期预处理（中位数补偿/标准化/缺失标志）→ 四个 `predict_proba`”，报告 P50/P95；不含磁盘 I/O、DataFrame 拼装和界面刷新。",
        "- 内存峰值：进程峰值工作集（`psutil`）。每个预算在独立子进程中加载模型并测时；训练峰值从训练过程记录读取。",
        "- 单周期推断时四个随机森林按单线程运行（`n_jobs=1`）；训练仍使用配置中的多线程。单样本批量下线程池开销反而大于并行收益，这一设置不改变预测结果。",
        "- 所有测量在同一台个人电脑、CPU 上完成；未使用 GPU。",
        "",
        "## 结果",
        "",
        "| 预算 | 训练总耗时 s | 随机森林拟合 s | 模型大小 MB | 单周期 P50 ms | 单周期 P95 ms | 推理进程峰值 MB | 测量周期数 |",
        "|---|---|---|---|---|---|---|---|",
        *["| " + " | ".join(str(v) for v in row) + " |" for row in rows],
        "",
        "## 说明与边界",
        "",
        "- 单周期时延包含 14 路原始信号前缀特征计算、模型输入生成和四次随机森林推断。计时不含文本文件读取和图表渲染。",
        "- 若实际回放界面按源时间逐点刷新曲线，界面刷新的开销需由丙在真实回放中单独测量；模型推断本身只依赖源周期前缀，不依赖回放倍率。",
        "- 本测量使用验证集周期，未使用测试集。",
        "- 这些耗时只代表本机/本环境，不用于和其他小组的绝对速度排名。",
        "",
        f"机器可读结果见 `{json_path}`。",
    ]
    (args.output_dir / f"performance_{key}.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(payload["budgets"], ensure_ascii=False, indent=2))
    print(f"Written {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
