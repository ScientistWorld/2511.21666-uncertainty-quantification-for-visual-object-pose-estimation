#!/usr/bin/env python3
"""Train-slice scorer for saved synthetic pose-uncertainty predictions.

This visible slice uses a fixed subset of synthetic evaluation problems.  It
does not run a method; it only re-scores pre-generated predictions that follow
the same JSON contract as scripts/evaluate.sh.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "data"))

import synthetic_pose
from eval.evaluate import evaluate_method


def split_indices(n_problems: int) -> list[int]:
    # Fixed visible development subset. Keep this deterministic so future
    # agents can iterate reproducibly against the train slice.
    balanced = [0, 2, 5, 9, 10]
    if n_problems >= 12:
        return balanced
    fallback = [idx for idx in balanced if idx < n_problems]
    if fallback:
        return fallback
    return list(range(n_problems))


def slice_method(method: dict, indices: list[int], n_problems: int) -> dict:
    """Keep only per-problem prediction arrays for this evaluation slice."""
    sliced = {}
    for key, value in method.items():
        if isinstance(value, list) and len(value) == n_problems:
            sliced[key] = [value[idx] for idx in indices]
        else:
            sliced[key] = value
    return sliced


def ranked_metrics(metrics: dict) -> dict:
    """Keep only machine-independent metrics used by the split reference."""
    return {
        key: value
        for key, value in metrics.items()
        if key != "solve_time_ms"
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", default="checkpoints/synthetic_predictions.json")
    parser.add_argument("--output", default="scoring/scores_train.json")
    parser.add_argument("--experiment-name", default="synthetic_pose_uncertainty_alpha01")
    parser.add_argument("--append", action="store_true")
    parser.add_argument(
        "--include-method",
        action="append",
        default=[],
        help="Optional method name to keep; repeat to keep multiple methods.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pred_path = ROOT / args.predictions
    out_path = ROOT / args.output

    with pred_path.open() as f:
        predictions = json.load(f)

    meta = predictions["metadata"]
    problems, _ = synthetic_pose.create_conformal_dataset(
        n_problems=int(meta["n_problems"]),
        num_keypoints=int(meta["num_keypoints"]),
        noise_std=float(meta["noise_std"]),
        center_noise_std=float(meta["center_noise_std"]),
        object_scale=float(meta.get("object_scale", 0.12)),
        alpha=float(meta["alpha"]),
        n_calibration=int(meta["n_calibration"]),
        calibration_seed=int(meta["calibration_seed"]),
        eval_seed=int(meta["eval_seed"]),
    )

    indices = split_indices(len(problems))
    sliced_problems = [problems[idx] for idx in indices]
    included = set(args.include_method)

    results = {}
    diagnostics = {}
    for name, method in predictions.get("methods", {}).items():
        if included and name not in included:
            continue
        sliced_method = slice_method(method, indices, len(problems))
        method_results, diagnostics[name] = evaluate_method(name, sliced_method, sliced_problems)
        results[name] = ranked_metrics(method_results)
        print(f"{name}: {results[name]}")
        print(f"{name} diagnostics: {diagnostics[name]}")

    if args.append and out_path.exists():
        with out_path.open() as f:
            scores = json.load(f)
        scores.setdefault("experiments", {})
    else:
        scores = {"experiments": {}}

    scores["experiments"][args.experiment_name] = {
        "_slice": "train",
        "results": results,
        "_diagnostics": diagnostics,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(scores, f, indent=2)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
