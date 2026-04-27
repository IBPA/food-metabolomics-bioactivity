#!/usr/bin/env python
"""Section 4: whole-food bioactivity prediction model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd

from foodbio.config import ensure_parent
from foodbio.modeling import (
    align_features_and_target,
    benchmark_models,
    feature_importance_table,
    repeated_random_forest_gridsearch,
)


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.floating, float)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def run(args: argparse.Namespace) -> None:
    features = pd.read_csv(args.features)
    target = pd.read_csv(args.target)
    X, y = align_features_and_target(
        features,
        target,
        target_col=args.target_col,
        sample_id_col=args.sample_id_col,
        drop_zero_target=not args.keep_zero_target,
    )

    benchmark = benchmark_models(
        X,
        y,
        random_state=args.random_state,
        test_size=args.test_size,
        cv_splits=args.cv_splits,
    )
    ensure_parent(args.benchmark_out)
    benchmark.to_csv(args.benchmark_out, index=False)

    boot, model = repeated_random_forest_gridsearch(
        X,
        y,
        n_iterations=args.n_bootstrap,
        random_state=args.random_state,
        test_size=args.test_size,
        cv_splits=args.cv_splits,
        do_grid_search=not args.skip_grid_search,
    )
    ensure_parent(args.bootstrap_out)
    boot.to_csv(args.bootstrap_out, index=False)
    ensure_parent(args.model_out)
    joblib.dump(model, args.model_out)

    importance = feature_importance_table(model, X.columns.tolist())
    ensure_parent(args.feature_importance_out)
    importance.to_csv(args.feature_importance_out, index=False)

    metric_table = boot.drop(columns=["iteration", "split_random_state", "best_params"], errors="ignore")
    summary = {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "target_col": args.target_col,
        "best_holdout_model": benchmark.iloc[0].to_dict() if not benchmark.empty else None,
        "rf_bootstrap_mean": metric_table.mean(numeric_only=True).to_dict(),
        "rf_bootstrap_std": metric_table.std(numeric_only=True).to_dict(),
        "rf_grid_search_each_split": not args.skip_grid_search,
        "rf_grid_search_param_grid": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "bootstrap": [True, False],
        },
    }
    summary = json_safe(summary)
    ensure_parent(args.summary_out).write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", required=True, help="Food-by-metabolite or food-by-bioactivity matrix.")
    parser.add_argument("--target", default="data/ptfi_500_foods_antioxidant_literature_values.csv")
    parser.add_argument("--target-col", default="lit_01 FRAP mmol per 100g .1")
    parser.add_argument("--sample-id-col", default="sample_id")
    parser.add_argument("--benchmark-out", default="results/section_04/model_benchmark.csv")
    parser.add_argument("--bootstrap-out", default="results/section_04/random_forest_bootstrap.csv")
    parser.add_argument("--feature-importance-out", default="results/section_04/random_forest_feature_importance.csv")
    parser.add_argument("--summary-out", default="results/section_04/model_summary.json")
    parser.add_argument("--model-out", default="results/section_04/random_forest_model.joblib")
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=52)
    parser.add_argument("--keep-zero-target", action="store_true")
    parser.add_argument(
        "--skip-grid-search",
        action="store_true",
        help="Use fixed RF hyperparameters instead of the manuscript GridSearchCV loop.",
    )
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
