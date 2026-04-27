#!/usr/bin/env python
"""Compare whole-food bioactivity models across manuscript feature sets."""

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
    feature_importance_table,
    repeated_random_forest_gridsearch,
)


NAMED_FEATURE_SETS = [
    (
        "ptfi_foodatlas",
        "ptfi_foodatlas",
        "PTFI + FoodAtlas combined feature matrix.",
    ),
    (
        "ptfi_all",
        "ptfi_all",
        "All PTFI metabolites/features.",
    ),
    (
        "ptfi_identified",
        "ptfi_identified",
        "PTFI identified compounds only; excludes Section 1 RI-matched unknown annotations.",
    ),
    (
        "ptfi_unidentified_ri",
        "ptfi_unidentified_ri",
        "PTFI unidentified compounds annotated through the Section 1 RI-matching workflow.",
    ),
    (
        "foodatlas_only",
        "foodatlas_only",
        "FoodAtlas-only feature matrix.",
    ),
]

FEATURE_SET_ALIASES = {
    "ptfi_foodatlas": ["--ptfi-plus-foodatlas"],
    "ptfi_identified": ["--ptfi-identified-without-ri"],
    "ptfi_unidentified_ri": ["--ptfi-unidentified-with-ri"],
}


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


def parse_feature_sets(args: argparse.Namespace) -> list[tuple[str, Path]]:
    feature_sets: list[tuple[str, Path]] = []
    seen: set[str] = set()
    for attr, name, _description in NAMED_FEATURE_SETS:
        value = getattr(args, attr)
        if value:
            feature_sets.append((name, Path(value)))
            seen.add(name)

    for item in args.feature_set or []:
        if "=" not in item:
            raise ValueError("--feature-set must be provided as NAME=path/to/features.csv")
        name, path = item.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError("--feature-set name cannot be empty")
        if name in seen:
            raise ValueError(f"Duplicate feature-set name: {name}")
        feature_sets.append((name, Path(path.strip())))
        seen.add(name)

    if not feature_sets:
        raise ValueError("Provide at least one feature matrix.")
    return feature_sets


def summarize_feature_set(name: str, source: Path, boot: pd.DataFrame, n_samples: int, n_features: int) -> dict[str, object]:
    return {
        "feature_set": name,
        "source_features": str(source),
        "n_samples": n_samples,
        "n_features": n_features,
        "n_iterations": int(len(boot)),
        "r2_mean": float(boot["r2"].mean()),
        "r2_std": float(boot["r2"].std()),
        "rmse_mean": float(boot["rmse"].mean()),
        "rmse_std": float(boot["rmse"].std()),
        "mae_mean": float(boot["mae"].mean()),
        "mae_std": float(boot["mae"].std()),
        "pcc_mean": float(boot["pearson_r"].mean()),
        "pcc_std": float(boot["pearson_r"].std()),
        "pearson_p_median": float(boot["pearson_p"].median()),
        "pearson_p_min": float(boot["pearson_p"].min()),
        "best_cv_r2_mean": float(boot["best_cv_r2"].mean()) if boot["best_cv_r2"].notna().any() else None,
        "best_cv_r2_std": float(boot["best_cv_r2"].std()) if boot["best_cv_r2"].notna().any() else None,
    }


def run(args: argparse.Namespace) -> None:
    feature_sets = parse_feature_sets(args)
    target = pd.read_csv(args.target)
    output_dir = Path(args.output_dir)
    metrics_out = Path(args.metrics_out) if args.metrics_out else output_dir / "feature_set_comparison_metrics.csv"
    summary_out = Path(args.summary_out) if args.summary_out else output_dir / "feature_set_comparison_summary.csv"
    summary_json_out = (
        Path(args.summary_json_out) if args.summary_json_out else output_dir / "feature_set_comparison_summary.json"
    )
    importance_out = (
        Path(args.feature_importance_out)
        if args.feature_importance_out
        else output_dir / "feature_set_comparison_feature_importance.csv"
    )

    all_metrics: list[pd.DataFrame] = []
    all_importance: list[pd.DataFrame] = []
    summary_rows: list[dict[str, object]] = []

    for name, path in feature_sets:
        features = pd.read_csv(path)
        X, y = align_features_and_target(
            features,
            target,
            target_col=args.target_col,
            sample_id_col=args.sample_id_col,
            drop_zero_target=not args.keep_zero_target,
        )
        boot, model = repeated_random_forest_gridsearch(
            X,
            y,
            n_iterations=args.n_bootstrap,
            random_state=args.random_state,
            test_size=args.test_size,
            cv_splits=args.cv_splits,
            do_grid_search=not args.skip_grid_search,
        )
        boot.insert(0, "feature_set", name)
        boot.insert(1, "source_features", str(path))
        boot["n_samples"] = int(len(X))
        boot["n_features"] = int(X.shape[1])
        all_metrics.append(boot)
        summary_rows.append(summarize_feature_set(name, path, boot, len(X), X.shape[1]))

        importance = feature_importance_table(model, X.columns.tolist())
        if not importance.empty:
            importance.insert(0, "feature_set", name)
            importance.insert(1, "source_features", str(path))
            importance.insert(2, "rank", np.arange(1, len(importance) + 1))
            all_importance.append(importance)

        if args.save_models:
            model_out = output_dir / "models" / f"{name}_random_forest.joblib"
            ensure_parent(model_out)
            joblib.dump(model, model_out)

    metrics = pd.concat(all_metrics, ignore_index=True)
    summary = pd.DataFrame(summary_rows).sort_values("pcc_mean", ascending=False).reset_index(drop=True)

    ensure_parent(metrics_out)
    metrics.to_csv(metrics_out, index=False)
    ensure_parent(summary_out)
    summary.to_csv(summary_out, index=False)
    ensure_parent(summary_json_out)
    summary_json_out.write_text(
        json.dumps(json_safe(summary.to_dict(orient="records")), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    if all_importance:
        importance_table = pd.concat(all_importance, ignore_index=True)
        ensure_parent(importance_out)
        importance_table.to_csv(importance_out, index=False)

    print(json.dumps(json_safe(summary.to_dict(orient="records")), indent=2, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="data/ptfi_500_foods_antioxidant_literature_values.csv")
    parser.add_argument("--target-col", default="lit_01 FRAP mmol per 100g .1")
    parser.add_argument("--sample-id-col", default="sample_id")
    parser.add_argument("--output-dir", default="results/section_04/feature_set_comparison")
    parser.add_argument("--metrics-out", default=None)
    parser.add_argument("--summary-out", default=None)
    parser.add_argument("--summary-json-out", default=None)
    parser.add_argument("--feature-importance-out", default=None)
    parser.add_argument("--n-bootstrap", type=int, default=100)
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=52)
    parser.add_argument("--keep-zero-target", action="store_true")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument(
        "--skip-grid-search",
        action="store_true",
        help="Use fixed RF hyperparameters instead of the manuscript GridSearchCV loop.",
    )
    for attr, _name, description in NAMED_FEATURE_SETS:
        flags = [f"--{attr.replace('_', '-')}"] + FEATURE_SET_ALIASES.get(attr, [])
        parser.add_argument(*flags, dest=attr, default=None, help=description)
    parser.add_argument(
        "--feature-set",
        action="append",
        default=[],
        help="Additional matrix as NAME=path/to/features.csv.",
    )
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
