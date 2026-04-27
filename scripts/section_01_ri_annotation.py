#!/usr/bin/env python
"""Section 1: retention-index calibration and compound annotation.

This script replaces the exploratory RI notebooks with a reproducible CLI:
benchmark the eight RI regressors reported in Supplementary Note 1, save the
selected Gradient Boosting RI model, annotate formula-matched candidates, and
verify the Supplementary Data 1 confidence counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from foodbio.chem import assign_ri_confidence, choose_best_ri_candidate, featurize_table
from foodbio.config import ensure_parent


def normalize_ri_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "cid": "CID",
        "inchi_key": "InchiKey",
        "formula": "Formula",
        "ri": "Reported_RI",
        "smiles": "smiles",
    }
    return df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})


def ri_model_zoo(random_state: int = 52) -> dict[str, object]:
    """Eight regressors used for RI calibration model selection."""
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:  # pragma: no cover - runtime dependency check
        raise RuntimeError("Install xgboost to run the full eight-model RI benchmark.") from exc

    try:
        from lightgbm import LGBMRegressor
    except ImportError as exc:  # pragma: no cover - runtime dependency check
        raise RuntimeError("Install lightgbm to run the full eight-model RI benchmark.") from exc

    scaled = lambda model: Pipeline(  # noqa: E731
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", model),
        ]
    )
    tree = lambda model: Pipeline(  # noqa: E731
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("model", model),
        ]
    )
    return {
        "random_forest": tree(RandomForestRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)),
        "extra_trees": tree(ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)),
        "xgboost": tree(
            XGBRegressor(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.9,
                colsample_bytree=0.9,
                objective="reg:squarederror",
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "lightgbm": tree(
            LGBMRegressor(
                n_estimators=500,
                learning_rate=0.05,
                random_state=random_state,
                n_jobs=-1,
                verbose=-1,
            )
        ),
        "gradient_boosting": tree(GradientBoostingRegressor(random_state=random_state)),
        "ridge": scaled(Ridge(alpha=1.0, random_state=random_state)),
        "elastic_net": scaled(ElasticNet(alpha=0.001, l1_ratio=0.5, random_state=random_state, max_iter=20000)),
        "svr": scaled(SVR(C=10.0, epsilon=0.1, kernel="rbf")),
    }


def evaluate_regressor(
    name: str,
    model: object,
    X_train,
    X_test,
    y_train,
    y_test,
    cv_splits: int,
    random_state: int,
) -> dict[str, object]:
    fitted = clone(model)
    fitted.fit(X_train, y_train)
    train_pred = fitted.predict(X_train)
    test_pred = fitted.predict(X_test)

    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    cv_scores = cross_validate(
        clone(model),
        X_train,
        y_train,
        cv=cv,
        scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
        n_jobs=-1,
        error_score="raise",
    )
    return {
        "model": name,
        "train_r2": float(r2_score(y_train, train_pred)),
        "test_r2": float(r2_score(y_test, test_pred)),
        "test_mae": float(mean_absolute_error(y_test, test_pred)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
        "test_pearson_r": float(pearsonr(y_test, test_pred).statistic),
        "cv_r2_mean": float(cv_scores["test_r2"].mean()),
        "cv_r2_std": float(cv_scores["test_r2"].std()),
        "cv_mae_mean": float((-cv_scores["test_neg_mean_absolute_error"]).mean()),
        "cv_rmse_mean": float((-cv_scores["test_neg_root_mean_squared_error"]).mean()),
    }


def train(args: argparse.Namespace) -> None:
    ref = normalize_ri_columns(pd.read_csv(args.reference_ri))
    if "smiles" not in ref.columns or "Reported_RI" not in ref.columns:
        raise KeyError("Reference RI table must contain smiles and RI/reported RI columns.")

    X, valid = featurize_table(ref, smiles_col="smiles")
    y = pd.to_numeric(ref.loc[valid, "Reported_RI"], errors="coerce")
    keep = y.notna()
    X = X.loc[keep]
    y = y.loc[keep]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state
    )
    models = ri_model_zoo(args.random_state)
    rows = [
        evaluate_regressor(name, model, X_train, X_test, y_train, y_test, args.cv_splits, args.random_state)
        for name, model in models.items()
    ]
    benchmark = pd.DataFrame(rows).sort_values("test_r2", ascending=False).reset_index(drop=True)
    ensure_parent(args.benchmark_out)
    benchmark.to_csv(args.benchmark_out, index=False)

    selected_model_name = args.save_model
    if selected_model_name == "best":
        selected_model_name = str(benchmark.iloc[0]["model"])
    if selected_model_name not in models:
        raise KeyError(f"Unknown RI model '{selected_model_name}'. Available: {sorted(models)}")
    selected_model = clone(models[selected_model_name])
    selected_model.fit(X_train, y_train)

    selected_metrics = benchmark.loc[benchmark["model"] == selected_model_name].iloc[0].to_dict()
    metrics = {
        "selected_model": selected_model_name,
        "features": "RDKit descriptors + Morgan fingerprints + MACCS keys",
        "n_features": int(X.shape[1]),
        "n_models_benchmarked": int(len(benchmark)),
        "cv_splits": int(args.cv_splits),
        "n_training_rows": int(len(X_train)),
        "n_test_rows": int(len(X_test)),
        "selected_model_metrics": selected_metrics,
        "best_holdout_model": benchmark.iloc[0].to_dict(),
        "benchmark_csv": args.benchmark_out,
    }

    ensure_parent(args.model_out)
    joblib.dump(selected_model, args.model_out)
    if args.metrics_out:
        ensure_parent(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


def predict_candidates_if_needed(candidates: pd.DataFrame, model_path: str | None) -> pd.DataFrame:
    if "Predicted_RI" in candidates.columns:
        return candidates
    if not model_path:
        raise ValueError("Candidate table lacks Predicted_RI; provide --model to predict it.")
    if "smiles" not in candidates.columns:
        raise KeyError("Candidate table needs smiles when Predicted_RI is absent.")
    model = joblib.load(model_path)
    X, valid = featurize_table(candidates, smiles_col="smiles")
    out = candidates.copy()
    out["Predicted_RI"] = np.nan
    out.loc[valid, "Predicted_RI"] = model.predict(X)
    return out


def annotate(args: argparse.Namespace) -> None:
    targets = normalize_ri_columns(pd.read_csv(args.targets))
    candidates = normalize_ri_columns(pd.read_csv(args.candidates))
    candidates = predict_candidates_if_needed(candidates, args.model)

    if "Reported_RI" not in targets.columns and "RI" in targets.columns:
        targets = targets.rename(columns={"RI": "Reported_RI"})
    required_targets = {"entity_id", "Formula", "Reported_RI"}
    missing = required_targets - set(targets.columns)
    if missing:
        raise KeyError(f"Target table missing columns: {sorted(missing)}")
    for col in ["CID", "Formula", "InchiKey", "Predicted_RI"]:
        if col not in candidates.columns:
            raise KeyError(f"Candidate table missing column: {col}")

    best = choose_best_ri_candidate(targets, candidates)
    best["confidence"] = assign_ri_confidence(
        best["delta_RI"],
        high_threshold=args.high_threshold,
        medium_threshold=args.medium_threshold,
    )
    cols = ["entity_id", "CID", "Formula", "Reported_RI", "Predicted_RI", "InchiKey", "confidence"]
    ensure_parent(args.output)
    best[cols].to_csv(args.output, index=False)
    print(best["confidence"].value_counts(dropna=False).sort_index().to_string())


def verify_supplement(args: argparse.Namespace) -> None:
    df = pd.read_csv(args.supplementary_data)
    delta = (pd.to_numeric(df["Reported_RI"], errors="coerce") - pd.to_numeric(df["Predicted_RI"], errors="coerce")).abs()
    computed = assign_ri_confidence(delta, args.high_threshold, args.medium_threshold)
    counts = {
        "rows": int(len(df)),
        "reported_confidence_counts": {
            str(k): int(v) for k, v in df["confidence"].value_counts(dropna=False).sort_index().items()
        },
        "computed_confidence_counts": {
            str(k): int(v) for k, v in computed.value_counts(dropna=False).sort_index().items()
        },
        "missing_predicted_ri": int(df["Predicted_RI"].isna().sum()),
    }
    print(json.dumps(counts, indent=2))
    if not df["confidence"].astype("Int64").equals(computed.astype("Int64")):
        raise SystemExit("Supplementary confidence labels do not match configured thresholds.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--reference-ri", default="data/ptfi_CompoundLibrary_RI_unique.csv")
    p_train.add_argument("--model-out", default="results/section_01/ri_gradient_boosting.joblib")
    p_train.add_argument("--metrics-out", default="results/section_01/ri_model_metrics.json")
    p_train.add_argument("--benchmark-out", default="results/section_01/ri_model_benchmark.csv")
    p_train.add_argument(
        "--save-model",
        default="gradient_boosting",
        help="Model to save after benchmarking, or 'best' to save the best holdout model.",
    )
    p_train.add_argument("--cv-splits", type=int, default=5)
    p_train.add_argument("--test-size", type=float, default=0.2)
    p_train.add_argument("--random-state", type=int, default=52)
    p_train.set_defaults(func=train)

    p_annotate = sub.add_parser("annotate")
    p_annotate.add_argument("--targets", required=True, help="PTFI unidentified metabolites with entity_id, formula, RI.")
    p_annotate.add_argument("--candidates", required=True, help="Formula-matched PubChem candidates.")
    p_annotate.add_argument("--model", default=None, help="RI model path if candidates need prediction.")
    p_annotate.add_argument("--output", default="results/section_01/ri_guided_annotations.csv")
    p_annotate.add_argument("--high-threshold", type=float, default=5.0)
    p_annotate.add_argument("--medium-threshold", type=float, default=25.0)
    p_annotate.set_defaults(func=annotate)

    p_verify = sub.add_parser("verify-supplement")
    p_verify.add_argument("--supplementary-data", default="docs/supplementary_data_1.csv")
    p_verify.add_argument("--high-threshold", type=float, default=5.0)
    p_verify.add_argument("--medium-threshold", type=float, default=25.0)
    p_verify.set_defaults(func=verify_supplement)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
