"""Modeling utilities for the whole-food bioactivity prediction model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


@dataclass(frozen=True)
class RegressionMetrics:
    r2: float
    rmse: float
    mae: float
    pearson_r: float
    pearson_p: float

    def as_dict(self) -> dict[str, float]:
        return {
            "r2": self.r2,
            "rmse": self.rmse,
            "mae": self.mae,
            "pearson_r": self.pearson_r,
            "pearson_p": self.pearson_p,
        }


def regression_metrics(y_true, y_pred) -> RegressionMetrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        corr, pval = np.nan, np.nan
    else:
        corr, pval = pearsonr(y_true, y_pred)
    return RegressionMetrics(
        r2=float(r2_score(y_true, y_pred)),
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mae=float(mean_absolute_error(y_true, y_pred)),
        pearson_r=float(corr),
        pearson_p=float(pval),
    )


def align_features_and_target(
    features: pd.DataFrame,
    target: pd.DataFrame,
    target_col: str,
    sample_id_col: str = "sample_id",
    drop_zero_target: bool = True,
) -> tuple[pd.DataFrame, pd.Series]:
    if sample_id_col not in features.columns or sample_id_col not in target.columns:
        raise KeyError(f"Both tables must contain {sample_id_col}.")
    if target_col not in target.columns:
        raise KeyError(f"Target column not found: {target_col}")

    y_df = target[[sample_id_col, target_col]].copy()
    y_df[target_col] = pd.to_numeric(y_df[target_col], errors="coerce")
    mask = y_df[target_col].notna()
    if drop_zero_target:
        mask &= y_df[target_col].ne(0)
    y_df = y_df.loc[mask]

    x_df = features.set_index(sample_id_col).reindex(y_df[sample_id_col])
    x_df = x_df.apply(pd.to_numeric, errors="coerce")
    x_df = x_df.fillna(0.0)
    x_df.index = y_df[sample_id_col].values
    y = y_df.set_index(sample_id_col)[target_col]
    return x_df, y


def model_zoo(random_state: int = 52) -> dict[str, object]:
    """Eleven sklearn regressors used for the model-selection benchmark."""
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
        "linear_regression": scaled(LinearRegression()),
        "ridge": scaled(Ridge(alpha=1.0, random_state=random_state)),
        "lasso": scaled(Lasso(alpha=0.001, random_state=random_state, max_iter=20000)),
        "elastic_net": scaled(ElasticNet(alpha=0.001, l1_ratio=0.5, random_state=random_state, max_iter=20000)),
        "kernel_ridge": scaled(KernelRidge(alpha=1.0, kernel="rbf")),
        "knn": scaled(KNeighborsRegressor(n_neighbors=5)),
        "svr": scaled(SVR(C=10.0, epsilon=0.1, kernel="rbf")),
        "random_forest": tree(
            RandomForestRegressor(
                n_estimators=200,
                min_samples_split=10,
                min_samples_leaf=1,
                bootstrap=True,
                random_state=random_state,
                n_jobs=-1,
            )
        ),
        "extra_trees": tree(ExtraTreesRegressor(n_estimators=300, random_state=random_state, n_jobs=-1)),
        "gradient_boosting": tree(GradientBoostingRegressor(random_state=random_state)),
        "mlp": scaled(MLPRegressor(hidden_layer_sizes=(128, 64), random_state=random_state, max_iter=1000)),
    }


def random_forest_pipeline(random_state: int = 52) -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def random_forest_param_grid() -> dict[str, list[object]]:
    return {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__bootstrap": [True, False],
    }


def benchmark_models(
    X: pd.DataFrame,
    y: pd.Series,
    random_state: int = 52,
    test_size: float = 0.2,
    cv_splits: int = 5,
) -> pd.DataFrame:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    rows = []
    cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    for name, model in model_zoo(random_state).items():
        fitted = clone(model)
        fitted.fit(X_train, y_train)
        pred = fitted.predict(X_test)
        metrics = regression_metrics(y_test, pred).as_dict()
        cv_scores = cross_validate(
            clone(model),
            X_train,
            y_train,
            cv=cv,
            scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"),
            n_jobs=-1,
        )
        rows.append(
            {
                "model": name,
                **metrics,
                "cv_r2_mean": float(cv_scores["test_r2"].mean()),
                "cv_r2_std": float(cv_scores["test_r2"].std()),
                "cv_mae_mean": float((-cv_scores["test_neg_mean_absolute_error"]).mean()),
                "cv_rmse_mean": float((-cv_scores["test_neg_root_mean_squared_error"]).mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


def bootstrap_random_forest(
    X: pd.DataFrame,
    y: pd.Series,
    n_bootstrap: int = 100,
    random_state: int = 52,
    test_size: float = 0.2,
) -> tuple[pd.DataFrame, object]:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    base_model = model_zoo(random_state)["random_forest"]
    rows = []
    for i in range(n_bootstrap):
        rng = np.random.default_rng(random_state + i)
        sample_idx = rng.choice(np.arange(len(X_train)), size=len(X_train), replace=True)
        fitted = clone(base_model)
        fitted.fit(X_train.iloc[sample_idx], y_train.iloc[sample_idx])
        pred = fitted.predict(X_test)
        rows.append({"bootstrap": i, **regression_metrics(y_test, pred).as_dict()})

    final_model = clone(base_model)
    final_model.fit(X_train, y_train)
    return pd.DataFrame(rows), final_model


def repeated_random_forest_gridsearch(
    X: pd.DataFrame,
    y: pd.Series,
    n_iterations: int = 100,
    random_state: int = 52,
    test_size: float = 0.2,
    cv_splits: int = 5,
    do_grid_search: bool = True,
) -> tuple[pd.DataFrame, object]:
    """Repeated 80/20 RF evaluation with optional per-split GridSearchCV.

    This matches Supplementary Note 4: each iteration creates a fresh 80/20
    split, fits preprocessing on the training fold through a pipeline, tunes RF
    hyperparameters with K-fold CV inside the training split, and evaluates the
    selected estimator on the held-out fold.
    """
    rows = []
    final_estimator = None
    for i in range(n_iterations):
        split_seed = random_state + i
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=split_seed
        )
        base = random_forest_pipeline(split_seed)
        if do_grid_search:
            cv = KFold(n_splits=cv_splits, shuffle=True, random_state=split_seed)
            search = GridSearchCV(
                base,
                param_grid=random_forest_param_grid(),
                cv=cv,
                scoring="r2",
                n_jobs=-1,
                refit=True,
            )
            search.fit(X_train, y_train)
            estimator = search.best_estimator_
            best_params = search.best_params_
            best_cv_r2 = float(search.best_score_)
        else:
            estimator = base.set_params(
                model__n_estimators=200,
                model__max_depth=None,
                model__min_samples_leaf=1,
                model__min_samples_split=10,
                model__bootstrap=True,
            )
            estimator.fit(X_train, y_train)
            best_params = estimator.get_params()
            best_cv_r2 = None

        pred = estimator.predict(X_test)
        rows.append(
            {
                "iteration": i,
                "split_random_state": split_seed,
                "best_cv_r2": best_cv_r2,
                "best_params": best_params,
                **regression_metrics(y_test, pred).as_dict(),
            }
        )
        final_estimator = estimator

    final_model = random_forest_pipeline(random_state)
    if do_grid_search:
        final_cv = KFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
        final_search = GridSearchCV(
            final_model,
            param_grid=random_forest_param_grid(),
            cv=final_cv,
            scoring="r2",
            n_jobs=-1,
            refit=True,
        )
        final_search.fit(X, y)
        final_model = final_search.best_estimator_
    else:
        final_model = final_estimator
        if final_model is None:
            final_model = random_forest_pipeline(random_state).fit(X, y)
    return pd.DataFrame(rows), final_model


def feature_importance_table(model: object, feature_names: list[str]) -> pd.DataFrame:
    estimator = model
    if isinstance(model, Pipeline):
        estimator = model.named_steps.get("model", model)
    importances = getattr(estimator, "feature_importances_", None)
    if importances is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
