#!/usr/bin/env python
"""Main manuscript: metabolomics-based food clustering.

This script implements the manuscript clustering workflow for a food-by-
metabolite concentration/intensity matrix: prevalence summaries, log transform,
scaling, HDBSCAN clustering, and t-SNE embedding.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from foodbio.config import ensure_parent


def run(args: argparse.Namespace) -> None:
    matrix = pd.read_csv(args.matrix)
    if args.sample_id_col not in matrix.columns:
        raise KeyError(f"Matrix must contain {args.sample_id_col}.")

    features = matrix.drop(columns=[args.sample_id_col]).apply(pd.to_numeric, errors="coerce").fillna(0.0)
    prevalence = features.gt(0).sum(axis=0)
    keep = prevalence >= args.min_food_prevalence
    filtered = features.loc[:, keep]

    unique_to_one = int(prevalence.eq(1).sum())
    in_five_or_fewer = int(prevalence.le(5).sum())
    summary = {
        "n_foods": int(len(matrix)),
        "n_metabolites": int(features.shape[1]),
        "n_metabolites_after_prevalence_filter": int(filtered.shape[1]),
        "unique_to_one_food": unique_to_one,
        "unique_to_one_food_fraction": float(unique_to_one / features.shape[1]) if features.shape[1] else 0.0,
        "present_in_five_or_fewer_foods": in_five_or_fewer,
        "present_in_five_or_fewer_foods_fraction": float(in_five_or_fewer / features.shape[1]) if features.shape[1] else 0.0,
    }

    X = np.log1p(filtered)
    X = StandardScaler().fit_transform(X)

    try:
        import hdbscan
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("Install hdbscan to run manuscript clustering.") from exc

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=args.min_cluster_size,
        min_samples=args.min_samples,
        metric=args.metric,
    )
    labels = clusterer.fit_predict(X)
    embedding = TSNE(
        n_components=2,
        perplexity=min(args.tsne_perplexity, max(2, len(matrix) - 1)),
        learning_rate="auto",
        init="pca",
        random_state=args.random_state,
    ).fit_transform(X)

    out = pd.DataFrame(
        {
            args.sample_id_col: matrix[args.sample_id_col].values,
            "cluster": labels,
            "tsne_1": embedding[:, 0],
            "tsne_2": embedding[:, 1],
        }
    )
    ensure_parent(args.labels_out)
    out.to_csv(args.labels_out, index=False)

    cluster_counts = out["cluster"].value_counts().sort_index()
    summary["cluster_counts"] = {str(k): int(v) for k, v in cluster_counts.items()}
    ensure_parent(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, help="Food-by-metabolite matrix with sample_id.")
    parser.add_argument("--sample-id-col", default="sample_id")
    parser.add_argument("--labels-out", default="results/food_clustering/hdbscan_food_clusters.csv")
    parser.add_argument("--summary-out", default="results/food_clustering/food_clustering_summary.json")
    parser.add_argument("--min-food-prevalence", type=int, default=1)
    parser.add_argument("--min-cluster-size", type=int, default=5)
    parser.add_argument("--min-samples", type=int, default=None)
    parser.add_argument("--metric", default="euclidean")
    parser.add_argument("--tsne-perplexity", type=float, default=30)
    parser.add_argument("--random-state", type=int, default=52)
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
