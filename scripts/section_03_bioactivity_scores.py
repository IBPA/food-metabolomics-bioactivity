#!/usr/bin/env python
"""Section 3: metabolite and food bioactivity score calculation."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from foodbio.bioactivity import (
    compound_bioactivity_scores,
    directional_activity_records,
    food_bioactivity_scores,
)
from foodbio.config import ensure_parent


def run(args: argparse.Namespace) -> None:
    activities = pd.read_csv(args.activities)
    labels = pd.read_csv(args.stage2_labels, keep_default_na=False)
    records = directional_activity_records(
        activities,
        labels,
        assay_id_col=args.assay_id_col,
        entity_col=args.entity_col,
        pchembl_col=args.pchembl_col,
        include_uncertain=args.include_uncertain,
    )
    ensure_parent(args.activity_records_out)
    records.to_csv(args.activity_records_out, index=False)

    compound_scores = compound_bioactivity_scores(records)
    if args.compound_metadata:
        metadata = pd.read_csv(args.compound_metadata)
        compound_scores = compound_scores.merge(metadata, on=args.entity_col, how="left")
    ensure_parent(args.compound_scores_out)
    compound_scores.to_csv(args.compound_scores_out, index=False)

    if args.concentrations:
        concentrations = pd.read_csv(args.concentrations)
        food_scores = food_bioactivity_scores(
            concentrations,
            compound_scores,
            sample_id_col=args.sample_id_col,
            concentration_unit=args.concentration_unit,
            molecular_weight_col=args.molecular_weight_col,
        )
        ensure_parent(args.food_scores_out)
        food_scores.to_csv(args.food_scores_out, index=False)
        print(f"Wrote food bioactivity matrix: {food_scores.shape}")
    print(f"Wrote compound score table: {compound_scores.shape}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--activities", required=True, help="Compound-assay activity table with pChEMBL values.")
    parser.add_argument("--stage2-labels", required=True, help="Stage 2 assay directionality CSV.")
    parser.add_argument("--concentrations", default=None, help="Optional food-by-compound concentration matrix.")
    parser.add_argument("--compound-metadata", default=None, help="Optional entity_id metadata, e.g. molecular weights.")
    parser.add_argument("--activity-records-out", default="results/section_03/directional_activity_records.csv")
    parser.add_argument("--compound-scores-out", default="results/section_03/compound_bioactivity_scores.csv")
    parser.add_argument("--food-scores-out", default="results/section_03/food_bioactivity_scores.csv")
    parser.add_argument("--assay-id-col", default="assay_id")
    parser.add_argument("--entity-col", default="entity_id")
    parser.add_argument("--pchembl-col", default="pchembl_value")
    parser.add_argument("--sample-id-col", default="sample_id")
    parser.add_argument("--concentration-unit", default="molar")
    parser.add_argument("--molecular-weight-col", default="molecular_weight")
    parser.add_argument("--include-uncertain", action="store_true")
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
