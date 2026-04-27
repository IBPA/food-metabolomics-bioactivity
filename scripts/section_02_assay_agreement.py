#!/usr/bin/env python
"""Section 2: OpenAI/Gemini agreement and consensus filtering.

The manuscript reports cross-model agreement using Jaccard similarity and keeps
only assays with identical labels from both models. This script performs that
comparison for Stage 1 relevance labels, Stage 2 directionality labels, or both.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from foodbio.assays import (
    STAGE1_LABEL_COLUMNS,
    STAGE2_LABEL_COLUMNS,
    identical_label_consensus,
    jaccard_similarity,
)
from foodbio.config import ensure_parent


def compare_pair(
    openai_path: str,
    gemini_path: str,
    label_columns: list[str],
    consensus_out: str,
    assay_id_col: str = "assay_id",
) -> dict[str, object]:
    openai = pd.read_csv(openai_path, keep_default_na=False)
    gemini = pd.read_csv(gemini_path, keep_default_na=False)
    score = jaccard_similarity(openai, gemini, label_columns, assay_id_col=assay_id_col)
    consensus = identical_label_consensus(openai, gemini, label_columns, assay_id_col=assay_id_col)
    ensure_parent(consensus_out)
    consensus.to_csv(consensus_out, index=False)
    return {
        "openai_file": openai_path,
        "gemini_file": gemini_path,
        "n_openai_assays": int(openai[assay_id_col].nunique()),
        "n_gemini_assays": int(gemini[assay_id_col].nunique()),
        "n_common_assays": int(
            len(set(openai[assay_id_col].astype(str)) & set(gemini[assay_id_col].astype(str)))
        ),
        "n_consensus_assays": int(len(consensus)),
        "jaccard": float(score),
        "consensus_file": consensus_out,
        "label_columns": label_columns,
    }


def run(args: argparse.Namespace) -> None:
    summary: dict[str, object] = {}
    if args.openai_stage1 and args.gemini_stage1:
        summary["stage1"] = compare_pair(
            args.openai_stage1,
            args.gemini_stage1,
            STAGE1_LABEL_COLUMNS,
            args.consensus_stage1_out,
            assay_id_col=args.assay_id_col,
        )
    if args.openai_stage2 and args.gemini_stage2:
        summary["stage2"] = compare_pair(
            args.openai_stage2,
            args.gemini_stage2,
            STAGE2_LABEL_COLUMNS,
            args.consensus_stage2_out,
            assay_id_col=args.assay_id_col,
        )
    if "stage1" not in summary and "stage2" not in summary:
        raise SystemExit("Provide OpenAI and Gemini files for Stage 1, Stage 2, or both.")

    ensure_parent(args.summary_out)
    Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openai-stage1", default=None)
    parser.add_argument("--gemini-stage1", default=None)
    parser.add_argument("--openai-stage2", default=None)
    parser.add_argument("--gemini-stage2", default=None)
    parser.add_argument("--consensus-stage1-out", default="results/section_02/assay_stage1_consensus_openai_gemini.csv")
    parser.add_argument("--consensus-stage2-out", default="results/section_02/assay_stage2_consensus_openai_gemini.csv")
    parser.add_argument("--summary-out", default="results/section_02/openai_gemini_agreement.json")
    parser.add_argument("--assay-id-col", default="assay_id")
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
