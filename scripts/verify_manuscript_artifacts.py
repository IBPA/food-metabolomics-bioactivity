#!/usr/bin/env python
"""Lightweight artifact checks for a GitHub-ready manuscript repository."""

from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from foodbio.chem import assign_ri_confidence


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    checks: dict[str, object] = {}

    required = [
        "docs/manuscript_v8.docx",
        "docs/supplementary_information_v6.docx",
        "docs/supplementary_data_1.csv",
        "prompts/assay_stage1_relevance.md",
        "prompts/assay_stage2_directionality.md",
        "scripts/section_01_ri_annotation.py",
        "scripts/section_02_assay_classification.py",
        "scripts/section_02_assay_agreement.py",
        "scripts/run_section_02_dual_model.sh",
        "scripts/section_03_bioactivity_scores.py",
        "scripts/section_04_food_bioactivity_prediction.py",
        "scripts/section_04_compare_feature_sets.py",
        "scripts/section_05_boltz2_keap1.py",
        "scripts/section_05_alphafold3_test_inputs.py",
        "scripts/manuscript_food_clustering.py",
        "scripts/build_pubchem_candidates.py",
        "examples/section_05/alphafold3/PTF42551_C9H8O3_RI181.json",
    ]
    checks["required_files"] = {path: (root / path).exists() for path in required}

    supp = pd.read_csv(root / "docs/supplementary_data_1.csv")
    delta = (supp["Reported_RI"] - supp["Predicted_RI"]).abs()
    computed = assign_ri_confidence(delta)
    checks["supplementary_data_1"] = {
        "rows": int(len(supp)),
        "confidence_counts": {
            str(k): int(v) for k, v in supp["confidence"].value_counts(dropna=False).sort_index().items()
        },
        "computed_threshold_counts_5_25": {
            str(k): int(v) for k, v in computed.value_counts(dropna=False).sort_index().items()
        },
        "confidence_matches_5_25": bool(supp["confidence"].astype("Int64").equals(computed.astype("Int64"))),
    }

    figure_checks = {f"Figures/Figure{i}.pdf": (root / f"Figures/Figure{i}.pdf").exists() for i in range(1, 6)}
    checks["figures"] = figure_checks
    print(json.dumps(checks, indent=2))

    failed = [
        name
        for group in [checks["required_files"], checks["figures"]]
        for name, ok in group.items()
        if not ok
    ]
    if failed or not checks["supplementary_data_1"]["confidence_matches_5_25"]:
        raise SystemExit("One or more manuscript artifact checks failed.")


if __name__ == "__main__":
    main()
