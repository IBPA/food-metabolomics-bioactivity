"""AlphaFold 3 test-input helpers for the KEAP1 case-study controls."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from foodbio.keap1 import DEFAULT_KEAP1_SEQUENCE


def alphafold3_input(
    job_name: str,
    protein_sequence: str,
    ligand_smiles: str,
    model_seeds: list[int] | None = None,
    version: int = 4,
) -> dict[str, object]:
    """Build a single AlphaFold 3 protein-ligand test input."""
    if model_seeds is None:
        model_seeds = [1]
    return {
        "name": job_name,
        "modelSeeds": model_seeds,
        "sequences": [
            {
                "protein": {
                    "id": "A",
                    "sequence": protein_sequence,
                }
            },
            {
                "ligand": {
                    "id": "B",
                    "smiles": ligand_smiles,
                }
            },
        ],
        "dialect": "alphafold3",
        "version": version,
    }


def write_alphafold3_inputs(
    ligands: pd.DataFrame,
    output_dir: str | Path,
    protein_sequence: str = DEFAULT_KEAP1_SEQUENCE,
    name_col: str = "name",
    smiles_col: str = "smiles",
    model_seeds: list[int] | None = None,
    version: int = 4,
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for _, row in ligands.iterrows():
        name = str(row[name_col]).replace("/", "_").replace(" ", "_")
        path = out / f"{name}.json"
        payload = alphafold3_input(
            job_name=name,
            protein_sequence=protein_sequence,
            ligand_smiles=str(row[smiles_col]),
            model_seeds=model_seeds,
            version=version,
        )
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        paths.append(path)
    return paths
