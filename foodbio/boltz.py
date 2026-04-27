"""Boltz-2 KEAP1 input/output helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from foodbio.keap1 import DEFAULT_KEAP1_SEQUENCE


def boltz_yaml(protein_sequence: str, ligand_smiles: str) -> str:
    return f"""version: 1
sequences:
  - protein:
      id: A
      sequence: {protein_sequence}
  - ligand:
      id: B
      smiles: '{ligand_smiles}'
properties:
  - affinity:
      binder: B
"""


def write_boltz_inputs(
    ligands: pd.DataFrame,
    output_dir: str | Path,
    protein_sequence: str = DEFAULT_KEAP1_SEQUENCE,
    name_col: str = "name",
    smiles_col: str = "smiles",
) -> list[Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for _, row in ligands.iterrows():
        name = str(row[name_col]).replace("/", "_").replace(" ", "_")
        path = out / f"{name}.yaml"
        path.write_text(boltz_yaml(protein_sequence, str(row[smiles_col])), encoding="utf-8")
        paths.append(path)
    return paths


def parse_boltz_json(path: str | Path) -> dict[str, object]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    row: dict[str, object] = {"source_json": str(path)}
    for key, value in data.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            row[key] = value
    return row


def summarize_boltz_results(paths: Iterable[str | Path]) -> pd.DataFrame:
    rows = []
    for path in paths:
        p = Path(path)
        if p.is_file() and p.suffix == ".json":
            rows.append(parse_boltz_json(p))
        elif p.is_dir():
            for json_path in sorted(p.rglob("*.json")):
                rows.append(parse_boltz_json(json_path))
    return pd.DataFrame(rows)
