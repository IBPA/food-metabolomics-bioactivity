"""Chemical feature and retention-index helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


def _load_rdkit():
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, MACCSkeys
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.ML.Descriptors import MoleculeDescriptors
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError(
            "RDKit is required for molecular featurization. Install the conda "
            "environment in environment.yml or add rdkit to your environment."
        ) from exc
    return Chem, Descriptors, MACCSkeys, rdFingerprintGenerator, MoleculeDescriptors


@dataclass(frozen=True)
class FeatureSpec:
    descriptor_names: list[str]
    morgan_size: int = 2048
    maccs_size: int = 167

    @property
    def all_names(self) -> list[str]:
        return (
            self.descriptor_names
            + [f"Morgan_{i}" for i in range(self.morgan_size)]
            + [f"MACCS_{i}" for i in range(self.maccs_size)]
        )


def default_feature_spec() -> FeatureSpec:
    _, Descriptors, _, _, _ = _load_rdkit()
    return FeatureSpec(descriptor_names=[name for name, _ in Descriptors.descList])


def featurize_smiles(smiles: str, spec: FeatureSpec | None = None) -> list[float] | None:
    """Return RDKit descriptors + Morgan + MACCS features for one SMILES."""
    Chem, _, MACCSkeys, rdFingerprintGenerator, MoleculeDescriptors = _load_rdkit()
    if spec is None:
        spec = default_feature_spec()
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    descriptor_calc = MoleculeDescriptors.MolecularDescriptorCalculator(spec.descriptor_names)
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=spec.morgan_size)
    try:
        descriptors = list(descriptor_calc.CalcDescriptors(mol))
        morgan = list(morgan_gen.GetFingerprint(mol))
        maccs = list(MACCSkeys.GenMACCSKeys(mol))
    except Exception:
        return None
    return descriptors + morgan + maccs


def featurize_table(
    frame: pd.DataFrame,
    smiles_col: str = "smiles",
    spec: FeatureSpec | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Featurize a table and return (features, valid_row_mask)."""
    if spec is None:
        spec = default_feature_spec()
    rows: list[list[float] | None] = [featurize_smiles(s, spec) for s in frame[smiles_col]]
    valid = pd.Series([row is not None for row in rows], index=frame.index, name="valid_smiles")
    features = pd.DataFrame(
        [row for row in rows if row is not None],
        columns=spec.all_names,
        index=frame.index[valid],
    )
    features = features.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return features, valid


def assign_ri_confidence(
    delta_ri: pd.Series | Iterable[float],
    high_threshold: float = 5.0,
    medium_threshold: float = 25.0,
) -> pd.Series:
    """Map absolute RI error to manuscript confidence bins.

    Confidence 1 = high, 2 = medium, 3 = low. Missing candidates remain NA.
    The 5/25 cutoffs match Supplementary Note 1 and Supplementary Data 1.
    """
    delta = pd.Series(delta_ri, dtype="float64")
    confidence = pd.Series(pd.NA, index=delta.index, dtype="Int64")
    confidence[delta < high_threshold] = 1
    confidence[delta.between(high_threshold, medium_threshold, inclusive="both")] = 2
    confidence[delta > medium_threshold] = 3
    return confidence


def choose_best_ri_candidate(
    targets: pd.DataFrame,
    candidates: pd.DataFrame,
    target_formula_col: str = "Formula",
    target_ri_col: str = "Reported_RI",
    candidate_formula_col: str = "Formula",
    candidate_predicted_ri_col: str = "Predicted_RI",
) -> pd.DataFrame:
    """Choose the candidate with smallest absolute RI error for each target row."""
    target = targets.copy()
    cand = candidates.copy()
    target["_target_idx"] = range(len(target))
    merged = target.merge(
        cand,
        left_on=target_formula_col,
        right_on=candidate_formula_col,
        how="left",
        suffixes=("", "_candidate"),
    )
    merged["delta_RI"] = (
        pd.to_numeric(merged[target_ri_col], errors="coerce")
        - pd.to_numeric(merged[candidate_predicted_ri_col], errors="coerce")
    ).abs()
    merged = merged.sort_values(["_target_idx", "delta_RI"], na_position="last")
    best = merged.drop_duplicates("_target_idx", keep="first").sort_values("_target_idx")
    return best.drop(columns=["_target_idx"]).reset_index(drop=True)
