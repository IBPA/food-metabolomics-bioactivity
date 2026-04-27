"""Bioactivity score calculations described in Supplementary Note 3."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


THERAPEUTIC_LABELS = {
    "Antioxidant_Direction": ("Antioxidant", "Pro-oxidant"),
    "Anticancer_Direction": ("Anticancer", "Pro-cancer"),
    "Antidiabetic_Direction": ("Anti-diabetic", "Pro-diabetic"),
    "Antiinflammatory_Direction": ("Anti-inflammatory", "Pro-inflammatory"),
}

CLASS_NAMES = {
    "Antioxidant_Direction": "antioxidant",
    "Anticancer_Direction": "anticancer",
    "Antidiabetic_Direction": "antidiabetic",
    "Antiinflammatory_Direction": "antiinflammatory",
}


@dataclass(frozen=True)
class ConcentrationSpec:
    unit: str = "mg_per_100g"
    aqueous_volume_l_per_100g: float = 0.1


def pchembl_to_molar_potency(pchembl: pd.Series | Iterable[float]) -> pd.Series:
    values = pd.to_numeric(pd.Series(pchembl), errors="coerce")
    return 10.0 ** (-values)


def concentration_to_molar(
    concentration: pd.Series | np.ndarray,
    molecular_weight: pd.Series | np.ndarray | float | None = None,
    spec: ConcentrationSpec | None = None,
) -> pd.Series:
    """Convert common food-concentration units to mol/L.

    The manuscript assumes 100 g food approximates 0.1 L aqueous volume.
    Supported units: molar, uM, umol_per_100g, mg_per_100g.
    """
    if spec is None:
        spec = ConcentrationSpec()
    conc = pd.to_numeric(pd.Series(concentration), errors="coerce").clip(lower=0)
    unit = spec.unit.lower()

    if unit in {"m", "molar", "mol_l", "mol_per_l"}:
        return conc
    if unit in {"um", "micromolar", "umol_l", "umol_per_l"}:
        return conc * 1e-6
    if unit in {"umol_per_100g", "micromol_per_100g"}:
        return conc * 1e-6 / spec.aqueous_volume_l_per_100g
    if unit in {"mg_per_100g", "mg/100g"}:
        if molecular_weight is None:
            raise ValueError("molecular_weight is required for mg_per_100g conversion.")
        mw = pd.to_numeric(pd.Series(molecular_weight, index=conc.index), errors="coerce")
        grams_per_l = conc * 1e-3 / spec.aqueous_volume_l_per_100g
        return grams_per_l / mw
    raise ValueError(f"Unsupported concentration unit: {spec.unit}")


def hill_effect(concentration_molar: pd.Series, potency_molar: pd.Series, hill: float = 1.0) -> pd.Series:
    """Single-compound Emax=1 Hill response."""
    c = pd.to_numeric(concentration_molar, errors="coerce").clip(lower=0)
    ec50 = pd.to_numeric(potency_molar, errors="coerce")
    ratio = (c / ec50).replace([np.inf, -np.inf], np.nan)
    response = ratio.pow(hill) / (1.0 + ratio.pow(hill))
    return response.fillna(0.0).clip(lower=0.0, upper=1.0)


def concentration_addition_effect(
    concentrations_molar: pd.Series,
    potencies_molar: pd.Series,
    hill: float = 1.0,
) -> float:
    """Aggregate same-direction effects by concentration addition.

    For Hill slope 1, this is total_toxic_units / (1 + total_toxic_units).
    The sum is computed on the log scale for numerical stability.
    """
    c = pd.to_numeric(concentrations_molar, errors="coerce").clip(lower=0)
    ec50 = pd.to_numeric(potencies_molar, errors="coerce")
    valid = c.gt(0) & ec50.gt(0) & c.notna() & ec50.notna()
    if not valid.any():
        return 0.0
    log_units = hill * (np.log(c[valid]) - np.log(ec50[valid]))
    max_log = float(log_units.max())
    total_units = float(np.exp(max_log) * np.exp(log_units - max_log).sum())
    return total_units / (1.0 + total_units)


def directional_activity_records(
    activities: pd.DataFrame,
    stage2_labels: pd.DataFrame,
    assay_id_col: str = "assay_id",
    entity_col: str = "entity_id",
    pchembl_col: str = "pchembl_value",
    include_uncertain: bool = False,
) -> pd.DataFrame:
    """Create long-format compound/class/potency records from classified assays."""
    required = {assay_id_col, entity_col, pchembl_col}
    missing = required - set(activities.columns)
    if missing:
        raise KeyError(f"Activities table missing columns: {sorted(missing)}")

    merged = activities.merge(stage2_labels, on=assay_id_col, how="inner")
    long_records: list[dict[str, object]] = []
    for direction_col, (therapeutic, harmful) in THERAPEUTIC_LABELS.items():
        if direction_col not in merged.columns:
            continue
        class_name = CLASS_NAMES[direction_col]
        for _, row in merged.iterrows():
            label = str(row.get(direction_col, "")).strip()
            if label == therapeutic:
                sign = 1
            elif label == harmful:
                sign = -1
            elif include_uncertain and label == "Uncertain":
                sign = 0
            else:
                continue
            pchembl = pd.to_numeric(pd.Series([row.get(pchembl_col)]), errors="coerce").iloc[0]
            if pd.isna(pchembl):
                continue
            long_records.append(
                {
                    "entity_id": row[entity_col],
                    "assay_id": row[assay_id_col],
                    "bioactivity_class": class_name,
                    "direction_label": label,
                    "direction_sign": sign,
                    "pchembl_value": float(pchembl),
                    "potency_molar": float(10.0 ** (-pchembl)),
                }
            )
    return pd.DataFrame(long_records)


def compound_bioactivity_scores(records: pd.DataFrame) -> pd.DataFrame:
    """Summarize assay-level records into compound-level potency evidence."""
    if records.empty:
        return pd.DataFrame(
            columns=[
                "entity_id",
                "bioactivity_class",
                "direction_sign",
                "median_pchembl",
                "n_assays",
                "median_potency_molar",
            ]
        )
    grouped = (
        records.groupby(["entity_id", "bioactivity_class", "direction_sign"], as_index=False)
        .agg(median_pchembl=("pchembl_value", "median"), n_assays=("assay_id", "nunique"))
    )
    grouped["median_potency_molar"] = 10.0 ** (-grouped["median_pchembl"])
    return grouped


def food_bioactivity_scores(
    concentration_matrix: pd.DataFrame,
    compound_scores: pd.DataFrame,
    sample_id_col: str = "sample_id",
    concentration_unit: str = "molar",
    molecular_weight_col: str = "molecular_weight",
) -> pd.DataFrame:
    """Map a food-by-compound matrix to food-level bioactivity scores."""
    if sample_id_col not in concentration_matrix.columns:
        raise KeyError(f"Concentration matrix must contain {sample_id_col}.")
    if compound_scores.empty:
        return concentration_matrix[[sample_id_col]].copy()

    compound_scores = compound_scores.copy()
    compound_scores["entity_id"] = compound_scores["entity_id"].astype(str)
    result = pd.DataFrame({sample_id_col: concentration_matrix[sample_id_col].values})
    compound_cols = [c for c in concentration_matrix.columns if c != sample_id_col]
    score_entities = set(compound_scores["entity_id"].astype(str))
    matched_cols = [c for c in compound_cols if str(c) in score_entities]

    if not matched_cols:
        raise ValueError("No concentration columns matched compound score entity_id values.")

    spec = ConcentrationSpec(unit=concentration_unit)
    for cls in sorted(compound_scores["bioactivity_class"].unique()):
        class_scores = []
        class_records = compound_scores[compound_scores["bioactivity_class"] == cls]
        for _, sample in concentration_matrix.iterrows():
            anti_effect = 0.0
            pro_effect = 0.0
            for sign, target in [(1, "anti"), (-1, "pro")]:
                subset = class_records[class_records["direction_sign"] == sign]
                entities = [e for e in subset["entity_id"].astype(str) if e in matched_cols]
                if not entities:
                    continue
                concentrations = pd.Series([sample[e] for e in entities], index=entities)
                potencies = subset.set_index("entity_id").loc[entities, "median_potency_molar"]
                if concentration_unit.lower() in {"mg_per_100g", "mg/100g"}:
                    if molecular_weight_col not in subset.columns:
                        raise ValueError(
                            "molecular_weight column is required for mg_per_100g food scoring."
                        )
                    mw = subset.set_index("entity_id").loc[entities, molecular_weight_col]
                    molar = concentration_to_molar(concentrations, mw, spec)
                else:
                    molar = concentration_to_molar(concentrations, None, spec)
                effect = concentration_addition_effect(molar, potencies)
                if target == "anti":
                    anti_effect = effect
                else:
                    pro_effect = effect
            class_scores.append(anti_effect - pro_effect)
        result[f"{cls}_score"] = class_scores
    return result
