"""Assay packet construction and two-stage prompt support."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd


STAGE1_COLUMNS = [
    "assay_id",
    "Antioxidant",
    "Anticancer",
    "Antidiabetic",
    "Antiinflammatory",
    "Reasoning",
]

STAGE2_COLUMNS = [
    "assay_id",
    "Antioxidant_Direction",
    "Anticancer_Direction",
    "Antidiabetic_Direction",
    "Antiinflammatory_Direction",
    "Evidence",
]

STAGE1_LABEL_COLUMNS = [
    "Antioxidant",
    "Anticancer",
    "Antidiabetic",
    "Antiinflammatory",
]

STAGE2_LABEL_COLUMNS = [
    "Antioxidant_Direction",
    "Anticancer_Direction",
    "Antidiabetic_Direction",
    "Antiinflammatory_Direction",
]


def safe_str(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    return str(value).strip()


def truncate(text: Any, max_chars: int) -> str:
    s = safe_str(text)
    if len(s) <= max_chars:
        return s
    head = s[: int(max_chars * 0.75)]
    tail = s[-int(max_chars * 0.15) :]
    return f"{head} ...[TRUNCATED {len(s) - len(head) - len(tail)} CHARS]... {tail}"


def build_assay_packets(
    activities: pd.DataFrame,
    max_assay_description_chars: int = 32000,
    max_sequence_chars: int = 120,
    max_packet_chars: int = 3500,
) -> pd.DataFrame:
    """Collapse ChEMBL compound-assay rows into one compact packet per assay."""
    df = activities.copy()
    if "assay_id" not in df.columns:
        raise KeyError("Input must contain an assay_id column.")
    df["assay_id"] = df["assay_id"].astype(str)

    required = [
        "standard_units",
        "src_id",
        "chembl_id",
        "standard_type",
        "standard_value",
        "pchembl_value",
        "assay_description",
        "assay_standard_type",
        "assay_organism",
        "relationship_type",
        "tid",
        "assay_type",
        "confidence_score",
        "bao_format",
        "curated_by",
        "target_type",
        "pref_name",
        "target_organism",
        "component_id",
        "accession",
        "component_type",
        "sequence",
        "doi",
    ]
    for col in required:
        if col not in df.columns:
            df[col] = ""

    df["pchembl_value_num"] = pd.to_numeric(df["pchembl_value"], errors="coerce")
    df["standard_value_num"] = pd.to_numeric(df["standard_value"], errors="coerce")

    packets: list[dict[str, str]] = []
    for assay_id, group in df.groupby("assay_id", dropna=False):
        first = group.iloc[0]
        sequence = safe_str(first.get("sequence", ""))
        meta = {
            "assay_id": safe_str(assay_id),
            "assay_description": truncate(first.get("assay_description", ""), max_assay_description_chars),
            "assay_type": safe_str(first.get("assay_type", "")),
            "bao_format": safe_str(first.get("bao_format", "")),
            "confidence_score": safe_str(first.get("confidence_score", "")),
            "assay_organism": safe_str(first.get("assay_organism", "")),
            "assay_standard_type": safe_str(first.get("assay_standard_type", "")),
            "target_type": safe_str(first.get("target_type", "")),
            "pref_name": safe_str(first.get("pref_name", "")),
            "target_organism": safe_str(first.get("target_organism", "")),
            "accession": safe_str(first.get("accession", "")),
            "component_type": safe_str(first.get("component_type", "")),
            "sequence_len": len(sequence),
            "sequence_snippet": truncate(sequence, max_sequence_chars),
            "doi": safe_str(first.get("doi", "")),
            "n_compound_rows": int(len(group)),
        }
        meta["standard_type_counts_top"] = (
            group["standard_type"].fillna("").astype(str).value_counts().head(8).to_dict()
        )
        meta["standard_units_counts_top"] = (
            group["standard_units"].fillna("").astype(str).value_counts().head(5).to_dict()
        )

        if group["pchembl_value_num"].notna().any():
            sample = pd.concat(
                [
                    group.sort_values("pchembl_value_num", ascending=False).head(3),
                    group.sort_values("pchembl_value_num", ascending=False).tail(3),
                ]
            )
        elif group["standard_value_num"].notna().any():
            sample = pd.concat(
                [
                    group.sort_values("standard_value_num", ascending=True).head(3),
                    group.sort_values("standard_value_num", ascending=True).tail(3),
                ]
            )
        else:
            sample = group.head(6)

        examples = [
            {
                "chembl_id": safe_str(row.get("chembl_id", "")),
                "standard_type": safe_str(row.get("standard_type", "")),
                "standard_value": safe_str(row.get("standard_value", "")),
                "standard_units": safe_str(row.get("standard_units", "")),
                "pchembl_value": safe_str(row.get("pchembl_value", "")),
                "relationship_type": safe_str(row.get("relationship_type", "")),
                "doi": safe_str(row.get("doi", "")),
            }
            for _, row in sample.iterrows()
        ]
        packet = truncate(json.dumps({"meta": meta, "examples": examples}, ensure_ascii=False), max_packet_chars)
        packets.append({"assay_id": safe_str(assay_id), "assay_packet": packet})
    return pd.DataFrame(packets)


def make_batches(items: list[dict[str, Any]], max_items: int, max_chars: int) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    current_chars = 0
    for item in items:
        text = json.dumps(item, ensure_ascii=False)
        addition = len(text) + 200
        if current and (len(current) >= max_items or current_chars + addition > max_chars):
            batches.append(current)
            current = []
            current_chars = 0
        current.append(item)
        current_chars += addition
    if current:
        batches.append(current)
    return batches


def render_stage1_prompt(template_path: str | Path, batch: list[dict[str, Any]]) -> str:
    template = Path(template_path).read_text(encoding="utf-8")
    formatted_inputs = "\n\n".join(
        f"--- ASSAY_ID: {item['assay_id']} ---\n{item['assay_packet']}" for item in batch
    )
    return template.format(len_batch=len(batch), formatted_inputs=formatted_inputs)


def render_stage2_prompt(
    template_path: str | Path,
    stage1_rows: list[dict[str, Any]],
    packet_lookup: dict[str, str] | None = None,
) -> str:
    template = Path(template_path).read_text(encoding="utf-8")
    records = []
    for row in stage1_rows:
        assay_id = safe_str(row.get("assay_id"))
        enriched = dict(row)
        if packet_lookup and assay_id in packet_lookup:
            enriched["assay_packet"] = packet_lookup[assay_id]
        records.append(enriched)
    return template.format(stage1_records=json.dumps(records, ensure_ascii=False, indent=2))


def normalize_label_value(value: Any) -> str:
    return safe_str(value).lower().replace("-", "_").replace(" ", "_")


def label_token_set(
    labels: pd.DataFrame,
    label_columns: list[str],
    assay_id_col: str = "assay_id",
) -> set[str]:
    """Represent assay labels as assay_id|column|value tokens for Jaccard scoring."""
    missing = [col for col in [assay_id_col, *label_columns] if col not in labels.columns]
    if missing:
        raise KeyError(f"Label table missing columns: {missing}")
    tokens: set[str] = set()
    for _, row in labels.iterrows():
        assay_id = safe_str(row[assay_id_col])
        if not assay_id:
            continue
        for col in label_columns:
            tokens.add(f"{assay_id}|{col}|{normalize_label_value(row[col])}")
    return tokens


def jaccard_similarity(
    left: pd.DataFrame,
    right: pd.DataFrame,
    label_columns: list[str],
    assay_id_col: str = "assay_id",
) -> float:
    left_tokens = label_token_set(left, label_columns, assay_id_col)
    right_tokens = label_token_set(right, label_columns, assay_id_col)
    union = left_tokens | right_tokens
    if not union:
        return 1.0
    return len(left_tokens & right_tokens) / len(union)


def identical_label_consensus(
    openai_labels: pd.DataFrame,
    gemini_labels: pd.DataFrame,
    label_columns: list[str],
    assay_id_col: str = "assay_id",
) -> pd.DataFrame:
    """Retain assays where OpenAI and Gemini assign identical labels."""
    left = openai_labels.copy()
    right = gemini_labels.copy()
    left[assay_id_col] = left[assay_id_col].astype(str)
    right[assay_id_col] = right[assay_id_col].astype(str)

    merged = left[[assay_id_col, *label_columns]].merge(
        right[[assay_id_col, *label_columns]],
        on=assay_id_col,
        suffixes=("_openai", "_gemini"),
        how="inner",
    )
    identical = pd.Series(True, index=merged.index)
    for col in label_columns:
        identical &= (
            merged[f"{col}_openai"].map(normalize_label_value)
            == merged[f"{col}_gemini"].map(normalize_label_value)
        )
    consensus = merged.loc[identical, [assay_id_col] + [f"{col}_openai" for col in label_columns]].copy()
    consensus.columns = [assay_id_col, *label_columns]
    return consensus.sort_values(assay_id_col).reset_index(drop=True)
