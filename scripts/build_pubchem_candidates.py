#!/usr/bin/env python
"""Build formula-matched PubChem candidate tables for Section 1.

The original analysis used PubChem CID/formula, CID/SMILES, and CID/InChIKey
dumps. This utility filters those large dumps to formulas observed in the PTFI
unidentified metabolite table, then joins SMILES and InChIKey metadata.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from foodbio.config import ensure_parent


def read_table(path: str, sep: str | None, usecols: list[str] | None = None, chunksize: int | None = None):
    if sep is None:
        sep = "\t" if path.endswith((".tsv", ".txt")) else ","
    return pd.read_csv(path, sep=sep, usecols=usecols, chunksize=chunksize)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "cid": "CID",
        "pubchem_cid": "CID",
        "formula": "Formula",
        "molecular_formula": "Formula",
        "smiles": "smiles",
        "canonical_smiles": "smiles",
        "isomeric_smiles": "smiles",
        "inchi_key": "InchiKey",
        "inchikey": "InchiKey",
    }
    return df.rename(columns={c: aliases.get(c.lower(), c) for c in df.columns})


def run(args: argparse.Namespace) -> None:
    targets = normalize_columns(pd.read_csv(args.target_formulas))
    if args.formula_col != "Formula":
        targets = targets.rename(columns={args.formula_col: "Formula"})
    formulas = set(targets["Formula"].dropna().astype(str))

    chunks = read_table(args.cid_formula, args.sep, chunksize=args.chunksize)
    filtered_parts = []
    iterator = chunks if hasattr(chunks, "__iter__") and not isinstance(chunks, pd.DataFrame) else [chunks]
    for chunk in iterator:
        chunk = normalize_columns(chunk)
        if "CID" not in chunk.columns or "Formula" not in chunk.columns:
            raise KeyError("CID/formula table must contain CID and Formula columns.")
        filtered_parts.append(chunk[chunk["Formula"].astype(str).isin(formulas)][["CID", "Formula"]])
    candidates = pd.concat(filtered_parts, ignore_index=True).drop_duplicates()

    if args.cid_smiles:
        smiles = normalize_columns(read_table(args.cid_smiles, args.sep))
        candidates = candidates.merge(smiles[["CID", "smiles"]].drop_duplicates("CID"), on="CID", how="left")
    if args.cid_inchikey:
        inchikey = normalize_columns(read_table(args.cid_inchikey, args.sep))
        candidates = candidates.merge(inchikey[["CID", "InchiKey"]].drop_duplicates("CID"), on="CID", how="left")

    ensure_parent(args.output)
    candidates.to_csv(args.output, index=False)
    print(f"Wrote {len(candidates):,} PubChem candidates to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-formulas", required=True, help="PTFI target table with formula values.")
    parser.add_argument("--cid-formula", required=True, help="PubChem CID/formula dump.")
    parser.add_argument("--cid-smiles", default=None, help="Optional PubChem CID/SMILES dump.")
    parser.add_argument("--cid-inchikey", default=None, help="Optional PubChem CID/InChIKey dump.")
    parser.add_argument("--formula-col", default="Formula")
    parser.add_argument("--sep", default=None)
    parser.add_argument("--chunksize", type=int, default=1_000_000)
    parser.add_argument("--output", default="results/section_01/pubchem_formula_candidates.csv")
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
