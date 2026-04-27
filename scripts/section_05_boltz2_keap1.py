#!/usr/bin/env python
"""Section 5: KEAP1 Boltz-2 shortlist refinement utilities."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foodbio.boltz import (
    summarize_boltz_results,
    write_boltz_inputs,
)
from foodbio.config import ensure_parent
from foodbio.keap1 import load_ligands, load_protein_sequence


def write_inputs(args: argparse.Namespace) -> None:
    ligands = load_ligands(args.ligands)
    sequence = load_protein_sequence(args.fasta)
    paths = write_boltz_inputs(ligands, args.output_dir, protein_sequence=sequence)
    print("\n".join(str(p) for p in paths))
    print("\nRun Boltz-2 separately, for example:")
    print(f"boltz predict {args.output_dir} --use_msa_server --cache results/section_05/boltz_cache")


def summarize(args: argparse.Namespace) -> None:
    table = summarize_boltz_results(args.inputs)
    ensure_parent(args.output)
    table.to_csv(args.output, index=False)
    print(f"Wrote {len(table)} parsed Boltz JSON rows to {args.output}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_inputs = sub.add_parser("write-inputs")
    p_inputs.add_argument("--ligands", default=None, help="CSV with name and smiles columns.")
    p_inputs.add_argument("--fasta", default=None, help="Optional KEAP1 FASTA. Defaults to original notebook sequence.")
    p_inputs.add_argument("--output-dir", default="results/section_05/boltz_inputs")
    p_inputs.set_defaults(func=write_inputs)

    p_summary = sub.add_parser("summarize")
    p_summary.add_argument("inputs", nargs="+", help="Boltz JSON files or directories.")
    p_summary.add_argument("--output", default="results/section_05/boltz_summary.csv")
    p_summary.set_defaults(func=summarize)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
