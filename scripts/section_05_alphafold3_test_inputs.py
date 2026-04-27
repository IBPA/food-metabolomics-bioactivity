#!/usr/bin/env python
"""Write separate AlphaFold 3 test inputs for the KEAP1 case-study controls.

These files document the small AF3 compatibility check mentioned in the
supplementary information. They are not used by the downstream Boltz-2 ranking
workflow.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from foodbio.alphafold3 import write_alphafold3_inputs
from foodbio.keap1 import load_ligands, load_protein_sequence


def write_inputs(args: argparse.Namespace) -> None:
    ligands = load_ligands(args.ligands)
    sequence = load_protein_sequence(args.fasta)
    seeds = [int(seed) for seed in args.model_seeds.split(",") if seed.strip()]
    paths = write_alphafold3_inputs(
        ligands,
        args.output_dir,
        protein_sequence=sequence,
        model_seeds=seeds,
        version=args.af3_version,
    )
    print("\n".join(str(path) for path in paths))
    print("\nAF3 was used only as a separate test input check, not for downstream ranking.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ligands", default=None, help="CSV with name and smiles columns.")
    parser.add_argument("--fasta", default=None, help="Optional KEAP1 FASTA. Defaults to the manuscript sequence.")
    parser.add_argument("--output-dir", default="results/section_05/alphafold3_test_inputs")
    parser.add_argument("--model-seeds", default="1")
    parser.add_argument("--af3-version", type=int, default=4)
    parser.set_defaults(func=write_inputs)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
