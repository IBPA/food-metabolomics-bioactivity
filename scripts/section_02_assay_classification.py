#!/usr/bin/env python
"""Section 2: two-stage LLM assay classification.

The prompts are stored verbatim in prompts/ and mirror Supplementary Note 2:
Stage 1 assigns relevance/counterscreen labels, Stage 2 assigns therapeutic
directionality without re-evaluating relevance.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from tqdm import tqdm

from foodbio.assays import (
    STAGE1_COLUMNS,
    STAGE2_COLUMNS,
    build_assay_packets,
    make_batches,
    render_stage1_prompt,
    render_stage2_prompt,
)
from foodbio.config import ensure_parent


def parse_json_list(text: str) -> list[dict[str, Any]]:
    cleaned = text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    if cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    data = json.loads(cleaned)
    if isinstance(data, dict) and "assays" in data:
        data = data["assays"]
    if not isinstance(data, list):
        raise ValueError("Model response was not a JSON list.")
    return data


def call_openai(prompt: str, model: str, reasoning_effort: str) -> str:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set.")
    response = client.responses.create(
        model=model,
        input=prompt,
        reasoning={"effort": reasoning_effort},
        text={"verbosity": "low"},
    )
    return response.output_text


def call_gemini(prompt: str, model: str) -> str:
    from google import genai

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set.")
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(model=model, contents=prompt)
    return response.text


def call_llm(prompt: str, provider: str, model: str, reasoning_effort: str) -> str:
    if provider == "openai":
        return call_openai(prompt, model, reasoning_effort)
    if provider == "gemini":
        return call_gemini(prompt, model)
    raise ValueError(f"Unsupported provider: {provider}")


def run(args: argparse.Namespace) -> None:
    activities = pd.read_csv(args.input)
    packets = build_assay_packets(activities)
    packet_records = packets.to_dict(orient="records")
    batches = make_batches(packet_records, args.batch_size, args.max_chars_per_batch)

    if args.dry_run:
        prompt = render_stage1_prompt(args.stage1_prompt, batches[0])
        ensure_parent(args.dry_run_out).write_text(prompt, encoding="utf-8")
        print(f"Wrote first Stage 1 prompt to {args.dry_run_out}")
        return

    stage1_rows: list[dict[str, Any]] = []
    for batch in tqdm(batches, desc="Stage 1 relevance"):
        prompt = render_stage1_prompt(args.stage1_prompt, batch)
        response = call_llm(prompt, args.provider, args.model, args.reasoning_effort)
        stage1_rows.extend(parse_json_list(response))

    stage1 = pd.DataFrame(stage1_rows)
    for col in STAGE1_COLUMNS:
        if col not in stage1.columns:
            stage1[col] = ""
    ensure_parent(args.stage1_out)
    stage1[STAGE1_COLUMNS].to_csv(args.stage1_out, index=False)

    packet_lookup = dict(zip(packets["assay_id"].astype(str), packets["assay_packet"]))
    stage2_rows: list[dict[str, Any]] = []
    stage1_records = stage1[STAGE1_COLUMNS].to_dict(orient="records")
    stage2_batches = make_batches(stage1_records, args.batch_size, args.max_chars_per_batch)
    for batch in tqdm(stage2_batches, desc="Stage 2 directionality"):
        prompt = render_stage2_prompt(args.stage2_prompt, batch, packet_lookup)
        response = call_llm(prompt, args.provider, args.model, args.reasoning_effort)
        stage2_rows.extend(parse_json_list(response))

    stage2 = pd.DataFrame(# `stage2_rows` is a list that stores dictionaries representing the data for
    # Stage 2 directionality labels. These dictionaries are later used to create
    # a DataFrame containing the Stage 2 labels before writing them to a CSV
    # file.
    stage2_rows)
    for col in STAGE2_COLUMNS:
        if col not in stage2.columns:
            stage2[col] = ""
    ensure_parent(args.stage2_out)
    stage2[STAGE2_COLUMNS].to_csv(args.stage2_out, index=False)
    print(f"Wrote {len(stage1)} Stage 1 labels and {len(stage2)} Stage 2 labels.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="ChEMBL assay detail table.")
    parser.add_argument("--stage1-prompt", default="prompts/assay_stage1_relevance.md")
    parser.add_argument("--stage2-prompt", default="prompts/assay_stage2_directionality.md")
    parser.add_argument("--stage1-out", default="results/section_02/assay_stage1_relevance.csv")
    parser.add_argument("--stage2-out", default="results/section_02/assay_stage2_directionality.csv")
    parser.add_argument("--provider", choices=["openai", "gemini"], default="openai")
    parser.add_argument("--model", default="gpt-5.2")
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-chars-per-batch", type=int, default=352000)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dry-run-out", default="results/section_02/example_stage1_prompt.txt")
    parser.set_defaults(func=run)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
