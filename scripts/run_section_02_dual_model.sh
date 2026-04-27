#!/usr/bin/env bash
set -euo pipefail

INPUT="${1:?Usage: scripts/run_section_02_dual_model.sh path/to/assay_details_uniqueAssayID.csv}"

python scripts/section_02_assay_classification.py \
  --input "$INPUT" \
  --provider openai \
  --model "${OPENAI_MODEL:-gpt-5.2}" \
  --reasoning-effort "${OPENAI_REASONING_EFFORT:-high}" \
  --stage1-out results/section_02/openai_stage1_relevance.csv \
  --stage2-out results/section_02/openai_stage2_directionality.csv

python scripts/section_02_assay_classification.py \
  --input "$INPUT" \
  --provider gemini \
  --model "${GEMINI_MODEL:-gemini-3-pro-preview}" \
  --stage1-out results/section_02/gemini_stage1_relevance.csv \
  --stage2-out results/section_02/gemini_stage2_directionality.csv

python scripts/section_02_assay_agreement.py \
  --openai-stage1 results/section_02/openai_stage1_relevance.csv \
  --gemini-stage1 results/section_02/gemini_stage1_relevance.csv \
  --openai-stage2 results/section_02/openai_stage2_directionality.csv \
  --gemini-stage2 results/section_02/gemini_stage2_directionality.csv
