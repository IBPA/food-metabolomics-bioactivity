# Food Metabolomics Bioactivity Prioritization

code for:

**From metabolomics dark matter to bioactivity: A computational framework for prioritizing food-derived bioactive compounds reveals uncommon molecular patterns**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python ≥3.10](https://img.shields.io/badge/python-%E2%89%A53.10-blue.svg)](https://www.python.org/)
[![Code: npj Science of Food](https://img.shields.io/badge/code%20for-npj%20Sci.%20Food-1f6feb)](https://www.nature.com/npjscifood/)
[![FoodAtlas v4](https://img.shields.io/badge/FoodAtlas-v4-2ea44f)](https://foodatlas.ai)




## Quick Start

Create the environment:

```bash
conda env create -f environment.yml
conda activate foodbio
```

Or use the pip fallback:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```



## Section Workflows

### Main Manuscript Food Clustering

Run HDBSCAN and t-SNE on the food-by-metabolite matrix:

```bash
python scripts/food_clustering.py \
  --matrix path/to/ptfi_food_by_metabolite_matrix.csv
```

### 1. RI Calibration and Annotation

Benchmark the eight RI regressors:

```bash
python scripts/section_01_ri_annotation.py train
```


To rebuild formula-matched PubChem candidates from local PubChem dumps:

```bash
python scripts/build_pubchem_candidates.py \
  --target-formulas path/to/ptfi_unidentified_metabolites.csv \
  --cid-formula path/to/pubchem_cid_formula.tsv \
  --cid-smiles path/to/pubchem_cid_smiles.tsv \
  --cid-inchikey path/to/pubchem_cid_inchikey.tsv
```

### 2. Assay Classification


```bash
python scripts/section_02_assay_classification.py \
  --input path/to/assay_details_uniqueAssayID.csv \
  --provider openai \
  --model gpt-5.2 \
  --stage1-out results/section_02/openai_stage1_relevance.csv \
  --stage2-out results/section_02/openai_stage2_directionality.csv
```

Run the Gemini pass the same way:

```bash
python scripts/section_02_assay_classification.py \
  --input path/to/assay_details_uniqueAssayID.csv \
  --provider gemini \
  --model gemini-3-pro-preview \
  --stage1-out results/section_02/gemini_stage1_relevance.csv \
  --stage2-out results/section_02/gemini_stage2_directionality.csv
```

Then calculate OpenAI/Gemini Jaccard agreement and retain only identical labels:

```bash
python scripts/section_02_assay_agreement.py \
  --openai-stage1 results/section_02/openai_stage1_relevance.csv \
  --gemini-stage1 results/section_02/gemini_stage1_relevance.csv \
  --openai-stage2 results/section_02/openai_stage2_directionality.csv \
  --gemini-stage2 results/section_02/gemini_stage2_directionality.csv
```

Or run the full dual-model workflow:

```bash
scripts/run_section_02_dual_model.sh path/to/assay_details_uniqueAssayID.csv
```

Set `OPENAI_API_KEY` or `GOOGLE_API_KEY` in the environment. 

### 3. Bioactivity Score Calculation

Create directionally consistent compound-level records and optional food-level scores:

```bash
python scripts/section_03_bioactivity_scores.py \
  --activities path/to/compound_assay_activity_table.csv \
  --stage2-labels results/section_02/assay_stage2_consensus_openai_gemini.csv \
  --concentrations path/to/food_by_compound_concentrations.csv \
  --concentration-unit molar
```


### 4. Whole-Food Bioactivity Prediction Model

Benchmark 11 regressors:

```bash
python scripts/section_04_food_bioactivity_prediction.py \
  --features path/to/food_by_metabolite_or_bioactivity_matrix.csv \
  --target data/ptfi_500_foods_antioxidant_literature_values.csv
```

### 5. KEAP1 Boltz-2 Shortlist Refinement

Write Boltz-2 YAML inputs for the KEAP1 case study:

```bash
python scripts/section_05_boltz2_keap1.py write-inputs
```

After running Boltz-2 externally, summarize JSON outputs:

```bash
python scripts/section_05_boltz2_keap1.py summarize path/to/boltz_results
```

## Data Notes

The PTFI dataset analyzed in this study was accessed through the American Heart Association Precision Medicine Platform (https://pmp.heart.org/ptfi-data-resource), version `v3_2025_12`, under **CC-BY-NC-4.0**. PTFI raw LC-MS feature tables are not redistributed in this repository; reviewers and users with PMP access can use the per-section READMEs to wire the cleaned exports into the notebooks.

External resources used in the pipeline:

| Source | Version / Snapshot | Used in | Bundled here? |
|---|---|---|---|
| PTFI metabolomics | v3_2025_12 (PMP) | All | No — request via PMP |
| ChEMBL | v36 (https://www.ebi.ac.uk/chembl/) | §2, §3, §4 | No — download externally |
| PubChem (CID-Mass / CID-SMILES / CID-InChIKey) | FTP snapshot 2026-01-25 | §1 | No — download externally |
| FoodAtlas knowledge graph | v4 (https://foodatlas.ai) | §0, §3, §4 | **Yes** — `data/foodatlas_v4/` |
| KEAP1 protein sequence | UniProt Q14145 / P08170 | §5 | Embedded in `0foodbio/boltz.py` |
| FRAP antioxidant literature values | Carlsen et al. 2010; Rico et al. 2021 | §4 supervised target | **Yes** — `data/ptfi_500_foods_antioxidant_literature_values.csv` |
| PTFI RI library (identified compounds) | shipped with PMP release | §1 supervised training | **Yes** — `data/ptfi_CompoundLibrary_RI_unique.csv` |
| Final RI-tiered annotations (manuscript output) | this work | §3 input | **Yes** — `docs/supplementary_data_1.csv` |



## Citation

```bibtex
@article{Gupta2026FoodMetabolomicsBioactivity,
  title   = {From metabolomics dark matter to bioactivity: A computational framework for prioritizing food-derived bioactive compounds reveals uncommon molecular patterns},
  author  = {Gupta, Pranav and Gunning, Michael and Ahmed, Selena and Tagkopoulos, Ilias},
  journal = {in process,
  year    = {2026},
  note    = {}
}
```



## Acknowledgments

We would like to thank the members of the Tagkopoulos lab for helpful discussions and comments, and **The Periodic Table of Food Initiative (PTFI)** for the provision of the data on 322 foods. This work was supported by the **USDA-NIFA AI Institute for Next Generation Food Systems (AIFS)** (USDA-NIFA award number 2020-67021-32855) and a grant from **The Rockefeller Foundation**.

## License

The **code** in this repository is released under the [MIT License](LICENSE). The **data** files bundled under `data/` carry their own upstream licenses; see [`data/README.md`](data/README.md). In particular, the PTFI-derived inputs distributed via the AHA Precision Medicine Platform are **CC-BY-NC-4.0** and are therefore *not* redistributed here.