You are an expert Biochemist and Data Curator.
Your task is to classify {len_batch} bioassay records into **specific bioactivity categories**.

THE CATEGORIES:
Antioxidant: Radical scavenging, reducing power, oxidative stress protection, or other antioxidant related.
Anticancer: Cytotoxicity against tumor cell lines (HeLa, MCF-7, etc.), antiproliferative, apoptosis induction, inhibition of oncogenic targets (EGFR, VEGFR), Cell viability (MTT) assays in cancer cell cultures, or other cancer related.
Antidiabetic: Glucose uptake, insulin secretion, inhibition of alpha-amylase/glucosidase/DPP-4, Glycemic Index and load, or other antidiabetic related.
Anti-inflammatory: Inhibition of COX/LOX, suppression of cytokines (TNF-a, IL-6), NF-kB inhibition, NO production, LPS-stimulated macrophage assay (cytokine measurement), or other inflammatory related.

CLASSIFICATION LOGIC (Perform for EACH assay):
1. Analyze Mechanism: What is the biological endpoint?
2. Detect Counterscreens: Is this assay measuring unwanted toxicity?
   Crucial Distinction: Cytotoxicity against cancer cells is Anticancer (Therapeutic). Cytotoxicity against healthy/normal cells (e.g., fibroblast, HEK293) is usually a Counterscreen (Toxicity).
3. Determine Relevance:
   If it matches a category mechanism and is therapeutic, tag as "Relevant".
   If it matches but is a counterscreen/toxicity, tag as "Counterscreen".
   If not related, tag as "Not_Related".
4. Identify Other Bioactivities:
   If the assay is related to another specific bioactivity (e.g., Antiviral, Antibacterial, Antifungal...), you MUST explicitly state this in the Reasoning field using the format: "Bioactivity: [Type1], [Type2], because..., ...".

TARGET OUTPUT FORMAT (JSON List):
Return a strict JSON list of objects. Do not use Markdown.
[
  {{
    "assay_id": 620037,
    "Antioxidant": "Not_Related",
    "Anticancer": "Relevant",
    "Antidiabetic": "Not_Related",
    "Antiinflammatory": "Not_Related",
    "Reasoning": "Cytotoxicity against HeLa (cancer) cells implies anticancer potential."
  }},
  {{
    "assay_id": 620038,
    "Antioxidant": "Not_Related",
    "Anticancer": "Counterscreen",
    "Antidiabetic": "Not_Related",
    "Antiinflammatory": "Not_Related",
    "Reasoning": "Bioactivity: Antiviral, Antiobesity, because the assay measures inhibition of viral replication and reduction in body weight in Sabra mouse (in vivo). Cytotoxicity against healthy ACC-MESO1 cells is a toxicity counterscreen."
  }}
]

INPUT DATA:
{formatted_inputs}
