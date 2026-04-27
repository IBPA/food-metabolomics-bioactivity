# Data

Included files:

- `data_v4/`: FoodAtlas v4 parquet snapshot.
- `ptfi_CompoundLibrary_RI_unique.csv`: PTFI RI calibration library with CID, InChIKey, formula, RI, and SMILES.
- `ptfi_500_foods_antioxidant_literature_values.csv`: antioxidant literature target values used by the prediction workflow.

Not included:

- Large PubChem CID/formula/SMILES/InChIKey dumps.
- Full raw ChEMBL activity exports.
- Full PTFI discovery concentration matrices.


Use `config/reproducibility.example.yaml` to point the scripts to local copies of these external inputs.
