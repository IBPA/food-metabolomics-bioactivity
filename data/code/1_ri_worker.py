
import warnings
warnings.filterwarnings("ignore")

from rdkit import Chem
from rdkit.Chem import Descriptors, MACCSkeys
from rdkit.Chem import rdFingerprintGenerator
from rdkit.ML.Descriptors import MoleculeDescriptors

_desc_names   = [d[0] for d in Descriptors.descList]
_desc_calc    = MoleculeDescriptors.MolecularDescriptorCalculator(_desc_names)
_morgan_gen   = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_morgan_names = [f"Morgan_{i}" for i in range(2048)]
_maccs_names  = [f"MACCS_{i}"  for i in range(167)]
ALL_NAMES     = _desc_names + _morgan_names + _maccs_names  # 2432 features

def featurize_single(smi):
    if not isinstance(smi, str):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    try:
        rd = list(_desc_calc.CalcDescriptors(mol))
        mo = list(_morgan_gen.GetFingerprint(mol))
        ma = list(MACCSkeys.GenMACCSKeys(mol))
        return rd + mo + ma
    except Exception:
        return None

def featurize_batch(smiles_batch):
    return [featurize_single(smi) for smi in smiles_batch]
