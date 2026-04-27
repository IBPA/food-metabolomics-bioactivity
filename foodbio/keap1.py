"""Shared KEAP1 case-study constants."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


DEFAULT_KEAP1_SEQUENCE = (
    "MQPDPRPSGAGACCRFLPLQSQCPEGAGDAVMYASTECKAEVTPSQHGNRTFSYTLEDHTKQAFGIMNEL"
    "RLSQQLCDVTLQVKYQDAPAAQFMAHKVVLASSSPVFKAMFTNGLREQGMEVVSIEGIHPKVMERLIEFAY"
    "TASISMGEKCVLHVMNGAVMYQIDSVVRACSDFLVQQLDPSNAIGIANFAEQIGCVELHQRAREYIYMHFGE"
    "VAKQEEFFNLSHCQLVTLISRDDLNVRCESEVFHACINWVKYDCEQRRFYVQALLRAVRCHSLTPNFLQMQL"
    "QKCEILQSDSRCKDYLVKIFEELTLHKPTQVMPCRAPKVGRLIYTAGGYFRQSLSYLEAYNPSDGTWLRLAD"
    "LQVPRSGLAGCVVGGLLYAVGGRNNSPDGNTDSSALDCYNPMTNQWSPCAPMSVPRNRIGVGVIDGHIYAVG"
    "GSHGCIHHNSVERYEPERDEWHLVAPMLTRRIGVGVAVLNRLLYAVGGFDGTNRLNSAECYYPERNEWRMIT"
    "AMNTIRSGAGVCVLHNCIYAAGGYDGQDQLNSVERYDVETETWTFVAPMKHRRSALGITVHQGRIYVLGGYD"
    "GHTFLDSVECYDPDTDTWSEVTRMTSGRSGVGVAVTMEPCRKQIDQQNCTC"
)


DEFAULT_KEAP1_LIGANDS = [
    {
        "name": "pterostilbene_positive_control",
        "role": "positive_control",
        "smiles": "COc1cc(/C=C/c2ccc(O)cc2)cc(OC)c1",
    },
    {
        "name": "glucose_negative_control",
        "role": "negative_control",
        "smiles": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    },
    {
        "name": "PTF42551_C9H8O3_RI181",
        "role": "shortlisted_candidate",
        "smiles": "CC1=C(C2=C(C=C1)C(=O)CO2)O",
    },
]


def load_ligands(path: str | None) -> pd.DataFrame:
    if path:
        return pd.read_csv(path)
    return pd.DataFrame(DEFAULT_KEAP1_LIGANDS)


def load_protein_sequence(path: str | None) -> str:
    if not path:
        return DEFAULT_KEAP1_SEQUENCE
    return "".join(
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if not line.startswith(">")
    )
