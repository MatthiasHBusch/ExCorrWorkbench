"""Frozen copy of experiments/sar.py of the ExCorr 2.0 release (build f51ccae9a5cf):
the compact description of an inhibitor (13 numbers + 33 functional groups on the
stereo-free parent structure): GROUPS, NUMBERS, describe, table, features.

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.
"""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors

from .data import STRUCT, parent, stereo_free        # WORKBENCH: relative import

# name -> SMARTS. A group counts as present if the pattern matches at least once.
GROUPS = {
    "thiol / thione": "[$([SX2;H1]),$([SX1]=[#6]),$([SX1-])]",
    "thiourea / thioamide": "[#7][#6]=[SX1]",
    "thioether": "[#6][SX2;!a][#6]",
    "aromatic S (thiophene, thiazole)": "[s]",
    "imidazole ring": "n1cncc1",
    "triazole ring": "[$(n1nncc1),$(n1ncnc1)]",
    "tetrazole ring": "n1nnnc1",
    "pyrazole ring": "n1nccc1",
    "pyridine-type N (6-ring)": "[nX2;r6]",
    "quinoline": "c1ccc2ncccc2c1",
    "indole / benzazole (fused 5-ring N)": "c1ccc2n*[c,n]c2c1",
    "aromatic O (furan, oxazole)": "[o]",
    "primary amine": "[NX3;H2;!$(NC=[O,S,N]);!$(N[N,O,S])]",
    "sec. / tert. amine": "[NX3;H1,H0;!$(NC=[O,S,N]);!$(N[N,O,S]);!$(N=*)]([#6])",
    "quaternary N+": "[NX4+,nX3+]",
    "imine C=N (Schiff base)": "[CX3]=[NX2;!$(N[N,O])]",
    "N-N bond (hydrazide, hydrazone)": "[NX3,NX2;!a]-[NX3,NX2;!a]",
    "azo N=N": "[NX2;!a]=[NX2;!a]",
    "amide": "[CX3](=O)[NX3]",
    "carboxylic acid": "[CX3](=O)[OX2H1,OX1-]",
    "ester": "[CX3](=O)[OX2][#6]",
    "ketone / aldehyde": "[$([CX3H1](=O)[#6]),$([#6][CX3](=O)[#6])]",
    "alcohol OH": "[OX2H][CX4]",
    "phenol OH": "[OX2H,OX1-]c",
    "ether": "[#6;!$(C=O)][OX2;!a][#6;!$(C=O)]",
    "nitro": "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",
    "nitrile": "[CX2]#[NX1]",
    "halogen": "[F,Cl,Br,I;X1;!-]",
    "phosphonate / phosphate": "[PX4]=O",
    "sulfonyl (sulfonate, sulfonamide)": "[SX4](=O)=O",
    "alkyl chain >= 8 C": "[CX4;!R][CX4;!R][CX4;!R][CX4;!R][CX4;!R][CX4;!R][CX4;!R][CX4;!R]",
    "C=C (not aromatic)": "[CX3]=[CX3]",
    "benzene ring": "c1ccccc1",
}

_PAT = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}


NUMBERS = ["heavy atoms", "logP (Crippen)", "TPSA", "N atoms", "O atoms", "S atoms", "P atoms", "aromatic rings",
           "H-bond donors", "H-bond acceptors", "rotatable bonds", "formal charge", "fraction sp3 C"]


def describe(smiles):
    # the configuration is not an input of the compact model. The parent is rebuilt from its
    # stereo-free canonical SMILES, so that also the atom order (and with it the float sums of logP / TPSA, which
    # differed in the 15th digit for 13 structures) is the same for every configuration of a structure.
    m = Chem.MolFromSmiles(stereo_free(Chem.MolToSmiles(parent(smiles))))
    n = {s: 0 for s in "NOSP"}
    for a in m.GetAtoms():
        if a.GetSymbol() in n:
            n[a.GetSymbol()] += 1
    num = [m.GetNumHeavyAtoms(), Crippen.MolLogP(m), rdMolDescriptors.CalcTPSA(m), n["N"], n["O"], n["S"], n["P"],
           rdMolDescriptors.CalcNumAromaticRings(m), Lipinski.NumHDonors(m), Lipinski.NumHAcceptors(m),
           Descriptors.NumRotatableBonds(m), Chem.GetFormalCharge(m), rdMolDescriptors.CalcFractionCSP3(m)]
    return num + [float(m.HasSubstructMatch(p)) for p in _PAT.values()]


def table(smiles_list):
    """One row per SMILES: the NUMBERS, then one 0/1 column per group ("g: <name>")."""
    cols = NUMBERS + [f"g: {k}" for k in GROUPS]
    return pd.DataFrame([describe(s) for s in smiles_list], index=list(smiles_list), columns=cols, dtype=np.float32)


def features(d):
    """The table for the rows of d (index reset)."""
    t = table(sorted(d[STRUCT].unique()))
    return t.loc[d[STRUCT]].reset_index(drop=True)
