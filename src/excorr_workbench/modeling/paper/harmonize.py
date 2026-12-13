"""Frozen copy of experiments/v2_harmonize.py of the ExCorr 2.0 release, the build code of the dataset (the build
f51ccae9a5cf was made with it): mol_info (molar mass of the whole formula), norm_unit and conc_convert (a printed
concentration to mM and ppm), medium_parse (a printed medium to its family and molarity).

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py), so that a user's "3.5 % NaCl" or
"200 ppm" is read exactly as the release's rows were; checked by tests/test_modeling_paper.py.

Left out: compound_identity, alloy_family and their helpers.
"""
import re
import unicodedata

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------- structures
INORG_C = [Chem.MolFromSmarts(s) for s in ("[CX2]#[NX1]", "[CX3](=O)([OX2,OX1-])[OX2,OX1-]")]


def mol_info(smiles):
    """canonical SMILES, InChIKey, skeleton key (first InChIKey block of the largest fragment), molar mass of the
    whole formula (counter-ions and hydrate water included), net charge, organic/inorganic. Empty for no SMILES."""
    out = {"canonical_SMILES": "", "inchikey": "", "inchikey_skeleton": "", "MW": None, "net_charge": None,
           "inhibitor_class": ""}
    m = Chem.MolFromSmiles(str(smiles)) if smiles else None
    if m is None:
        return out
    frags = Chem.GetMolFrags(m, asMols=True)
    top = max(frags, key=lambda x: (x.GetNumHeavyAtoms(), Descriptors.MolWt(x)))
    cs = {a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"}
    ok = {mt[0] for p in INORG_C for mt in m.GetSubstructMatches(p)}
    out.update(canonical_SMILES=Chem.MolToSmiles(m), inchikey=Chem.MolToInchiKey(m),
               inchikey_skeleton=Chem.MolToInchiKey(top).split("-")[0], MW=round(Descriptors.MolWt(m), 3),
               net_charge=sum(a.GetFormalCharge() for a in m.GetAtoms()),
               inhibitor_class="inorganic" if cs <= ok else "organic")
    return out


# ---------------------------------------------------------------- concentration
VOL = r"(?:/l|l-1|/dm3|dm-3|/liter|liter-1)"


UNIT_RULES = [  # (pattern on the normalised unit, target, factor, basis)
    (rf"^(m|mole?{VOL})$", "mM", 1000.0, "molar"),
    (rf"^(mm|mmol{VOL})$", "mM", 1.0, "molar"),
    (rf"^(um|umol{VOL})$", "mM", 0.001, "molar"),
    (r"^mmol/cm3$", "mM", 1000.0, "molar"),  # printed so (maco.200704101); literal conversion
    (rf"^(ppm|ppm\(mgl-1\)|mg{VOL}|mg/kg|mgkg-1)$", "ppm", 1.0, "mass"),
    (rf"^(g{VOL}|mg/ml|kg/m3)$", "ppm", 1000.0, "mass"),
    (r"^(%\(w/v\)|%w/v|%g/v|g/100ml)$", "ppm", 10000.0, "percent_wv"),
    (r"^(wt%|%w/w|mass%|%\(massfraction\)|%wt)$", "ppm", 10000.0, "percent_w_density1"),
    (r"^%$", "ppm", 10000.0, "percent_unstated_density1"),
]


def norm_unit(u):
    """Normalised unit key and a power-of-ten multiplier written into the unit ("x10^-4 M", "1e-4 M")."""
    u = unicodedata.normalize("NFKC", str(u or "")).replace("−", "-").replace("×", "x")
    u = u.replace("μ", "u").replace("µ", "u").replace("·", ".").replace("⋅", ".")
    mult = 1.0
    m = re.search(r"(?:x\s*)?10\s*\^?\s*(-\d+)", u) or re.search(r"1e(-\d+)", u)
    if m:
        mult = 10.0 ** int(m.group(1))
        u = u.replace(m.group(0), " ")
    u = re.sub(r"(^|\s)x(\s|$)", " ", u)
    return re.sub(r"[\s.^]", "", u.lower()), mult


def conc_convert(value, unit, mw):
    """(mM, ppm, basis) from a printed concentration. ppm means mg per litre of solution. basis says what was
    printed (molar, mass, percent_*) or why nothing was converted (unit_not_convertible, no_value)."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None, None, "no_value"
    key, mult = norm_unit(unit)
    for pat, target, fac, basis in UNIT_RULES:
        if re.match(pat, key):
            a = x * mult * fac
            if target == "mM":
                return a, (a * mw if mw else None), basis
            return ((a / mw) if mw else None), a, basis
    return None, None, "unit_not_convertible"


# ---------------------------------------------------------------- medium
MEDIA = [  # (family, pattern, molar mass, density slope per wt.%, equivalents per mole for "N")
    ("HCl", r"hcl(?!o)|hydrochloric|muriatic", 36.46, 0.0049, 1),
    ("H2SO4", r"h2so4|sulfuric|sulphuric", 98.08, 0.0068, 2),
    ("HNO3", r"hno3|nitric acid", 63.01, 0.0055, 1),
    ("H3PO4", r"h3po4|phosphoric", 98.00, 0.0055, 3),
    ("HClO4", r"hclo4|perchloric", 100.46, 0.0058, 1),
    ("NaOH", r"\bnaoh\b|sodium hydroxide", 40.00, 0.0110, 1),
    ("KOH", r"\bkoh\b|potassium hydroxide", 56.11, 0.0090, 1),
    ("NaCl", r"\bnacl\b|sodium chloride", 58.44, 0.0071, 1),
    ("Na2SO4", r"na2so4|sodium sulfate|sodium sulphate", 142.04, 0.0090, 2),
    ("acetic acid", r"ch3cooh|acetic acid|\bhac\b", 60.05, 0.0013, 1),
    ("sulfamic acid", r"sulfamic|sulphamic|nh2so3h|h3nso3", 97.09, 0.0050, 1),
    ("citric acid", r"citric", 192.12, 0.0040, 3),
    ("seawater", r"sea ?water|seawater", None, None, None),
    ("HF", r"(?<![a-z])hf(?![a-z])|hydrofluoric", 20.01, 0.0035, 1),
    ("ammonia", r"nh4oh|(?<![a-z])nh3(?![a-z0-9])|ammonia", None, None, 1),
    ("borate buffer", r"borate|h3bo3|na2b4o7", None, None, None),
    ("NH4Cl", r"nh4cl|ammonium chloride", 53.49, 0.0030, 1),
    ("KCl", r"\bkcl\b|potassium chloride", 74.55, 0.0064, 1),
    ("Na2CO3/NaHCO3", r"nahco3|na2co3|bicarbonate|carbonate", None, None, None),
    ("formic acid", r"hcooh|formic", 46.03, 0.0025, 1),
    ("oxalic acid", r"oxalic|h2c2o4", 90.03, 0.0045, 2),
    ("H2S/CO2 brine", r"\bco2\b|\bh2s\b|brine|produced water|formation water|oilfield", None, None, None),
    ("water", r"tap water|ground ?water|cooling water|distilled water|deionized|deionised|well water|river", None, None, None),
    ("concrete pore solution", r"pore solution|ca\(oh\)2|concrete|mortar", None, None, None),
    ("biodiesel/fuel", r"biodiesel|diesel|gasoline|ethanol fuel|fuel", None, None, None),
]


NUM = r"(\d+(?:[.,]\d+)?)"


def medium_parse(text):
    """(family, molarity, basis, mixed) of an electrolyte string as printed. The family is the first known
    component named in the string; molarity is that component's (from M, mol/L, N, or wt.% via an approximate
    density); mixed is True when a second family is named."""
    t = unicodedata.normalize("NFKC", str(text or "")).replace("−", "-")
    low = t.lower()
    hits = []
    for fam, pat, mw, slope, eq in MEDIA:
        m = re.search(pat, low)
        if m:
            hits.append((m.start(), fam, m, mw, slope, eq))
    if not hits:
        return ("other" if low.strip() else ""), None, "", False
    hits.sort(key=lambda h: h[0])
    _, fam, m, mw, slope, eq = hits[0]
    mixed = len({h[1] for h in hits}) > 1
    before = low[max(0, m.start() - 28):m.start()]
    after = low[m.end():m.end() + 28]
    mol, basis = None, ""
    # "1 M HCl", "1.0 mol/L HCl", "0.5 mol L^-1 H2SO4", "1 N HCl", "15% HCl", "3.5 wt.% NaCl"
    a = re.search(NUM + r"\s*(m|mol/l|mol\s*l\^?-?1|mol\s*dm\^?-?3|mol/dm3|mol\.l-1|molar)\s*(?:of\s*)?$", before)
    b = re.search(NUM + r"\s*(n|normal)\s*(?:of\s*)?$", before)
    c = re.search(NUM + r"\s*(?:wt\.?\s*%|%\s*\(?w/w\)?|mass\s*%|%\s*wt\.?|%|w/v\s*%|%\s*\(?w/v\)?)\s*(?:of\s*)?(?:aqueous\s*)?$", before)
    d = re.search(r"^\s*\(?\s*" + NUM + r"\s*(m|mol/l|mol\s*l\^?-?1|mol\s*dm\^?-?3)\b", after)
    if a:
        mol, basis = float(a.group(1).replace(",", ".")), "molar"
    elif b and eq:
        mol, basis = float(b.group(1).replace(",", ".")) / eq, "normal"
    elif c and mw:
        p = float(c.group(1).replace(",", "."))
        mol, basis = p * 10.0 * (1.0 + slope * p) / mw, "percent_approx"
    elif d:
        mol, basis = float(d.group(1).replace(",", ".")), "molar"
    return fam, (round(mol, 5) if mol is not None else None), basis, mixed
