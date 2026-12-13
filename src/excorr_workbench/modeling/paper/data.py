"""Frozen copy of experiments/data.py of the ExCorr 2.0 release (build f51ccae9a5cf):
rows and target (load, ip_of, ie_of, default_rows, structure_columns, stereo_free, parent,
scaffolds, merge_groups, paper_groups, metals_of), the condition columns (NUM_COND, CAT_COND, PRINTED_COND)
and the material input (material, composition_inputs, MATERIAL_DEFAULT).

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: the folder guards (check_build, no_archive, unconverted, build_id, write_atomic), the environment
switches EXCORR2_DATA / EXCORR2_WORK / EXCORR2_MATERIAL, mol_features and design (the workbench builds its
feature frames in modeling/features.py; a test compares them with the paper's).
"""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

# The concentration enters in mM only. With ppm as well, log ppm - log mM is the log of the molar
# mass, so the molecule would reach even the arm "without the molecule". load() still
# computes log_conc_ppm for checks.
NUM_COND = ["log_conc_mM", "Temperatue_Celsius", "log_duration_h", "pH", "medium_conc_M"]

CAT_COND = ["medium_family", "Method"]

CAT_MAT = ["alloy_family", "BaseMaterial"]

# Material description: variants that can be compared (n_material.py).
# The models use MATERIAL_DEFAULT.
#   family            alloy_family + BaseMaterial
#   base              BaseMaterial only
#   base+comp         BaseMaterial + the composition as numbers (alloy.composition_inputs: printed, nominal by grade,
#                     typical of the class where the paper names only a class)
#   base+comp_stated  the same without the class-typical values (missing where the paper names only a class)
#   family+comp       alloy_family + BaseMaterial + the composition
#   none              no material input
#   base+comp_rounded BaseMaterial + the composition rounded to one significant digit (alloy.composition_inputs with
#                     round_sig=1): a printed analysis then looks less like the fingerprint of one paper
#   base+block        CONTROL: BaseMaterial + the source block (mined / ExCorr 1 / CORDATA ...) as a
#                     category. It measures what knowing the curation route alone is worth.
# The basis of a composition (printed / nominal / typical / none) is not an input. That removes the label, not the
# marker: the pattern of printed analyses, nominal values and gaps still tells the mined block from ExCorr 1 and
# CORDATA (AUROC 0.93 on held-out papers, against 0.72 for the base metal alone), and the blocks differ in
# mean IE. A comparison of the variants is therefore best made within one source block and against base+block.
MATERIALS = ("family", "base", "base+comp", "base+comp_stated", "base+comp_rounded", "family+comp", "none", "base+block")

# Missing composition values: alloy.py does not impute (an element the source does not give is NaN; older versions
# set a floor). The tree models take NaN as it is. The networks (gnn.Trainer) standardise each column with the
# training rows' mean and SD and set a missing value to 0 (= the training mean) plus one missing-indicator column per
# input column, fitted on the training rows of each fold; with the base metal one-hot beside it, the network can
# combine indicator and metal. TabPFN takes NaN natively. This holds for every network arm.
# Standard: base metal + composition as log10 wt% (base+comp). Another variant is run as a whole in a folder of its own: EXCORR2_MATERIAL=<variant> together with
# EXCORR2_WORK=<folder> (cache/ and results/ of that variant; without EXCORR2_WORK the variable is refused, so that
# the outputs of two variants cannot land in one folder). check_build() writes the variant into both folders and
# compares it.
MATERIAL_DEFAULT = "base+comp"

# Target: the inhibition power IP = -log10(1 - IE/100), IE capped
# from above only at IE_CAP (one constant), accelerators (IE < 0) kept as negative IP, no
# clipping at 0, and no clipping of predictions anywhere. load() sets d.y = IP and keeps d.IE raw. The target is
# written into cache/TARGET.txt and results/TARGET.txt (check_build): a folder computed with another target or cap
# refuses to be mixed.
IE_CAP = 99.99            # only 27 rows have IE = 100 exactly, none above

TARGET = f"ip_cap{IE_CAP:g}_neg"


def ip_of(ie):
    """IP of efficiencies in percent: IE capped at IE_CAP from above only (accelerators stay negative)."""
    ie = np.minimum(np.asarray(ie, float), IE_CAP)
    return -np.log10(1 - ie / 100)


def ie_of(ip):
    """Back-transform of an IP (prediction) to efficiency points, for extra columns only (never for a decision). Not
    clipped: an IP < 0 gives a negative efficiency."""
    return 100 * (1 - 10.0 ** (-np.asarray(ip, float)))


IP_CAP = float(ip_of(100.0))          # 4.0 for IE_CAP 99.99 (2.301 for 99.5)


def composition_inputs(d, class_typical=True, round_sig=None):
    """Numeric composition columns, aligned with d (index reset). alloy.composition_inputs when it exists,
    with its switch for the class-typical values (argument `typical`, or `class_typical`); else alloy.composition
    (printed or nominal by grade, no class-typical values, so both variants are the same).
    Non-numeric columns (the basis) are dropped."""
    import inspect

    from . import alloy        # WORKBENCH: relative import
    if hasattr(alloy, "composition_inputs"):
        f = alloy.composition_inputs
        par = inspect.signature(f).parameters
        kw = next((k for k in ("typical", "class_typical") if k in par), None)       # the switch (named typical)
        args = {kw: class_typical} if kw else {}
        if round_sig is not None:
            if "round_sig" not in par:
                raise SystemExit("material variant base+comp_rounded needs alloy.composition_inputs(..., round_sig=)")
            args["round_sig"] = round_sig
        c = f(d, **args)
    else:
        c = alloy.composition(d)
    c = c.reset_index(drop=True)
    keep = [k for k in c.columns if pd.api.types.is_numeric_dtype(c[k]) and not pd.api.types.is_bool_dtype(c[k])
            and k not in ("comp_basis", "basis")]
    return c[keep].astype(np.float32)


def material(d, variant=None):
    """Material input of one variant (MATERIALS) for the rows of d, index reset."""
    v = MATERIAL_DEFAULT if variant is None else variant
    assert v in MATERIALS, f"unknown material variant {v}"
    if v.startswith("family") and "alloy_family" not in d.columns:
        raise SystemExit(f"material variant {v} needs the column alloy_family, which this build does not have")
    parts = []
    if v == "base+block":
        return pd.concat([d[["BaseMaterial"]].reset_index(drop=True),
                          d.source_block.astype(str).astype("category").rename("block").reset_index(drop=True)], axis=1)
    if v.startswith("family"):
        parts.append(d[CAT_MAT].reset_index(drop=True))
    elif v.startswith("base"):
        parts.append(d[["BaseMaterial"]].reset_index(drop=True))
    if "+comp" in v:
        parts.append(composition_inputs(d, class_typical=not v.endswith("_stated"),
                                        round_sig=1 if v.endswith("_rounded") else None))
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=range(len(d)))


# The concentration as printed: log10 of the value in its own unit class, without the molar mass. molar:
# mM; mass: ppm (mg/L, g/L ... converted without the molar mass); percent: ppm of a percent (density 1, no molar mass).
# Rows without a value in their own class (no concentration, unit not convertible) get NaN and class "none".
PRINTED_COND = ["log_conc_printed", "conc_class"]

CONC_CLASS = {"molar": "molar", "mass": "mass", "percent_unstated_density1": "percent", "percent_w_density1": "percent",
              "percent_wv": "percent"}

N_FP = 1024

# metals that do not count as the active ion of a salt (alkali metals; ammonium is not a metal)
ALKALI = {"Li", "Na", "K", "Rb", "Cs", "Fr"}

NON_METALS = {"H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se", "Br", "Kr", "Te",
              "I", "Xe", "At", "Rn", "*"}


# Structure columns. The structure column of the release is `isomeric_SMILES`: RDKit's
# canonical SMILES with the configuration written in where it is known or assumed (E/Z, R/S); where it is not known
# the elements stay open, so one compound can occur with and without stereo marks. Older builds call the
# column `canonical_SMILES`; structure_columns() renames it, so the code reads one
# name. `flat_SMILES` = the same structure with every stereo mark removed (stereo_free): every GROUP KEY built from
# the structure string (Bemis-Murcko scaffolds, Butina clusters, the lookup of earlier collections in oldsets.py) uses
# it, so that the same compound with and without a configuration falls into one group. Feature caches stay keyed by
# isomeric_SMILES; the compact description (sar.py) removes the marks itself.
STRUCT = "isomeric_SMILES"

FLAT = "flat_SMILES"

_FLAT_CACHE = {}


def stereo_free(smiles):
    """RDKit canonical SMILES of `smiles` with every stereo element removed (chiral tags, E/Z of double bonds).
    "" for an empty value; a string RDKit cannot read is returned as it is (it then is its own key)."""
    if smiles is None or (isinstance(smiles, float) and np.isnan(smiles)):
        return ""
    s = str(smiles)
    if not s:
        return ""
    if s not in _FLAT_CACHE:
        m = Chem.MolFromSmiles(s)
        if m is None:
            _FLAT_CACHE[s] = s
        else:
            Chem.RemoveStereochemistry(m)
            _FLAT_CACHE[s] = Chem.MolToSmiles(m)
    return _FLAT_CACHE[s]


def structure_columns(d):
    """d with the structure column named STRUCT (a table that names it `canonical_SMILES` instead is accepted, the
    column is renamed) and the stereo-free FLAT column added. Returns d (changed in place where possible)."""
    if STRUCT not in d.columns:
        if "canonical_SMILES" not in d.columns:
            raise SystemExit(f"the table has neither {STRUCT} nor canonical_SMILES")
        d = d.rename(columns={"canonical_SMILES": STRUCT})
    u = {s: stereo_free(s) for s in pd.unique(d[STRUCT].fillna("").astype(str))}
    d[FLAT] = d[STRUCT].fillna("").astype(str).map(u)
    return d


def parent(smiles):
    """The largest fragment of a SMILES (counter-ions and water dropped), or None."""
    m = Chem.MolFromSmiles(smiles) if smiles else None
    if m is None:
        return None
    fr = Chem.GetMolFrags(m, asMols=True)
    return max(fr, key=lambda x: (x.GetNumHeavyAtoms(), Descriptors.MolWt(x)))


def scaffolds(smiles):
    """(Bemis-Murcko scaffold, generic scaffold) of the parent. A molecule without a ring is its own group
    ("acyclic:<SMILES>"): putting all acyclic compounds into one group would make that one fold a different task."""
    m = parent(smiles)
    if m is None:
        return "", ""
    core = MurckoScaffold.GetScaffoldForMol(m)
    if core.GetNumAtoms() == 0:
        s = "acyclic:" + Chem.MolToSmiles(m)
        return s, s
    # generic scaffold: every atom a carbon, every bond single. Written by hand, without sanitising: RDKit's
    # MakeScaffoldGeneric fails on hypervalent ring atoms (a sulfone S becomes a six-bonded C). The string is
    # only a group key.
    rw = Chem.RWMol(core)
    for a in rw.GetAtoms():
        a.SetAtomicNum(6)
        a.SetFormalCharge(0)
        a.SetIsAromatic(False)
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(True)
        a.SetIsotope(0)
        a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    for b in rw.GetBonds():
        b.SetBondType(Chem.BondType.SINGLE)
        b.SetIsAromatic(False)
        b.SetStereo(Chem.BondStereo.STEREONONE)
    return Chem.MolToSmiles(core), Chem.MolToSmiles(rw, canonical=True)


def merge_groups(groups, compounds):
    """Split group per row after merging the groups that share a compound (connected components over groups and
    compounds; compound = InChIKey skeleton). Tautomers (1H-/2H-benzotriazole, thiol/thione), stereo labels (an
    acyclic group is keyed by its SMILES) and protonation states give one compound several scaffolds; unmerged, the
    same compound could sit in the training and in the test fold of a scaffold split (without the merge:
    131 compounds, 10 % of the held-out rows). The key of a merged group is its member with the most rows (ties: the
    smallest string), so a group that is not merged keeps its own key."""
    g = pd.Series(np.asarray(groups, dtype=object)).fillna("").astype(str)
    c = pd.Series(np.asarray(compounds, dtype=object)).fillna("").astype(str)
    up = {}

    def find(x):
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for a, b in set(zip(g, c)):
        ra = find("s:" + a)
        if b:                                       # an empty compound key links nothing
            rb = find("c:" + b)
            if ra != rb:
                up[ra] = rb
    root = g.map(lambda s: find("s:" + s))
    n = g.value_counts()
    key = (pd.DataFrame({"root": root, "g": g}).drop_duplicates().assign(n=lambda t: t.g.map(n))
           .sort_values(["root", "n", "g"], ascending=[True, False, True]).drop_duplicates("root").set_index("root").g)
    return root.map(key).to_numpy()


def metals_of(smiles):
    """Metals of a structure other than the alkali metals, element symbols sorted and joined by ";" ("" for an
    organic compound or an alkali salt). Same rule as the build's column `active_metal`; used
    only when the table has no such column."""
    m = Chem.MolFromSmiles(smiles, sanitize=False) if smiles else None
    if m is None:
        return ""
    return ";".join(sorted({a.GetSymbol() for a in m.GetAtoms()} - NON_METALS - ALKALI))


def default_rows(d):
    """Mask of the rows of the experiments: the build's `default_filter`. Builds with `value_ok`
    define it as a valid value, in solution, on bare metal, no second additive. Older builds: the old default filter,
    in solution, on bare metal (the second-additive flag is then not applied)."""
    m = d.default_filter.astype(bool)
    if "value_ok" not in d.columns and "application" in d.columns:
        m &= (d.application == "in_solution") & (d.substrate_kind == "bare_metal")
    return m


def _round2(x):
    """True where x > 0 has at most two significant digits (100, 800, 0.5, 25): how a printed value looks."""
    x = np.asarray(x, float)
    with np.errstate(all="ignore"):
        e = np.floor(np.log10(np.where(x > 0, x, np.nan))) - 1
        r = np.round(x / 10.0 ** e) * 10.0 ** e
        return (x > 0) & (np.abs(r - x) <= 1e-6 * x)


def paper_groups(d_all, d):
    """Paper group per row of d: the paper key (rankm.paper_key), with papers linked by `repeats_values_of` (taken on
    the rows before the marked repeats are dropped) joined into one group. The build marks repeats row by row and not
    always completely (57 unmarked identical values remained between linked papers), so the paper
    hold-out puts such papers into one fold as a whole."""
    from . import rankm        # WORKBENCH: relative import
    key = rankm.paper_key(d).astype(str).to_numpy()
    if "repeats_values_of" not in d_all.columns:
        return key
    rv = d_all.repeats_values_of.fillna("").astype(str)
    m = rv != ""
    pk_all = rankm.paper_key(d_all[m]).astype(str).to_numpy()
    up = {}

    def find(x):
        up.setdefault(x, x)
        while up[x] != x:
            up[x] = up[up[x]]
            x = up[x]
        return x

    for a, b in set(zip(pk_all, rv[m].to_numpy())):
        ra, rb = find(a), find(b)
        if ra != rb:
            up[max(ra, rb)] = min(ra, rb)
    return np.array([find(k) if k in up else k for k in key], dtype=object)


def load(source, drop_flags=("retraction_noted",), keep_repeats=False, clip=None):
    """Rows of the default filter with the target `y` = IP (ip_of: IE capped at IE_CAP from above only, accelerators
    kept as negative IP) and the raw efficiency `IE` (percent, not capped, not clipped).
    The argument `clip` is refused.

    keep_repeats=False (default): rows the build marks as repeating the values of another, earlier paper
    (`repeats_values_of`, a duplicate publication or an unmarked quotation) are left out, and
    `paper_group` joins the linked papers, so the paper hold-out keeps them in one fold (paper_groups). Builds without
    the column keep every row and paper_group is the paper key.
    `compound` is the build's `compound_key` (the metal of a salt kept), else `inchikey_skeleton`.
    `active_metal`: the metals of the compound other than alkali metals ("" for organic compounds), from the build,
    else from the SMILES (metals_of). `log_conc_printed` / `conc_class`: the concentration as printed (PRINTED_COND)."""
    if clip is not None:
        raise SystemExit("data.load(clip=...) is not supported: the target is IP with accelerators kept, no clipping")
    # WORKBENCH: the table comes from `source` (a parquet path or the release table as a DataFrame) instead of the
    # paper's DATA; the guards no_archive() and check_build() are left out: they protect the folders cache/ and
    # results/ of the experiments, and nothing is written here. The caller records the build id (modeling.rows.load).
    d = pd.read_parquet(source) if not isinstance(source, pd.DataFrame) else source
    d = d[default_rows(d)].copy()
    d = structure_columns(d)           # isomeric_SMILES (renamed on older builds) and flat_SMILES
    for f in drop_flags:
        d = d[~d.scope_flags.str.contains(f)]
    d_all = d
    if not keep_repeats and "repeats_values_of" in d.columns:
        d = d[d.repeats_values_of.fillna("").astype(str) == ""].copy()
    d["paper_group"] = paper_groups(d_all, d)
    d["y"] = ip_of(d.IE.to_numpy(float))
    d["log_conc_mM"] = np.log10(d.conc_mM.where(d.conc_mM > 0))
    d["log_conc_ppm"] = np.log10(d.conc_ppm.where(d.conc_ppm > 0))
    d["log_duration_h"] = np.log10(d.duration_h.where(d.duration_h > 0))
    cls = d.conc_basis.map(CONC_CLASS).fillna("none")
    # Rows without a printed value (ExCorr 1, CORDATA) carry the class of the build's conc_basis, which is wrong for
    # some: a paper that printed 800 ppm stored as "molar" would put log ppm - log M into the printed arm (about
    # 720 rows). There the class follows the number that looks printed (at most two significant
    # digits) when only one of mM and ppm does; when both or neither do, conc_basis stands.
    noval = d.conc_value.fillna("").astype(str).str.strip() == "" if "conc_value" in d.columns else pd.Series(True, index=d.index)
    rm, rp = _round2(d.conc_mM), _round2(d.conc_ppm)
    flip_mass = (noval & (cls == "molar") & rp & ~rm).to_numpy()
    flip_molar = (noval & (cls == "mass") & rm & ~rp).to_numpy()
    cls = cls.mask(flip_mass, "mass").mask(flip_molar, "molar")
    d["conc_class_changed"] = flip_mass | flip_molar
    native = np.where(cls == "molar", d.conc_mM, np.where(cls == "none", np.nan, d.conc_ppm)).astype(float)
    d["log_conc_printed"] = np.log10(np.where(native > 0, native, np.nan))
    d["conc_class"] = cls.where(~np.isnan(d.log_conc_printed.to_numpy()), "none")
    # scaffolds of the stereo-free structure: a group key must not depend on the configuration
    sc = {s: scaffolds(s) for s in d[FLAT].unique()}
    d["compound"] = d.compound_key.where(d.compound_key.fillna("") != "", d.inchikey_skeleton) \
        if "compound_key" in d.columns else d.inchikey_skeleton
    if "active_metal" in d.columns:
        d["active_metal"] = d.active_metal.fillna("").astype(str)
    else:
        am = {s: metals_of(s) for s in d[STRUCT].unique()}
        d["active_metal"] = d[STRUCT].map(am)
    # scaffold / scaffold_generic: the split groups, merged over shared compounds (merge_groups); the scaffold of the
    # row's own (stereo-free) SMILES stays in scaffold_smiles / scaffold_generic_smiles
    d["scaffold_smiles"] = d[FLAT].map(lambda s: sc[s][0])
    d["scaffold_generic_smiles"] = d[FLAT].map(lambda s: sc[s][1])
    # merged over compound_key AND the InChIKey skeleton: a metal complex and its free ligand (same parent, other
    # Murcko string after deprotonation, other compound_key) form one group
    d["scaffold"] = merge_groups(merge_groups(d.scaffold_smiles, d.compound), d.inchikey_skeleton)
    d["scaffold_generic"] = merge_groups(merge_groups(d.scaffold_generic_smiles, d.compound), d.inchikey_skeleton)
    # compound_parent: a compound together with every compound of the same parent structure (a salt and its organic
    # form; their molecule inputs are identical). The compound split keeps compound_key; fm_run.py offers
    # --split compound_parent beside it.
    d["compound_parent"] = merge_groups(d.compound, d.inchikey_skeleton)
    # (the paper key of every experiment is rankm.paper_key)
    for c in [c for c in CAT_COND + CAT_MAT + ["conc_class"] if c in d.columns]:     # alloy_family may be absent
        d[c] = d[c].replace("", "(none)").astype("category")
    d["active_metal"] = d.active_metal.replace("", "(none)").astype("category")
    return d.reset_index(drop=True)
