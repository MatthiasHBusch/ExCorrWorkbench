"""Predictions for use: query rows from what a user enters, and models fitted on every row of a build, saved once and
reloaded (a page fits once per build and model, not per request).

    build_queries(items, rows=None) -> (frame, messages)   one row per item, in the format the models and
                                                           uncertainty.assess take; messages: a list of strings per
                                                           row (problems, and notes on what was derived)
    fit(name, d, **settings) -> model                      a model fitted on every row of d (no row, no value filtered)
    save(model, path), load(path, build=None, key=None)    pickle with the build id, the model's info, the store key
                                                           and a format
    get(name, d, folder=None, **settings) -> (model, loaded)  the stored pickle of this build, settings and
                                                           versions, else the portable file, else fit and store both
                                                           (info["loaded_from"]: pickle / portable / fitted)
    save_portable(model, path), load_portable(path, d=None),   the LightGBM models (compact, lgbm_fp, cond) without
    read_portable(...) -> (model | None, reason),              pickle: gzip JSON with LightGBM's text models, for
    portable_file(name, build, settings=None, folder=None)     any library versions (pre-trained models shipped with
                                                               the data); <folder>/portable/<build>__<name>.lgbm.json.gz
    model_file(name, build, settings=None, folder=None)    where get stores it: the name holds the build, the model,
                                                           a hash of store_key (format, workbench, feature version,
                                                           Python and library versions, the modeling code) and one
                                                           of the settings
    FIT_SECONDS                                            fit time per model on all rows of the release (measured)

An item (dict; every field may be missing except the SMILES):
    smiles          the structure (salts and counter-ions as written; the models use the parent); one above the size
                    limit of chem.py (200 heavy atoms, 2,000 characters) is not read, with a message
    metal           base metal as a symbol or name ("Fe", "iron", "Mg"), or
    alloy           an alloy as printed ("AZ31B", "mild steel", "API 5L X65", "brass"): the base metal and alloy family
                    are looked up in the training rows (the same Alloy string), else in the alloy families, else in the
                    nominal grades and alloy classes of the paper's alloy.py, else from a leading element symbol or a
                    metal's name; the string itself goes
                    to the composition inputs as in the release (a nominal grade gives its nominal composition)
    medium          as printed ("1 M HCl", "3.5 wt.% NaCl", "0.5 M H2SO4"), read by the build's own parser
                    (medium_parse), or medium_family plus medium_conc_M (molarity)
    conc, conc_unit concentration and unit (mM, M, uM, ppm, mg/L, g/L, wt%, %; or one string "200 ppm"), converted
                    with the build's rules (conc_convert; mass units through the molar mass of the whole formula), or
                    conc_mM directly
    temperature_C, duration_h, pH, method
Unknown values give a message, never an exception; so do values no test can have (concentration 0, which is the
blank, or below; duration 0 or below; a pH outside -2 to 16; a temperature outside -50 to 400 deg C: these are
left empty, listed in the column inputs_not_used, and make the domain verdict at least borderline), a unit given twice
and differently ("200 ppm" with the unit "mM"; with "ppm" it is fine), and a pH
that a strong acid or base of the given strength cannot have or that lies outside the pH of the training rows on
that metal in that medium (ph_problems; the pH is kept).
"""
import gzip
import hashlib
import json
import logging
import os
import pathlib
import pickle
import re
import threading
import uuid

import numpy as np
import pandas as pd

from .. import chem, config
from . import features as feat
from . import models as models_mod
from .paper import alloy as palloy
from .paper import data as pdata
from .paper import harmonize

FORMAT = 2                     # 2: the store key in the file and its name (1: build and name only)
# fit seconds on every row of the release (build f51ccae9a5cf, 56,767 rows) with the default settings, measured on the
# development machine (16 logical CPUs; LightGBM uses 8 threads as in the paper, with 10 bootstrap members for the
# interval; the forest all CPUs); a slower machine takes longer. Stored file sizes (gzip): compact, cond, lgbm_fp about
# 14 MB, rf 139 MB, knn 1 MB, gp 1 MB (the local GP stores no Cholesky factor); loading takes under a second (the
# forest about 1 s).
FIT_SECONDS = {"compact": 38, "lgbm_fp": 93, "cond": 33, "rf": 25, "knn": 2, "gp": 6}
METAL_NAMES = {"iron": "Fe", "steel": "Fe", "copper": "Cu", "aluminium": "Al", "aluminum": "Al", "magnesium": "Mg",
               "zinc": "Zn", "nickel": "Ni", "titanium": "Ti", "tin": "Sn", "lead": "Pb", "silver": "Ag",
               "cobalt": "Co", "indium": "In", "vanadium": "V", "molybdenum": "Mo", "lithium": "Li"}
METHOD_NAMES = {"eis": "impedance", "electrochemical impedance spectroscopy": "impedance",
                "pdp": "potentiodynamic polarization", "tafel": "potentiodynamic polarization",
                "polarization": "potentiodynamic polarization", "polarisation": "potentiodynamic polarization",
                "wl": "weight loss", "mass loss": "weight loss", "gravimetric": "weight loss",
                "lpr": "linear polarization resistance", "hydrogen evolution": "H2 evolution",
                "gasometric": "H2 evolution", "h2": "H2 evolution", "efm": "electrochemical frequency modulation"}
# media whose pH follows from their strength: (acid or base, fewest and most H+ or OH- per formula unit)
STRONG = {"HCl": ("acid", 1, 1), "HNO3": ("acid", 1, 1), "HClO4": ("acid", 1, 1), "HBr": ("acid", 1, 1),
          "HI": ("acid", 1, 1), "H2SO4": ("acid", 1, 2), "NaOH": ("base", 1, 1), "KOH": ("base", 1, 1),
          "LiOH": ("base", 1, 1)}
PH_TOLERANCE = 1.0     # pH units a given pH may differ from that of a strong acid or base at its strength
PH_QUANTILES = (0.01, 0.99)
NUM_UNIT = re.compile(r"^\s*([-+]?\d+(?:[.,]\d+)?(?:[eE][-+]?\d+)?)\s*(.*?)\s*$")


# ================================================================================================ query rows
_VOCAB: dict = {}


def vocabulary(d: pd.DataFrame | None) -> dict | None:
    """What the training rows hold: metals, media, methods, alloy strings and families with their most common base
    metal (and family), and the pH values given per (metal, medium family). Cached per frame."""
    if d is None:
        return None
    key = (id(d), len(d), d.attrs.get("build"))
    if key in _VOCAB:
        return _VOCAB[key]
    s = lambda c: d[c].astype(str) if c in d.columns else pd.Series("", index=d.index)
    alloy = pd.DataFrame({"a": s("Alloy").str.lower().str.strip(), "m": s("BaseMaterial"), "f": s("alloy_family")})
    top = alloy[alloy.a != ""].value_counts().reset_index().drop_duplicates("a")      # most common (metal, family)
    fam = pd.DataFrame({"f": s("alloy_family"), "m": s("BaseMaterial")}).value_counts().reset_index().drop_duplicates("f")
    voc = {"metals": set(s("BaseMaterial")) - {"", "(none)", "other"},
           "media": {v.lower(): v for v in set(s("medium_family")) - {"", "(none)"}},
           "methods": {v.lower(): v for v in set(s("Method")) - {"", "(none)"}},
           "alloys": {r.a: {"m": r.m, "f": r.f} for r in top.itertuples()},
           "families": {r.f.lower(): (r.m, r.f) for r in fam.itertuples() if r.f not in ("", "(none)")},
           "ph": {}}
    if "pH" in d.columns:
        ph = pd.DataFrame({"m": s("BaseMaterial"), "f": s("medium_family"),
                           "p": pd.to_numeric(d["pH"], errors="coerce")}).dropna()
        voc["ph"] = {k: np.sort(g.p.to_numpy(float)) for k, g in ph.groupby(["m", "f"])}
    _VOCAB.clear()                    # one frame at a time is enough (one build)
    _VOCAB[key] = voc
    return voc


def _num(v):
    if v is None or (isinstance(v, float) and np.isnan(v)) or (isinstance(v, str) and not v.strip()):
        return None, None
    try:
        return float(str(v).replace(",", ".")), None
    except ValueError:
        return None, f"not a number: {v!r}"


def _same_unit(value: str, a: str, b: str, mw) -> bool:
    """Whether two printed units mean the same for this value (the build's conversion gives the same)."""
    if harmonize.norm_unit(a) == harmonize.norm_unit(b):
        return True
    ca, cb = harmonize.conc_convert(value, a, mw), harmonize.conc_convert(value, b, mw)
    return ca[2] not in ("unit_not_convertible", "no_value") and ca == cb


def _str(v) -> str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v).strip()


def strong_ph(medium_family: str, molar) -> tuple[float, float] | None:
    """(lowest, highest) pH a strong acid or base (STRONG) of this molarity gives, ignoring activity; None for other
    media, without a molarity, or below 1e-5 M (where the water's own ions count)."""
    kind = STRONG.get(medium_family)
    if kind is None or molar is None or not np.isfinite(molar) or molar < 1e-5:
        return None
    lo_n, hi_n = kind[1], kind[2]
    if kind[0] == "acid":
        return -np.log10(hi_n * molar), -np.log10(lo_n * molar)
    return 14 + np.log10(lo_n * molar), 14 + np.log10(hi_n * molar)


def ph_problems(ph, medium_family: str, molar, metal: str = "", voc=None) -> list[str]:
    """What is wrong with a given pH: a strong acid or base of the given strength cannot have it (strong_ph, more
    than PH_TOLERANCE off), or it lies outside the 1-99 % quantiles of the pH the training rows on this metal in this
    medium give (or none of them gives one: the models then never saw a pH there)."""
    if ph is None or not np.isfinite(ph):
        return []
    out = []
    exp = strong_ph(medium_family, molar)
    if exp is not None and not exp[0] - PH_TOLERANCE <= ph <= exp[1] + PH_TOLERANCE:
        about = f"{exp[0]:.1f}" if abs(exp[1] - exp[0]) < 0.05 else f"{exp[0]:.1f} to {exp[1]:.1f}"
        out.append(f"pH {ph:g} does not fit {molar:g} M {medium_family}: a strong {STRONG[medium_family][0]} of this "
                   f"strength has pH about {about}; check the pH or the medium (or leave the pH empty)")
    if voc is not None and metal and medium_family:
        have = voc.get("ph", {}).get((metal, medium_family))
        if have is None or not len(have):
            out.append(f"no training row on {metal} in {medium_family} gives a pH: the models never saw one there "
                       "(leave it empty unless it matters)")
        else:
            lo, hi = np.quantile(have, PH_QUANTILES)
            if not lo <= ph <= hi:
                out.append(f"pH {ph:g} lies outside the pH of the training rows on {metal} in {medium_family} "
                           f"(1-99 % quantiles {lo:.3g} to {hi:.3g}, {len(have)} rows give a pH)")
    return out


def _base_of_alloy(alloy: str, voc) -> tuple[str, str, str]:
    """(base metal, alloy family, how it was found) of an alloy as printed; '' where unknown."""
    a = alloy.lower().strip()
    if voc and a in voc["alloys"]:
        r = voc["alloys"][a]
        return r["m"], r["f"], "the same alloy string in the training rows"
    if voc and a in voc["families"]:
        m, f = voc["families"][a]
        return m, f, "an alloy family of the training rows"
    for pat, base, _ in palloy.NOMINAL_IN:
        if pat.search(alloy):
            return base, "", "a nominal grade of the paper's alloy.py"
    for name, base, pat, _, _ in palloy.CLASS_TYPICAL:
        if pat.search(alloy):
            return base, "", f"the alloy class '{name}' of the paper's alloy.py"
    m = re.match(r"^\s*(Fe|Cu|Al|Mg|Zn|Ni|Ti|Sn|Pb|Ag|Co|In|V|Mo|Li)(?![a-z])", alloy)
    if m:
        return m.group(1), "", "its leading element symbol"
    for name, sym in METAL_NAMES.items():
        if name in a:
            return sym, "", f"the word '{name}'"
    return "", "", ""


def _one(item: dict, voc) -> tuple[dict, list[str]]:
    msg = []
    unused = []                       # values given but not used (unreadable or impossible): they lower the verdict

    def drop(text):
        msg.append(text)
        unused.append(text)
    it = {k: v for k, v in item.items()}
    smiles = _str(it.get("smiles", it.get("SMILES", it.get(pdata.STRUCT, ""))))
    too_large = chem.size_problem(smiles)          # before RDKit canonicalises it (see chem.py)
    info = harmonize.mol_info(smiles) if smiles and not too_large else harmonize.mol_info("")
    iso = info["canonical_SMILES"]
    if not smiles:
        msg.append("no SMILES given")
    elif too_large:
        msg.append(too_large)
    elif not iso:
        msg.append(f"SMILES not readable: {smiles!r}")
    # the skeleton as the release's column: first InChIKey block of the largest fragment (build's mol_info)
    r = {"input_smiles": smiles, pdata.STRUCT: iso, "smiles_ok": bool(iso), "smiles_problem": too_large or "",
         pdata.FLAT: pdata.stereo_free(iso),
         "inchikey": info["inchikey"], "inchikey_skeleton": info["inchikey_skeleton"], "MW": info["MW"]}
    r["compound"] = r["inchikey_skeleton"]
    r["active_metal"] = pdata.metals_of(iso)
    # ---- metal and alloy
    metal, alloy, family = _str(it.get("metal", it.get("base_metal", it.get("BaseMaterial")))), \
        _str(it.get("alloy", it.get("Alloy"))), _str(it.get("alloy_family"))
    if metal:
        metal = METAL_NAMES.get(metal.lower(), metal)
        if len(metal) <= 2:                           # an element symbol: "fe" -> "Fe"
            metal = metal[:1].upper() + metal[1:].lower()
    if alloy:
        base, fam, how = _base_of_alloy(alloy, voc)
        if not metal and base:
            metal = base
            msg.append(f"note: base metal {base} taken from the alloy {alloy!r} ({how})")
        elif metal and base and base != metal:
            msg.append(f"the alloy {alloy!r} looks like {base} ({how}), but the base metal given is {metal}")
        elif not base and not metal:
            msg.append(f"alloy {alloy!r} not recognised; give the base metal")
        family = family or fam
    if not metal:
        msg.append("no base metal given")
    elif voc and metal not in voc["metals"]:
        msg.append(f"the data hold no rows on the base metal {metal!r}")
    if family and voc and family.lower() in voc["families"]:
        family = voc["families"][family.lower()][1]
    elif family and voc:
        msg.append(f"note: alloy family {family!r} is not in the training rows")
    r.update(BaseMaterial=metal, Alloy=alloy, alloy_family=family)
    # ---- medium
    medium, mfam = _str(it.get("medium", it.get("AggressiveComponent"))), _str(it.get("medium_family"))
    molar, err = _num(it.get("medium_conc_M"))
    if err:
        drop(f"medium_conc_M {err}")
    basis = "molar" if molar is not None else ""
    if medium:
        fam, mol, b, mixed = harmonize.medium_parse(medium)
        known = voc["media"].get(medium.lower()) if voc else None
        if known:                                     # a family name as such ("NaCl", "seawater")
            fam = known
        if not mfam:
            mfam = fam
            if fam == "other":
                msg.append(f"medium {medium!r} not recognised (read as 'other')")
        if molar is None and mol is not None:
            molar, basis = mol, b
            if b != "molar":
                msg.append(f"note: medium strength {mol:.4g} M from {medium!r} ({b})")
        if mixed:
            msg.append(f"note: {medium!r} names more than one electrolyte; the family is the first ({fam})")
    elif mfam and voc:
        mfam = voc["media"].get(mfam.lower(), mfam)
    if not mfam:
        msg.append("no medium given")
    elif voc and mfam.lower() not in voc["media"]:
        msg.append(f"the data hold no rows in the medium {mfam!r}")
    r.update(medium_family=mfam, AggressiveComponent=medium or (f"{molar:g} M {mfam}" if molar is not None else mfam),
             medium_conc_M=molar, medium_conc_basis=basis)
    # ---- concentration
    conc, unit = it.get("conc", it.get("concentration")), _str(it.get("conc_unit"))
    mM = ppm = None
    cbasis = ""
    if it.get("conc_mM") is not None and _str(it.get("conc_mM")):
        mM, err = _num(it.get("conc_mM"))
        cbasis = "molar"
        if err:
            drop(f"conc_mM {err}")
        conc, unit = it.get("conc_mM"), "mM"
    elif conc is not None and _str(conc):
        text = _str(conc)
        m = NUM_UNIT.match(text)
        clash = False
        if m and m.group(2):
            inner = m.group(2)
            if not unit:
                conc, unit = m.group(1), inner
            elif _same_unit(m.group(1), inner, unit, info["MW"]):          # "200 ppm" with the unit "ppm"
                conc = m.group(1)
            else:
                clash = True
                drop(f"the concentration {text!r} carries the unit {inner!r}, but the unit given is {unit!r}: "
                     "give the unit once")
                cbasis = "unit_conflict"
        if not clash:
            if not unit:
                unit = "mM"
                msg.append("note: concentration without a unit read as mM")
            mM, ppm, cbasis = harmonize.conc_convert(str(conc).replace(",", "."), unit, info["MW"])
            if cbasis == "unit_not_convertible":
                drop(f"unknown concentration unit {unit!r} (mM, M, uM, ppm, mg/L, g/L, wt%, %)")
            elif cbasis == "no_value":
                drop(f"concentration not a number: {conc!r}")
            elif mM is None and ppm is None:
                drop("a mass concentration needs a readable SMILES (molar mass) to give mM")
    x = mM if mM is not None else ppm
    if x is not None and x <= 0:
        drop("concentration 0 is the blank (no inhibitor): there is no inhibition to predict; give the "
             "concentration of the inhibitor" if x == 0 else f"concentration {_str(conc)} {unit}: below 0")
        mM = ppm = None
    r.update(conc_value=_str(conc), conc_unit=unit, conc_mM=mM, conc_ppm=ppm, conc_basis=cbasis)
    # ---- numbers and method
    for key, col, alts in (("temperature_C", "Temperatue_Celsius", ("temperature", "T", "Temperatue_Celsius")),
                           ("duration_h", "duration_h", ("time_h", "immersion_h")), ("pH", "pH", ())):
        v = next((it[k] for k in (key,) + alts if k in it and _str(it[k])), None)
        x, err = _num(v)
        if err:
            drop(f"{key} {err}")
        bad = None
        if x is not None and key == "duration_h" and x <= 0:
            bad = "duration 0 h: a test needs a time above 0 (leave it empty if unknown)" if x == 0 else \
                f"duration {x:g} h: below 0"
        elif x is not None and key == "temperature_C" and not -50 <= x <= 400:
            bad = f"temperature {x:g} deg C: not a temperature of a corrosion test in a liquid (give deg C)"
        elif x is not None and key == "pH" and not -2 <= x <= 16:
            bad = f"pH {x:g}: outside -2 to 16"
        if bad:
            drop(bad)
            x = None
        r[col] = x
    method = _str(it.get("method", it.get("Method")))
    if method:
        method = METHOD_NAMES.get(method.lower(), method)
        if voc:
            if method.lower() in voc["methods"]:
                method = voc["methods"][method.lower()]
            else:
                msg.append(f"the data hold no rows measured by {method!r}")
    r["Method"] = method
    msg += ph_problems(r["pH"], mfam, molar, metal, voc)
    for c in ("material_composition", "material_designation", "substrate_as_reported"):
        r[c] = _str(it.get(c))
    r["inputs_not_used"] = " | ".join(unused)          # the domain verdict names them (uncertainty._domain)
    r["conc_not_used"] = bool(cbasis == "unit_conflict" or (_str(conc) and mM is None and ppm is None))
    return r, msg


def build_queries(items, rows: pd.DataFrame | None = None) -> tuple[pd.DataFrame, list[list[str]]]:
    """Query rows in the frame format of rows.load() (the columns the models and uncertainty.assess read) and the
    messages per row. rows: the training rows, to look up alloys and to say which values the data do not hold."""
    if isinstance(items, dict):
        items = [items]
    if isinstance(items, pd.DataFrame):
        items = items.to_dict("records")
    voc = vocabulary(rows)
    recs, msgs = [], []
    for item in items:
        if isinstance(item, str):                     # a bare SMILES
            item = {"smiles": item}
        try:
            r, m = _one(dict(item), voc)
        except (Exception, SystemExit) as e:          # noqa: BLE001 - one bad row gives a message, never an exception
            r, _ = _one({}, voc)
            m = [f"this row could not be read ({type(e).__name__}: {e})"]
        recs.append(r)
        msgs.append(m)
    q = pd.DataFrame(recs)
    for c in ("conc_mM", "conc_ppm", "Temperatue_Celsius", "duration_h", "pH", "medium_conc_M", "MW"):
        q[c] = pd.to_numeric(q[c], errors="coerce")
    q["log_conc_mM"] = np.log10(q.conc_mM.where(q.conc_mM > 0))
    q["log_duration_h"] = np.log10(q.duration_h.where(q.duration_h > 0))
    q["paper_group"] = "query"
    if rows is not None:
        q.attrs["build"] = rows.attrs.get("build", "unknown")
    return q, msgs


# ================================================================================================ models for use
def fit(name: str, d: pd.DataFrame, **settings):
    """Model `name` (models.MODELS) fitted on every row of d: the model for use. No row and no value is left out."""
    return models_mod.make(name, **settings).fit(d, d["y"])


def models_dir() -> pathlib.Path:
    return config.cache_dir() / "models"


# the modeling files whose code a pickled model holds or whose output it was fitted on; an edit to one of them makes
# the stored models of every build stale (uncertainty, evaluate, compare and holdout do not enter a fitted model)
CODE_FILES = ("models.py", "features.py", "transfer.py", "rows.py", "paper/*.py")
_CODE: dict = {}


def code_hash() -> str:
    """SHA-256 (first 16 hex digits) of the source of CODE_FILES, read once per process."""
    if "h" not in _CODE:
        root = pathlib.Path(__file__).parent
        h = hashlib.sha256()
        for pat in CODE_FILES:
            for f in sorted(root.glob(pat)):
                h.update(f.relative_to(root).as_posix().encode() + b"\0" + f.read_bytes().replace(b"\r\n", b"\n"))
        _CODE["h"] = h.hexdigest()[:16]
    return _CODE["h"]


def store_key(name: str, feature_version: str | None = None) -> dict:
    """What a stored model of `name` depends on besides the build and its settings: the file format, the workbench
    version, the model's feature version, the Python and library versions (a pickle of another numpy, scikit-learn
    or LightGBM may not load, or load wrong) and the modeling code (code_hash). Part of the file name (model_file)
    and checked again when a file is read (load)."""
    import platform

    import lightgbm
    import rdkit
    import scipy
    import sklearn

    from .. import __version__
    fv = models_mod.make(name).feature_version if feature_version is None else feature_version
    return {"format": FORMAT, "workbench": __version__, "feature_version": fv,
            "python": ".".join(platform.python_version_tuple()[:2]), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "scikit-learn": sklearn.__version__, "lightgbm": lightgbm.__version__,
            "rdkit": rdkit.__version__, "code": code_hash()}


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:8]


def model_file(name: str, build: str, settings: dict | None = None, folder=None) -> pathlib.Path:
    """<folder>/<build>__<name>__v<hash of store_key(name)>[__<hash of the settings>].pkl.gz: a file of another
    workbench, library or code version has another name and is never read for this one (it stays on disk; the cache
    folder can be emptied at any time)."""
    tag = "__" + _hash(settings) if settings else ""
    return pathlib.Path(folder or models_dir()) / f"{build}__{name}__v{_hash(store_key(name))}{tag}.pkl.gz"


def _tmp_name(path: pathlib.Path) -> pathlib.Path:
    """A temporary file next to path that no other process or thread uses."""
    return path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")


def save(model, path) -> pathlib.Path:
    """Store a fitted model: a gzip-compressed pickle (level 1: a third of the size for the LightGBM models, a
    thirtieth for knn, in under a second; the forest takes 4 s) with its store_key, written to a file of its own next
    to the target and renamed, so a reader never sees half a file."""
    if model.info is None:
        raise ValueError("only a fitted model can be saved")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        with gzip.open(tmp, "wb", compresslevel=1) as f:
            pickle.dump({"format": FORMAT, "name": model.name, "build": model.info.get("build"), "info": model.info,
                         "key": store_key(model.name, getattr(model, "feature_version", "")), "model": model}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load(path, build: str | None = None, key: dict | None = None):
    """A stored model (gzip-compressed or plain pickle). ValueError for a file that is not a model file of this
    workbench, with `build` for a model of another build of the data, and with `key` (store_key) for one stored by
    another workbench, library or code version. Only load files this workbench wrote: a pickle runs code when read."""
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    with (gzip.open(path, "rb") if gz else open(path, "rb")) as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        raise ValueError(f"{path} is not a model file of this workbench (format {FORMAT})")
    if build is not None and obj["build"] != build:
        raise ValueError(f"{path} was fitted on build {obj['build']}, the data are build {build}")
    if key is not None and obj.get("key") != key:
        have = obj.get("key") or {}
        diff = [f"{k} {have.get(k)!r} -> {v!r}" for k, v in key.items() if have.get(k) != v]
        raise ValueError(f"{path} was stored by another version ({'; '.join(diff)})")
    if not isinstance(obj.get("model"), models_mod.Model) or obj["model"].info is None:
        raise ValueError(f"{path} holds no fitted model")
    return obj["model"]


def get(name: str, d: pd.DataFrame, folder=None, **settings):
    """(model, loaded): the model `name` with these settings for the build of d, from the first source that has a
    valid one:
      1. the pickle store (model_file): same build, settings and versions (store_key); fast, but only for the
         library versions that wrote it;
      2. the portable file (portable_file; LightGBM models compact, lgbm_fp and cond only): same build, settings,
         feature version and number of rows; any library versions (a shipped, pre-trained model);
      3. a fit on every row, stored as a pickle and, for the LightGBM models, as a portable file too (so a
         maintainer's cache holds the files to ship).
    A file that does not read is passed over (and overwritten after the fit). info["loaded_from"] says which source
    gave the model: "pickle", "portable" or "fitted"; info["refit_because"] why stored files were not used;
    info["not_stored"] why a new fit could not be stored (it is used all the same)."""
    build = d.attrs.get("build", "unknown")
    f = model_file(name, build, settings, folder)
    why = []
    if f.exists():
        try:
            m = load(f, build, key=store_key(name))
            m.info["loaded_from"] = "pickle"
            return m, True
        except Exception as e:                                 # noqa: BLE001 - any failure: the next source
            why.append(f"pickle: {type(e).__name__}: {e}")
    pf = portable_file(name, build, settings, folder) if name in PORTABLE_MODELS else None
    if pf is not None:
        m, reason = read_portable(pf, d, name=name, settings=settings)
        if m is not None:
            return m, True
        if pf.exists():
            why.append(f"portable: {reason}")
    m = fit(name, d, **settings)
    m.info["loaded_from"] = "fitted"
    if why:
        m.info["refit_because"] = "; ".join(why)
    for target, writer in ((f, save), (pf, save_portable)):
        if target is None:
            continue
        try:
            writer(m, target)
        except OSError as e:                                   # a full or read-only disk: use the model unstored
            m.info["not_stored"] = (m.info.get("not_stored", "") + f" {target.name}: {type(e).__name__}: {e}").strip()
    return m, False


# ================================================================================================ portable files
PORTABLE_FORMAT = "excorr-workbench/lgbm-portable"
PORTABLE_VERSION = 1
PORTABLE_MODELS = ("compact", "lgbm_fp", "cond")
_log = logging.getLogger(__name__)


def portable_file(name: str, build: str, settings: dict | None = None, folder=None) -> pathlib.Path:
    """<folder or models_dir()>/portable/<build>__<name>[__<hash of the settings>].lgbm.json.gz (the settings hash is
    the one of model_file; the default settings have none: f51ccae9a5cf__compact.lgbm.json.gz). No version in the
    name: a portable file is meant to outlive library versions; what it was made for is checked inside."""
    tag = "__" + _hash(settings) if settings else ""
    return pathlib.Path(folder or models_dir()) / "portable" / f"{build}__{name}{tag}.lgbm.json.gz"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, (np.ndarray, tuple, set)):
        return list(o)
    if isinstance(o, pathlib.Path):
        return str(o)
    raise TypeError(f"not JSON: {type(o).__name__}")


def _plain(obj):
    """obj as JSON gives it back (tuples as lists, numpy numbers as Python numbers), to compare settings."""
    return json.loads(json.dumps(obj, sort_keys=True, default=_json_default))


def _booster_text(m) -> str:
    booster = getattr(m, "booster_", m)                       # LGBMRegressor (fitted) or Booster (loaded)
    return booster.model_to_string(num_iteration=-1)


def _versions_now() -> dict:
    import platform

    import lightgbm

    from .. import __version__
    out = {"workbench": __version__, "python": platform.python_version(), "lightgbm": lightgbm.__version__,
           "numpy": np.__version__, "pandas": pd.__version__}
    for mod in ("sklearn", "rdkit", "scipy"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                                      # noqa: BLE001 - for information only
            pass
    return out


def save_portable(model, path) -> pathlib.Path:
    """Store a fitted LightGBM model (compact, lgbm_fp or cond; either interval) without pickle: gzip-compressed JSON
    with the format and its version, the model's name and settings, the build, the feature version, the feature
    pipeline's state (the categories and columns Features.fit learnt; structure features are computed from the
    SMILES when predicting, as always), the point booster and every bootstrap member as LightGBM's own text model
    (Booster.model_to_string), the interval state (residual quantiles per base metal, which interval is used) and
    info. The library versions are recorded for information only. Written to a file of its own and renamed."""
    if not isinstance(model, models_mod.LGBMModel) or model.info is None:
        raise ValueError("save_portable takes a fitted LGBMModel (compact, lgbm_fp, cond)")
    fe = model.feat_
    obj = {
        "format": PORTABLE_FORMAT, "format_version": PORTABLE_VERSION, "name": model.name,
        "settings": model._kw(), "build": model.info.get("build"), "rows": model.info.get("rows"),
        "feature_version": model.feature_version,
        "features": {"kind": fe.kind, "version": fe.version, "categories": fe.categories,
                     "columns": list(getattr(fe, "columns", []))},
        "feature_names": list(getattr(model, "feature_names_", [])),
        "interval": {"used": model.interval_used_,
                     "quantiles": None if model.qtab_ is None else {k: list(v) for k, v in model.qtab_.items()},
                     "out_of_bag": model.oob_},
        "booster": _booster_text(model.model_),
        "members": [_booster_text(m) for m in model.members_],
        "info": model.info,
        "written_with": _versions_now(),
    }
    data = json.dumps(obj, default=_json_default).encode("utf-8")
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_name(path)
    try:
        with gzip.open(tmp, "wb", compresslevel=6) as f:
            f.write(data)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def read_portable(path, d: pd.DataFrame | None = None, name: str | None = None,
                  settings: dict | None = None) -> tuple:
    """(model, "") from a portable file, or (None, reason). Never raises. Refused: no file; not a portable file or
    another format version; with `name`, another model; with `settings` (as for models.make(name, **settings)),
    other settings; another feature version than this code's; with d, another build or another number of rows, or
    feature columns this code no longer makes from d's rows; anything that does not read (a corrupt or cut file,
    a booster LightGBM cannot parse)."""
    path = pathlib.Path(path)
    try:
        if not path.is_file():
            return None, f"no file {path.name}"
        with gzip.open(path, "rb") as f:
            obj = json.loads(f.read().decode("utf-8"))
        if not isinstance(obj, dict) or obj.get("format") != PORTABLE_FORMAT:
            return None, "not a portable model file of this workbench"
        if obj.get("format_version") != PORTABLE_VERSION:
            return None, f"format version {obj.get('format_version')!r}, this workbench reads {PORTABLE_VERSION}"
        if obj.get("name") not in PORTABLE_MODELS or (name is not None and obj["name"] != name):
            return None, f"a model {obj.get('name')!r}, not {name!r}"
        kw = dict(obj["settings"])
        if settings is not None:
            want = _plain(models_mod.make(obj["name"], **settings)._kw())
            if _plain(kw) != want:
                diff = sorted(k for k in set(want) | set(kw) if _plain(kw.get(k)) != want.get(k))
                return None, f"other settings ({', '.join(diff)})"
        m = models_mod.LGBMModel(**kw)
        if obj.get("feature_version") != m.feature_version:
            return None, f"feature version {obj.get('feature_version')!r}, this code makes {m.feature_version!r}"
        if d is not None:
            build = d.attrs.get("build", "unknown")
            if obj.get("build") != build:
                return None, f"fitted on build {obj.get('build')}, the data are build {build}"
            if obj.get("rows") is not None and obj["rows"] != len(d):
                return None, f"fitted on {obj['rows']} rows, the data have {len(d)}"
        fe = feat.Features(obj["features"]["kind"])
        fe.categories = {k: list(v) for k, v in obj["features"]["categories"].items()}
        fe.columns = list(obj["features"]["columns"])
        m.feat_ = fe
        if d is not None and len(d):
            have = list(fe.transform(d.head(2)).columns)
            if have != fe.columns:
                return None, "the feature columns this code makes differ from the model's"
        import lightgbm as lgb
        m.model_ = lgb.Booster(model_str=obj["booster"])
        m.members_ = [lgb.Booster(model_str=t) for t in obj["members"]]
        iv = obj["interval"]
        m.interval_used_ = iv["used"]
        m.qtab_ = None if iv["quantiles"] is None else {k: (float(v[0]), float(v[1])) for k, v in iv["quantiles"].items()}
        m.oob_ = iv["out_of_bag"]
        m.feature_names_ = list(obj.get("feature_names") or fe.columns)
        m.info = {**obj["info"], "loaded_from": "portable", "portable_written_with": obj.get("written_with")}
        return m, ""
    except Exception as e:                                     # noqa: BLE001 - never raises: a reason instead
        return None, f"does not read ({type(e).__name__}: {e})"


def load_portable(path, d: pd.DataFrame | None = None, name: str | None = None, settings: dict | None = None):
    """The model of a portable file (read_portable), or None; the reason for None goes to the log (logging, this
    module's logger, level INFO)."""
    m, reason = read_portable(path, d, name=name, settings=settings)
    if m is None:
        _log.info("portable model %s not used: %s", pathlib.Path(path).name, reason)
    return m
