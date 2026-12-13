"""Feature frames of the models, built from rows as `rows.load()` returns them.

Kinds (each with a version string that a fitted model records, so a stored model says what it was fed):

    compact  the paper's compact model: the compact description of the parent (sar.py: 13 numbers + 33 groups),
             active_metal (the metal of a salt or complex), the conditions (log10 mM, temperature, log10 hours, pH,
             medium strength, medium family, method) and the material of the default variant base+comp (base metal +
             25 composition columns, log10 wt%). Same columns, order and values as the paper's
             s6_paper_variants.features(d, set()) (test_modeling_paper.py).
    fp       the same with the Morgan count fingerprint of the parent (radius 2, 1024 bits, as the paper's
             data.mol_features) instead of the compact description.
    cond     conditions + material only, no molecule (the paper's baseline "conditions only", lgbm_cond).

Structure features are computed once per SMILES. The compact table is kept on disk in the workbench's cache folder
(config.cache_dir()), keyed by its version and the RDKit version, because describing 4,500 structures
takes about 10 s; fingerprints take a second and are kept in memory only.
"""
import os
import pathlib
import threading
import time
import uuid

import numpy as np
import pandas as pd
import rdkit
from rdkit.Chem import rdFingerprintGenerator

from .. import config
from .paper import data as pdata
from .paper import sar as psar
from .vendored import guard

STRUCT = pdata.STRUCT
CAT = ["active_metal", "medium_family", "Method", "BaseMaterial"]     # categorical inputs (pandas category dtype)
COND = pdata.NUM_COND + pdata.CAT_COND
FP_BITS = pdata.N_FP                                                  # 1024, as the paper's mol_features
VERSIONS = {
    "compact": "compact/1: sar.py 13 numbers + 33 groups, active_metal, conditions (NUM_COND + CAT_COND), material base+comp",
    "fp": f"fp/1: Morgan counts r2 {FP_BITS} of the parent, active_metal, conditions, material base+comp",
    "cond": "cond/1: conditions (NUM_COND + CAT_COND), material base+comp",
}
_CONDITIONS = ("concentration, temperature, time, pH, medium strength, medium family, method, base metal and alloy "
               "composition")
USES = {   # what a model on these features reads, in words (for the uncertainty records)
    "compact": f"the compact description of the structure, the metal of a salt or complex, {_CONDITIONS}",
    "fp": f"the Morgan fingerprint of the structure, the metal of a salt or complex, {_CONDITIONS}",
    "cond": f"no structure: {_CONDITIONS} only",
}
SAR_COLUMNS = psar.NUMBERS + [f"g: {k}" for k in psar.GROUPS]


# ---------------------------------------------------------------------------------------------- structure tables
def cache_dir() -> pathlib.Path:
    return config.cache_dir()


def _sar_file() -> pathlib.Path:
    return cache_dir() / f"compact_v1_rdkit{rdkit.__version__}.parquet"


_SAR_MEM: dict[str, pd.DataFrame] = {}
_SAR_LOCK = threading.Lock()


def compact_table(smiles) -> pd.DataFrame:
    """The compact description (paper sar.table) of each SMILES, one row per SMILES in the given order. A SMILES
    RDKit cannot read gets a row of NaN (the paper's code would stop; the release has none).

    Threads of one process take turns (a lock), so a structure is described once. Before the table is written back,
    the file is read again and what another process added meanwhile is kept; the file is written under a name of its
    own and renamed. A file that cannot be read or replaced (another process at it, a full disk) is left as it is:
    the cache is only a cache, the result is the same."""
    smiles = [str(s) for s in smiles]
    f = _sar_file()
    with _SAR_LOCK:
        have = _SAR_MEM.get(str(f))
        if have is None:
            have = _read(f)
        todo = sorted(set(smiles) - (set(have.index) if have is not None else set()))
        if todo:
            rows = {}
            for s in todo:
                try:
                    rows[s] = psar.describe(s)
                except Exception:          # parent() is None for an unreadable SMILES; describe() then fails
                    rows[s] = [np.nan] * len(SAR_COLUMNS)
            new = pd.DataFrame.from_dict(rows, orient="index", columns=SAR_COLUMNS).astype(np.float32)
            disk = _read(f)                # what other processes wrote since
            parts = [t for t in (disk, have) if t is not None] + [new]
            have = pd.concat(parts)
            have = have[~have.index.duplicated(keep="last")]
            _write(f, have)
        _SAR_MEM[str(f)] = have
        return have.loc[smiles]


def _read(f: pathlib.Path) -> pd.DataFrame | None:
    if not f.exists():
        return None
    try:
        t = pd.read_parquet(f)
    except Exception:                      # half-replaced on another process's rename, or not a table: ignore it
        return None
    return t if list(t.columns) == SAR_COLUMNS else None


def _write(f: pathlib.Path, table: pd.DataFrame) -> None:
    """Write to a file of its own next to f (process, thread and a random part in the name), then rename: no other
    writer uses the same temporary file, and a reader never sees half a table."""
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f"{f.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        table.to_parquet(tmp)
        for attempt in range(5):           # Windows refuses the rename while another process reads the file
            try:
                os.replace(tmp, f)
                break
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
    except OSError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


_FP_MEM: dict[tuple, np.ndarray] = {}


def morgan(smiles, radius=2, n_bits=FP_BITS, counts=True) -> np.ndarray:
    """Morgan fingerprint of the parent structure (largest fragment, paper data.parent) per SMILES: counts as the
    paper's data.mol_features (radius 2, 1024), or bits (for Tanimoto similarity). Rows of zeros for a SMILES RDKit
    cannot read. Stereo marks do not enter (RDKit's default without chirality)."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles), n_bits), np.float32)
    for i, s in enumerate(smiles):
        key = (str(s), radius, n_bits, counts)
        v = _FP_MEM.get(key)
        if v is None:
            m = pdata.parent(str(s)) if s else None
            if m is None:
                v = np.zeros(n_bits, np.float32)
            else:
                v = (gen.GetCountFingerprintAsNumPy(m) if counts else gen.GetFingerprintAsNumPy(m)).astype(np.float32)
            _FP_MEM[key] = v
        out[i] = v
    return out


def structure_key(frame: pd.DataFrame) -> pd.Series:
    """Stereo-free SMILES per row (the paper's flat_SMILES): one key for a compound with and without configuration."""
    if pdata.FLAT in frame.columns:
        return frame[pdata.FLAT].astype(str)
    return frame[STRUCT].fillna("").astype(str).map(pdata.stereo_free)


def tanimoto(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tanimoto similarity of two sets of bit vectors (rows of 0/1 float arrays): |a & b| / |a | b|; 0 for two empty
    vectors."""
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0).astype(np.float32)


# ---------------------------------------------------------------------------------------------- feature frames
class Features:
    """Feature frame of one kind for rows of `rows.load()`. fit() remembers the categories of the categorical
    columns; transform() codes new rows with them (an unseen category becomes missing), so a model sees the same
    codes at prediction as in training. Rows from the paper's load() already carry the categories of all loaded
    rows, which keeps the training frame identical to the paper's."""

    def __init__(self, kind="compact"):
        if kind not in VERSIONS:
            raise ValueError(f"unknown feature kind {kind!r}; known: {', '.join(VERSIONS)}")
        self.kind = kind
        self.version = VERSIONS[kind]
        self.categories: dict[str, list] = {}

    def fit(self, X: pd.DataFrame) -> "Features":
        F = self._frame(X)
        self.categories = {c: list(F[c].cat.categories) for c in F.columns if isinstance(F[c].dtype, pd.CategoricalDtype)}
        self.columns = list(F.columns)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        F = self._frame(X)
        for c, cats in self.categories.items():
            if list(F[c].cat.categories) != cats:
                F[c] = F[c].cat.set_categories(cats)        # by value; a value not in cats becomes missing
        return F

    def _frame(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.reset_index(drop=True)
        parts = []
        if self.kind == "compact":
            parts.append(compact_table(d[STRUCT].astype(str)).reset_index(drop=True))
        elif self.kind == "fp":
            parts.append(pd.DataFrame(morgan(d[STRUCT].astype(str).tolist()), columns=[f"fp_{i}" for i in range(FP_BITS)]))
        if self.kind in ("compact", "fp"):
            parts.append(_categorical(d[["active_metal"]]))
        parts.append(pd.concat([d[pdata.NUM_COND], _categorical(d[pdata.CAT_COND])], axis=1))
        with guard("material inputs (the paper's data.material)"):
            parts.append(pdata.material(_categorical(d, ["BaseMaterial"])))
        return pd.concat(parts, axis=1)


def _categorical(d: pd.DataFrame, cols=None) -> pd.DataFrame:
    """d with the columns `cols` (default: all) as the paper's load() leaves them: "" -> "(none)", category dtype.
    Columns that are categorical already (rows of load()) stay as they are."""
    d = d.copy()                     # cheap: pandas copies on write
    for c in (list(d.columns) if cols is None else cols):
        if not isinstance(d[c].dtype, pd.CategoricalDtype):
            d[c] = d[c].fillna("").astype(str).replace("", "(none)").astype("category")
    return d


def onehot(F: pd.DataFrame, categories: dict) -> np.ndarray:
    """Numeric matrix of a feature frame with every categorical column one-hot coded on the given categories (for
    models without native categories). Missing numbers stay NaN."""
    blocks = []
    for c in F.columns:
        if c in categories:
            codes = pd.Categorical(F[c], categories=categories[c]).codes
            m = np.zeros((len(F), len(categories[c])), np.float32)
            ok = codes >= 0
            m[np.flatnonzero(ok), codes[ok]] = 1.0
            blocks.append(m)
        else:
            blocks.append(F[[c]].to_numpy(np.float32))
    return np.hstack(blocks) if blocks else np.zeros((len(F), 0), np.float32)


def onehot_names(F_columns, categories: dict) -> list[str]:
    out = []
    for c in F_columns:
        out += [f"{c}={v}" for v in categories[c]] if c in categories else [c]
    return out
