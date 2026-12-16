"""Training sets: the rows the models of the page Predict are fitted on. A training set is described by a small spec,
and anyone (the page, a campaign, an agent tool) can ask for the training set of a spec and for models of it
(prediction.Service; modeling.predict.get with weights and the set's id).

    spec  {"use_own": bool, "own_factor": float}         (normalise with spec(); room for later keys, such as a
                                                           campaign id: they are kept, and ignored here)
    build(release, spec, samples=None, labels=None) -> TrainingSet
          the release rows of modeling.rows.load unchanged, followed by the usable own samples (a readable structure
          and a finite IE of at most 100; a sample without a base metal or medium is used, that input coded as the
          category "(none)", the code a query without it gets) in the same columns and
          dtypes, with y = IP (scale.ip_of: IE capped at 99.99 from above only, negative IE kept), paper_group
          "own:<batch>", the marker column own_sample, and row weights (1 for a release row, own_factor for an own row)
    set_id                                                 the release build id alone when no own row is used (then
                                                           nothing differs from a workbench without own samples:
                                                           same frame object, same model files, same predictions),
                                                           else "<build>-own-<10 hex digits>": a hash of what the fit
                                                           depends on (the own rows' inputs, values, bootstrap groups
                                                           and weights in a fixed order, and FORMAT). A batch's label and
                                                           the order of rows in the store do not enter it
    settings(), save_settings(use_own=None, own_factor=None)   the user's choice, kept in config.json under "training"
                                                           (default: use own samples, each counting 3 times)

own_factor: the weight of one own sample relative to one row of ExCorr 2.0 in every model's fit (LightGBM and the
forest as sample weights, kNN in its weighted means, the GP as noise variance / weight). 1 to 50; switching the own
samples off is the separate switch use_own (a factor 0 is refused). Own samples never enter ExCorr 2.0: the release
table is only read, and the combined frame lives in memory.
"""
import hashlib
import json
import math

import numpy as np
import pandas as pd

from . import config, scale

FORMAT = 1                     # of the own part of a training set (in the hash: a change here gives new ids)
DEFAULT_FACTOR = 3.0           # "slightly up-weighted": one own sample counts as three rows of ExCorr 2.0
FACTOR_MIN, FACTOR_MAX = 1.0, 50.0
DEFAULTS = {"use_own": True, "own_factor": DEFAULT_FACTOR}
RELEASE = {"use_own": False, "own_factor": DEFAULT_FACTOR}       # ExCorr 2.0 alone (e.g. for the bundle)
CONFIG_KEY = "training"
MARK = "own_sample"            # boolean column: the row is one of the user's samples
EXTRA = [MARK, "own_id", "own_batch", "own_label"]
# what a fit reads of a row (features.py: structure, conditions, categories, material; the bootstrap groups) and its
# value: the hash of an own training set is taken over these columns
INPUTS = ["isomeric_SMILES", "flat_SMILES", "active_metal", "log_conc_mM", "Temperatue_Celsius", "log_duration_h",
          "pH", "medium_conc_M", "medium_family", "Method", "BaseMaterial", "alloy_family", "Alloy",
          "material_composition", "material_designation", "substrate_as_reported", "conc_mM", "duration_h",
          "paper_group", "y"]


# ---------------------------------------------------------------------------------------------- the spec
def _shown(value, n: int = 30) -> str:
    """A value as echoed in a message: its repr, cut to n characters."""
    r = repr(value)
    return r if len(r) <= n else r[:n] + "…"


def check_factor(value) -> float:
    """own_factor as a float between FACTOR_MIN and FACTOR_MAX; ValueError with the reason in words."""
    if isinstance(value, bool):
        raise ValueError(f"The weight of your samples must be a number, not {_shown(value)}.")
    try:
        f = float(value)
    except OverflowError:
        raise ValueError(f"The weight of your samples must lie between {FACTOR_MIN:g} and {FACTOR_MAX:g}; "
                         f"{_shown(value)} was given.") from None
    except (TypeError, ValueError):
        raise ValueError(f"The weight of your samples must be a number, not {_shown(value)}.") from None
    if not math.isfinite(f):
        raise ValueError("The weight of your samples must be a finite number.")
    if f <= 0:
        raise ValueError("The weight of your samples must be at least 1; to train without them, switch off "
                         "\"use my samples\".")
    if not FACTOR_MIN <= f <= FACTOR_MAX:
        raise ValueError(f"The weight of your samples must lie between {FACTOR_MIN:g} and {FACTOR_MAX:g} "
                         f"(one sample counting as that many rows of ExCorr 2.0); {f:.12g} was given.")
    return f


def spec(obj=None, **over) -> dict:
    """A normalised spec: use_own (bool) and own_factor (checked) with the defaults filled in; other keys are kept."""
    out = dict(DEFAULTS)
    out.update(obj or {})
    out.update(over)
    out["use_own"] = bool(out["use_own"])
    out["own_factor"] = check_factor(out["own_factor"])
    return out


_LAST: dict = {}                # config folder -> the settings last read from it in this process


def _from(cfg) -> dict:
    raw = cfg.get(CONFIG_KEY) if isinstance(cfg, dict) else None
    raw = raw if isinstance(raw, dict) else {}
    out = dict(DEFAULTS)
    if isinstance(raw.get("use_own"), bool):
        out["use_own"] = raw["use_own"]
    try:
        out["own_factor"] = check_factor(raw.get("own_factor", DEFAULT_FACTOR))
    except ValueError:
        pass
    return out


def settings() -> dict:
    """The user's training-set settings from config.json (key "training"). The defaults only when the file is
    missing, damaged or holds no usable value; a file that cannot be read at the moment (being replaced, held by
    another program) gives the settings last read in this process instead (the defaults if none was). Never
    raises."""
    key = str(config.config_dir())
    try:
        out = _from(config.load(strict=True))
    except Exception:                                  # noqa: BLE001 - config.ConfigUnavailable, or anything else
        return dict(_LAST.get(key, DEFAULTS))
    _LAST[key] = dict(out)
    return out


def save_settings(use_own=None, own_factor=None) -> dict:
    """Change the settings (None: keep) as one load-modify-save step (config.update); the other keys of config.json
    stay as they are (a config.json that is not a JSON object holds no settings of the workbench and is replaced).
    Nothing is written when the file cannot be read now: config.ConfigUnavailable. Returns the new settings."""
    if use_own is not None and not isinstance(use_own, bool):
        raise ValueError("use_own must be true or false.")
    factor = check_factor(own_factor) if own_factor is not None else None
    res = {}

    def change(cfg):
        cur = _from(cfg)
        if use_own is not None:
            cur["use_own"] = use_own
        if factor is not None:
            cur["own_factor"] = factor
        cfg[CONFIG_KEY] = {"use_own": cur["use_own"], "own_factor": cur["own_factor"]}
        res.update(cur)
    config.update(change)
    _LAST[str(config.config_dir())] = dict(res)
    return res


# ---------------------------------------------------------------------------------------------- own rows
def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or (isinstance(v, str) and not v.strip())


IE_MAX = 100.0                 # an IE above 100 % is no inhibition efficiency: such a sample is not trained on


def _reasons(samples: pd.DataFrame) -> list[str]:
    """Per stored sample: why a model cannot learn from it ("" if it can)."""
    if samples is None or not len(samples):
        return []
    ok = samples["smiles_ok"].fillna(False).astype(bool).to_numpy() if "smiles_ok" in samples.columns else \
        np.ones(len(samples), bool)
    struct = samples["isomeric_SMILES"].astype(object).map(lambda v: not _blank(v)).to_numpy(bool)
    ie = pd.to_numeric(samples["IE"], errors="coerce").to_numpy(float)
    out = []
    for o, s, v in zip(ok, struct, ie):
        out.append("no readable structure" if not (o and s) else "no finite IE value" if not np.isfinite(v) else
                   "IE above 100 %" if v > IE_MAX else "")
    return out


def usable(samples: pd.DataFrame) -> np.ndarray:
    """Mask of the stored samples a model can learn from: a readable structure and a finite IE of at most 100."""
    return np.array([not r for r in _reasons(samples)], dtype=bool)


def skipped(samples: pd.DataFrame) -> list[dict]:
    """The stored samples a model cannot learn from, counted by reason: [{"reason", "rows"}] (empty if none)."""
    counts: dict = {}
    for r in _reasons(samples):
        if r:
            counts[r] = counts.get(r, 0) + 1
    return [{"reason": k, "rows": n} for k, n in counts.items()]


def _missing(dtype, n: int) -> pd.Series:
    """n missing values in a column of this dtype (False for a plain bool column, which has no missing value)."""
    if pd.api.types.is_bool_dtype(dtype) and not isinstance(dtype, pd.CategoricalDtype):
        try:
            return pd.Series([False] * n, dtype=dtype)
        except (TypeError, ValueError):
            pass
    try:
        return pd.Series([None] * n, dtype=dtype)
    except (TypeError, ValueError):
        return pd.Series([np.nan] * n)


def own_rows(samples: pd.DataFrame, release: pd.DataFrame, labels: dict | None = None,
             factor: float = DEFAULT_FACTOR) -> tuple[pd.DataFrame, np.ndarray]:
    """(rows, weights): the usable samples of the store (own.samples() format) as rows of the release frame's columns
    (categorical columns as plain text, "" as "(none)": build() combines the categories), sorted by batch and row
    number of the file, with the columns of EXTRA. Weights: `factor` per row, or the row's train_weight where the
    samples carry such a column (room for later stages; finite and > 0, else `factor`)."""
    from .modeling.paper import data as pdata
    s = samples[usable(samples)].copy()
    s["_row"] = pd.to_numeric(s["row"], errors="coerce").fillna(0) if "row" in s.columns else 0
    s = s.sort_values(["batch", "_row", "own_id"], kind="stable").reset_index(drop=True)
    n = len(s)
    labels = labels or {}
    out = {}
    for c in release.columns:
        dt = release[c].dtype
        if isinstance(dt, pd.CategoricalDtype):
            if c in s.columns:
                v = s[c].astype(object).map(lambda x: "(none)" if _blank(x) else str(x).strip())
                out[c] = v.astype(object)
            else:
                out[c] = pd.Series([np.nan] * n, dtype=object)
            continue
        if c in s.columns:
            col = s[c]
            try:
                out[c] = col.astype(dt) if not pd.api.types.is_float_dtype(dt) else \
                    pd.to_numeric(col, errors="coerce").astype(dt)
            except (TypeError, ValueError):
                out[c] = col
        else:
            out[c] = _missing(dt, n)
    f = pd.DataFrame(out, index=range(n))
    ie = pd.to_numeric(s["IE"], errors="coerce").to_numpy(float)
    batch = s["batch"].astype(str).to_numpy()
    struct = s["isomeric_SMILES"].astype(str).to_numpy()

    def put(col, values):
        if col in f.columns:
            dt = release[col].dtype
            ser = pd.Series(values, index=f.index)
            if isinstance(dt, pd.CategoricalDtype):
                f[col] = ser.astype(object)
            else:
                try:
                    f[col] = ser.astype(dt)
                except (TypeError, ValueError):
                    f[col] = ser
        else:
            f[col] = values
    put("IE", ie)
    put("y", scale.ip_of(ie))
    put("paper_group", np.array([f"own:{b}" for b in batch], dtype=object))
    put(pdata.FLAT, np.array([pdata.stereo_free(x) for x in struct], dtype=object))
    for col, src in (("log_conc_mM", "conc_mM"), ("log_conc_ppm", "conc_ppm"), ("log_duration_h", "duration_h")):
        if src in s.columns:
            x = pd.to_numeric(s[src], errors="coerce")
            put(col, np.log10(x.where(x > 0)).to_numpy(float))
    am = s["active_metal"].astype(str).to_numpy() if "active_metal" in s.columns else \
        np.array([pdata.metals_of(x) for x in struct], dtype=object)
    put("active_metal", np.array(["(none)" if _blank(a) else a for a in am], dtype=object))
    skel = s["inchikey_skeleton"].astype(str).to_numpy() if "inchikey_skeleton" in s.columns else np.full(n, "")
    put("compound", skel)
    # the paper of an own row is its batch (rankm.paper_key: no DOI -> References): never a paper of ExCorr 2.0
    put("DOI", np.full(n, "", dtype=object))
    put("References", np.array([f"own:{b}" for b in batch], dtype=object))
    put("source_block", np.full(n, "own", dtype=object))
    if "sample_id" in release.columns:
        put("sample_id", s["own_id"].astype(str).to_numpy())
    f[MARK] = True
    f["own_id"] = s["own_id"].astype(str).to_numpy()
    f["own_batch"] = batch
    f["own_label"] = np.array([str(labels.get(b) or b) for b in batch], dtype=object)
    w = np.full(n, float(factor))
    if "train_weight" in s.columns:
        tw = pd.to_numeric(s["train_weight"], errors="coerce").to_numpy(float)
        w = np.where(np.isfinite(tw) & (tw > 0), tw, w)
    return f, w


def _plain(v):
    """A cell as JSON-stable text for the hash."""
    if _blank(v):
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


def set_id(build: str, own: pd.DataFrame | None, weights=None) -> str:
    """The id of a training set: `build` alone without own rows, else build + "-own-" + 10 hex digits of the hash
    of the own rows' INPUTS (in their order) and weights."""
    if own is None or not len(own):
        return build
    cols = [c for c in INPUTS if c in own.columns]
    rows_ = [[_plain(v) for v in r] for r in own[cols].astype(object).itertuples(index=False, name=None)]
    w = [repr(float(x)) for x in (np.ones(len(own)) if weights is None else np.asarray(weights, float))]
    blob = json.dumps({"format": FORMAT, "build": build, "columns": cols, "rows": rows_, "weights": w},
                      sort_keys=True, ensure_ascii=True)
    return f"{build}-own-{hashlib.sha256(blob.encode()).hexdigest()[:10]}"


# ---------------------------------------------------------------------------------------------- the training set
class TrainingSet:
    """frame: the rows to fit on (the release frame itself when no own row is used); weights: None (every row 1)
    or one per row; id; own_rows: own samples in the frame; own_in_store: samples in the store; own_skipped: the
    stored samples left out, by reason (skipped()); spec. Filled by the prediction service: ref
    (uncertainty.Reference) and models (name -> fitted model)."""

    def __init__(self, frame, weights, id_, build, spec_, own_rows_=0, own_in_store=0, own_skipped=None):
        self.frame, self.weights, self.id, self.build = frame, weights, id_, build
        self.spec, self.own_rows, self.own_in_store = spec_, int(own_rows_), int(own_in_store)
        self.own_skipped = list(own_skipped or [])
        self.ref = None
        self.models: dict = {}

    @property
    def own_factor(self) -> float:
        return float(self.spec["own_factor"])

    def describe(self) -> str:
        """"ExCorr 2.0 and 6 of your samples (each counts 3 times)" or "ExCorr 2.0 only"."""
        if not self.own_rows:
            return "ExCorr 2.0 only"
        return (f"ExCorr 2.0 and {self.own_rows:,} of your samples "
                f"(each counts {self.own_factor:g} time{'s' if self.own_factor != 1 else ''})")

    def info(self) -> dict:
        return {"id": self.id, "build": self.build, "own_rows": self.own_rows,
                "own_factor": self.own_factor if self.own_rows else None, "use_own": bool(self.spec.get("use_own")),
                "rows": int(len(self.frame)), "label": self.describe()}


def build(release: pd.DataFrame, spec_=None, samples: pd.DataFrame | None = None,
          labels: dict | None = None) -> TrainingSet:
    """The training set of a spec on the release rows (modeling.rows.load). samples: the own samples (default: the
    store, own.samples(), when the spec uses them); labels: batch id -> label (default: own.batches()). A store
    that cannot be read raises (own.StoreUnavailable): never read as "no samples"."""
    sp = spec(spec_)
    b = release.attrs.get("build", "unknown")
    if not sp["use_own"]:
        return TrainingSet(release, None, b, b, sp, 0, 0 if samples is None else len(samples))
    from . import own as own_store
    if samples is None:
        samples = own_store.samples()
    if labels is None:
        labels = {x["id"]: x.get("label") or x["id"] for x in own_store.batches()} if len(samples) else {}
    mine, w = own_rows(samples, release, labels, sp["own_factor"])
    left_out = skipped(samples)
    if not len(mine):
        return TrainingSet(release, None, b, b, sp, 0, len(samples), left_out)
    rel = release.copy()
    for c in release.columns:                       # one category list per column: the release's, then new ones
        if not isinstance(release[c].dtype, pd.CategoricalDtype):
            continue
        cats = list(release[c].cat.categories)
        new = sorted(set(mine[c].dropna().astype(str)) - set(map(str, cats)))
        if new:
            rel[c] = release[c].cat.add_categories(new)
        mine[c] = pd.Categorical(mine[c], categories=list(rel[c].cat.categories))
    rel[MARK] = False
    for c in EXTRA[1:]:
        rel[c] = ""
    frame = pd.concat([rel, mine[list(rel.columns)]], ignore_index=True)
    weights = np.concatenate([np.ones(len(rel)), w])
    sid = set_id(b, mine, w)
    frame.attrs = dict(release.attrs)
    frame.attrs.update(training_set=sid, own_rows=int(len(mine)), own_factor=sp["own_factor"])
    return TrainingSet(frame, weights, sid, b, sp, len(mine), len(samples), left_out)


def store_signature():
    """What tells a change of the own samples cheaply: (modification time in ns, size) of the store file, or None."""
    from . import own as own_store
    try:
        st = own_store.samples_path().stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None
