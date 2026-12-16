"""How far a prediction for a new compound under given conditions can be trusted: a set of uncertainty metrics, each
with its value, its unit, one sentence on what it means and, where possible, how it compares with the training data.

    assess(queries, train, models=None, calibration=None) -> one record (dict, JSON-ready) per query row

Queries: SMILES plus conditions, as dicts (read by predict.build_queries: metal or alloy as printed, medium as printed
or family plus molarity, concentration with unit, temperature, time, pH, method; anything may be missing; its messages
go into the record), or a frame that build_queries made. Train: the rows the models were fitted on (rows.load);
every row counts, accelerators included.

Sections of a record:
  chemistry      nearest and top-k mean Tanimoto similarity to the training structures (Morgan bits, radius 2, 2048,
                 of the stereo-free parent, as knn, gp and the map), with the percentile among the training structures'
                 own nearest-neighbour similarities; whether the structure, its InChIKey or its InChIKey skeleton is in
                 the training data; the distance in the compact model's own description (13 numbers + 33 groups,
                 standardised), with its percentile
  conditions     how many training rows and papers have the base metal, alloy family, medium family, method and the
                 metal-medium pair; the standardised distance in log conc, temperature, log time and log medium strength
                 to the nearest training row on the same metal and medium (any compound), and to the nearest row of a
                 near compound (Tanimoto >= `near`) there; for each given number (and the pH) whether it lies inside
                 the 1-99 % quantiles of those rows; the largest joint similarity (structure x conditions, the form of
                 the GP's kernel) to any training row
  near compounds the measured values of the training structures with similarity >= `near` (default 0.5), at the
                 closest condition level they have (same metal and medium, else same metal, else any, as knn): mean,
                 similarity-weighted mean, SD, range, values, papers, and the analogues with their DOIs (the user's
                 own samples of a training set with own rows, training.py: own_values and their batches' labels
                 instead; an own batch counts as a paper); beside it the
                 typical repeat spread of one compound on one metal and medium. Says so when there is none.
  models         every given model's prediction and interval (IP and IE %), the LightGBM ensembles' member SD, the GP's
                 latent and noise SD, the forest's tree SD, and the disagreement between the models (SD and range)
  calibration    from the cross-validation by paper group (calibrate()): the median and 90 % quantile of the absolute
                 error of rows whose structure was as far from their training data as the query's is from the
                 training rows, and the model's skill at ordering compounds inside a cell at that distance (R2 inside
                 cells). On the release the error size is about the same at every distance, while the skill falls to
                 about 0 below similarity 0.4: read both.
  domain         inside / borderline / outside, with the rules (DOMAIN_RULES) and which ones applied
"""
import math

import numpy as np
import pandas as pd

from .. import scale
from . import features as feat
from . import predict
from .paper import data as pdata
from .paper import rankm

NEAR = 0.5            # Tanimoto from which a training structure counts as a near compound
FAR = 0.3             # below: outside the chemical domain
TOP_K = 5
N_BITS = 2048
MIN_ROWS, MIN_PAPERS = 50, 3          # support of a metal-medium pair to count as inside
SIM_EDGES = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)     # calibration bins: [0, .3), [.3, .4), ..., [.9, 1), [1]
COND = [("log_conc_mM", "log10 mM", "concentration"), ("Temperatue_Celsius", "deg C", "temperature"),
        ("log_duration_h", "log10 h", "duration"), ("log_medium_M", "log10 M", "medium strength")]
RANGE_Q = (0.01, 0.99)                # the range of the training rows a given number is checked against
DOMAIN_RULES = [
    f"chemistry inside: nearest training structure Tanimoto >= {NEAR}; borderline: {FAR} to {NEAR}; outside: < {FAR}",
    "conditions outside: base metal not given or not in the training rows, or no training row on this metal in this "
    "medium family",
    f"conditions borderline: medium or concentration not given, or a value given but not used (unreadable or "
    "impossible, such as a temperature above 400 deg C, a concentration of 0 or an unknown unit), or fewer than "
    f"{MIN_ROWS} rows or {MIN_PAPERS} papers on this metal in "
    "this medium, or a given concentration, temperature, duration, medium strength or pH outside the 1-99 % quantiles "
    "of those rows (the central 98 %; a pH also when none of those rows gives one), or a pH that a strong acid or base "
    "of the given strength cannot have, or a method no training row has",
    "verdict: the worse of chemistry and conditions",
    "inside means supported by data (similar structures measured on this metal in this medium under similar "
    "conditions), not accurate: in the cross-validation by paper even rows with a training structure of Tanimoto >= "
    "0.5 were ordered inside their cells with R2 of only 0.02 to 0.21, and the typical error was about the same at "
    "every distance (see the calibration section)",
]
INSIDE_MEANS = ("inside means supported by data, not accurate: even near the training structures the models order "
                "compounds within a cell only weakly (R2 inside cells 0.02 to 0.21 in the cross-validation)")
# ================================================================================================ query rows
def query_rows(queries, rows: pd.DataFrame | None = None) -> pd.DataFrame:
    """Query rows from user input: the frame of predict.build_queries (see there for the fields and units)."""
    return predict.build_queries(queries, rows)[0]


def _cond_matrix(d: pd.DataFrame) -> np.ndarray:
    med = pd.to_numeric(d["medium_conc_M"], errors="coerce")
    return np.column_stack([pd.to_numeric(d["log_conc_mM"], errors="coerce").to_numpy(float),
                            pd.to_numeric(d["Temperatue_Celsius"], errors="coerce").to_numpy(float),
                            pd.to_numeric(d["log_duration_h"], errors="coerce").to_numpy(float),
                            np.log10(med.where(med > 0)).to_numpy(float)])


def _txt(v) -> str:
    s = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()
    return "" if s in ("(none)", "nan") else s


# ================================================================================================ reference
class Reference:
    """What the metrics compare a query with, computed once per training set (a few seconds on the release)."""

    def __init__(self, train: pd.DataFrame):
        d = train.reset_index(drop=True)
        self.d, self.build = d, d.attrs.get("build", "unknown")
        key = feat.structure_key(d).to_numpy().astype(str)
        self.keys, self.inv = np.unique(key, return_inverse=True)
        self.fps = feat.morgan(list(self.keys), n_bits=N_BITS, counts=False)
        self.loo_nn = self._loo_nearest()
        # compact description (standardised) and its leave-one-out nearest distances
        C = feat.compact_table(list(self.keys)).to_numpy(float)
        self.c_mu, sd = np.nanmean(C, 0), np.nanstd(C, 0)
        self.c_sd = np.where(sd > 0, sd, 1.0)
        self.C = np.nan_to_num((C - self.c_mu) / self.c_sd)
        self.loo_cdist = self._loo_compact()
        # rows
        self.y = d["y"].to_numpy(float)
        self.metal = d["BaseMaterial"].astype(str).to_numpy()
        self.medium = d["medium_family"].astype(str).to_numpy()
        self.method = d["Method"].astype(str).to_numpy()
        self.family = d["alloy_family"].astype(str).to_numpy() if "alloy_family" in d.columns else np.full(len(d), "")
        self.paper = rankm.paper_key(d).astype(str).to_numpy()
        self.inchikey = d["inchikey"].astype(str).to_numpy() if "inchikey" in d.columns else np.full(len(d), "")
        self.skeleton = d["inchikey_skeleton"].astype(str).to_numpy()
        self.name = d["IUPAC"].astype(str).to_numpy() if "IUPAC" in d.columns else np.full(len(d), "")
        self.doi = d["DOI"].astype(str).to_numpy() if "DOI" in d.columns else np.full(len(d), "")
        # the user's own samples in a training set with own rows (training.py): no DOI, their batch's label instead
        self.own = (d["own_sample"].fillna(False).astype(bool).to_numpy() if "own_sample" in d.columns
                    else np.zeros(len(d), bool))
        self.own_label = (d["own_label"].astype(str).to_numpy() if "own_label" in d.columns
                          else np.full(len(d), "", dtype=object))
        self.source = np.array([f"your sample, {lab}" if o else (x or "no DOI")
                                for o, lab, x in zip(self.own, self.own_label, self.doi)], dtype=object)
        self.cond = _cond_matrix(d)
        self.ph = pd.to_numeric(d["pH"], errors="coerce").to_numpy(float) if "pH" in d.columns else np.full(len(d), np.nan)
        self.cond_sd = np.where(np.nanstd(self.cond, 0) > 0, np.nanstd(self.cond, 0), 1.0)
        # typical repeat spread: SD of the values of one structure on one metal and medium (groups with >= 2 values)
        g = pd.DataFrame({"s": self.inv, "m": self.metal, "f": self.medium, "y": self.y})
        sds = g.groupby(["s", "m", "f"]).y.agg(["std", "size"])
        sds = sds[sds["size"] >= 2].reset_index()
        self.repeat_sd = float(sds["std"].median()) if len(sds) else float("nan")
        self.repeat_sd_by = sds.groupby(["m", "f"])["std"].agg(["median", "size"])

    def _loo_nearest(self) -> np.ndarray:
        out = np.empty(len(self.keys), np.float32)
        for a in range(0, len(self.keys), 1000):
            S = feat.tanimoto(self.fps[a:a + 1000], self.fps)
            S[np.arange(S.shape[0]), np.arange(a, a + S.shape[0])] = -1
            out[a:a + 1000] = S.max(1)
        return out

    def _loo_compact(self) -> np.ndarray:
        out = np.empty(len(self.keys))
        n2 = (self.C ** 2).sum(1)
        for a in range(0, len(self.keys), 1000):
            D = n2[a:a + 1000, None] + n2[None, :] - 2 * self.C[a:a + 1000] @ self.C.T
            D[np.arange(D.shape[0]), np.arange(a, a + D.shape[0])] = np.inf
            out[a:a + 1000] = np.sqrt(np.maximum(D.min(1), 0))
        return out

    def support(self, mask) -> tuple[int, int]:
        return int(mask.sum()), int(len(np.unique(self.paper[mask])))


# ================================================================================================ calibration
class Calibration:
    """Absolute out-of-fold errors of a cross-validation by paper group, by the nearest similarity of a row's
    structure to the structures of its training folds."""

    def __init__(self, table: pd.DataFrame, model: str, scheme: str):
        self.table, self.model, self.scheme = table, model, scheme

    def lookup(self, sim: float) -> dict:
        return self.table.iloc[_bin(sim)].to_dict()


def _bin(sim) -> int | np.ndarray:
    """Bin of a similarity: 0 for [0, .3), ..., len(SIM_EDGES) - 1 for [.9, 1), len(SIM_EDGES) for 1."""
    s = np.asarray(sim, float)
    b = np.searchsorted(np.asarray(SIM_EDGES), s, side="right")
    b = np.where(s >= 1.0 - 1e-9, len(SIM_EDGES), np.minimum(b, len(SIM_EDGES) - 1))
    return int(b) if b.ndim == 0 else b


def nearest_in_training(d: pd.DataFrame, folds, rows=None) -> np.ndarray:
    """Per scored row: the Tanimoto similarity of its structure to the nearest structure among the training rows of
    its fold (rows of the other folds and of fold -1)."""
    folds = np.asarray(folds)
    rows = (folds >= 0) if rows is None else np.asarray(rows, bool) & (folds >= 0)
    key = feat.structure_key(d).to_numpy().astype(str)
    keys, inv = np.unique(key, return_inverse=True)
    fps = feat.morgan(list(keys), n_bits=N_BITS, counts=False)
    out = np.full(len(d), np.nan)
    for j in np.unique(folds[rows]):
        te = rows & (folds == j)
        tr_s, te_s = np.unique(inv[folds != j]), np.unique(inv[te])
        best = np.zeros(len(te_s), np.float32)
        for a in range(0, len(te_s), 1000):
            best[a:a + 1000] = feat.tanimoto(fps[te_s[a:a + 1000]], fps[tr_s]).max(1)
        out[te] = pd.Series(best, index=te_s).reindex(inv[te]).to_numpy()
    return out


def calibrate(d: pd.DataFrame, pred, folds, rows=None, lo=None, hi=None, model="model", scheme="kfold") -> Calibration:
    """Calibration table from out-of-fold predictions (evaluate.cross_validate): per similarity bin the rows, the
    median, mean and 90 % quantile of |y - pred| (IP), with lo / hi the share inside the interval, and the model's
    skill at ordering compounds there: R2 inside cells (cells of >= 2 compounds, cell means of all scored rows
    taken off truth and prediction; sse_c / sst_c are its sums, so bins can be pooled).

    On the release (build f51ccae9a5cf, compact model, 5-fold CV by paper) the size of the error hardly depends on
    the distance (median |error| 0.23 to 0.28 IP in every bin but [0.9, 1), which has 0.35 on 135 rows), but the
    skill does: R2 inside cells about 0 below similarity 0.4 (-0.05 and -0.01), 0.02 to 0.21 in the bins above 0.5. Far from the training structures a prediction is not less precise in its level; it just no
    longer knows which compound is better."""
    from .paper import rankm as _rankm
    folds = np.asarray(folds)
    pred = np.asarray(pred, float)
    rows = np.isfinite(pred) & (folds >= 0) if rows is None else np.asarray(rows, bool) & np.isfinite(pred)
    nn = nearest_in_training(d, folds, rows)
    y = d["y"].to_numpy(float)
    err = np.abs(y - pred)
    b = np.full(len(d), -1)
    b[rows] = _bin(nn[rows])
    # molecule effect inside cells: cell means of the scored rows taken off both sides
    cell = np.asarray(_rankm.cell_key(d))
    t = pd.DataFrame({"cell": cell, "c": d["compound"].astype(str).to_numpy(), "y": y, "p": pred})[rows & (cell >= 0)]
    t = t[t.groupby("cell").c.transform("nunique") >= 2]
    sse_c, sst_c = np.zeros(len(d)), np.zeros(len(d))
    yc = t.y - t.groupby("cell").y.transform("mean")
    pc = t.p - t.groupby("cell").p.transform("mean")
    sse_c[t.index], sst_c[t.index] = (yc - pc) ** 2, yc ** 2
    in_cell = np.zeros(len(d), bool)
    in_cell[t.index] = True
    lows = (0.0,) + SIM_EDGES[:-1] + (1.0,)
    highs = SIM_EDGES + (1.0,)
    recs = []
    for i in range(len(SIM_EDGES) + 1):
        m = b == i
        e = err[m]
        r = {"bin": "1 (structure measured in other papers)" if i == len(SIM_EDGES) else f"[{lows[i]:.1f}, {highs[i]:.1f})",
             "sim_lo": lows[i], "sim_hi": highs[i], "rows": int(m.sum()),
             "median_abs_error": float(np.median(e)) if len(e) else np.nan,
             "mean_abs_error": float(e.mean()) if len(e) else np.nan,
             "q90_abs_error": float(np.quantile(e, 0.9)) if len(e) else np.nan}
        if lo is not None and hi is not None and len(e):
            yy = y[m]
            r["cover"] = float(((yy >= np.asarray(lo)[m]) & (yy <= np.asarray(hi)[m])).mean())
        r["rows_in_cells"] = int((m & in_cell).sum())
        r["sse_c"], r["sst_c"] = float(sse_c[m].sum()), float(sst_c[m].sum())
        r["r2c"] = 1 - r["sse_c"] / r["sst_c"] if r["sst_c"] > 0 else np.nan
        recs.append(r)
    return Calibration(pd.DataFrame(recs), model, scheme)


def pooled_r2c(table: pd.DataFrame, lo: float, hi: float) -> float:
    """R2 inside cells of the calibration bins with sim_lo >= lo and sim_hi <= hi, pooled."""
    t = table[(table.sim_lo >= lo) & (table.sim_hi <= hi)]
    return float(1 - t.sse_c.sum() / t.sst_c.sum()) if t.sst_c.sum() > 0 else float("nan")


# ================================================================================================ metrics
def metric(name, value, unit, meaning, context=None) -> dict:
    v = value
    if isinstance(v, (np.floating, float)):
        v = None if not np.isfinite(v) else round(float(v), 4)
    elif isinstance(v, (np.integer,)):
        v = int(v)
    elif isinstance(v, np.bool_):
        v = bool(v)
    return {"name": name, "value": v, "unit": unit, "meaning": meaning, "context": context}


def _pct(x, ref) -> float:
    return float((np.asarray(ref) <= x).mean() * 100)


def _ie(ip) -> float:
    return float(scale.ie_of(ip)) if ip is not None and np.isfinite(ip) else float("nan")


def assess(queries, train: pd.DataFrame | None = None, models: dict | None = None,
           calibration: Calibration | None = None, reference: Reference | None = None, near: float = NEAR,
           k: int = TOP_K) -> list[dict]:
    """One record per query row (see the module docstring). models: {name: fitted model}; calibration: from
    calibrate(); reference: a Reference of the training rows (built from `train` if not given)."""
    ref = reference or Reference(train)
    if isinstance(queries, pd.DataFrame) and "smiles_ok" in queries.columns:       # built by predict.build_queries
        Q, msgs = queries.reset_index(drop=True), [[] for _ in range(len(queries))]
    else:
        Q, msgs = predict.build_queries(queries, ref.d)
    models = models or {}
    preds = _model_parts(models, Q)
    recs = []
    for i in range(len(Q)):
        q = Q.iloc[i]
        rec = {"query": _query_dict(q), "build": ref.build, "messages": msgs[i], "sections": {}}
        if not q.smiles_ok:
            why = q.get("smiles_problem") or "the SMILES cannot be read"     # e.g. above the size limit (chem.py)
            rec["error"] = why
            rec["domain"] = {"verdict": "outside", "reasons": [why], "rules": DOMAIN_RULES}
            recs.append(rec)
            continue
        sims = feat.tanimoto(feat.morgan([q[pdata.FLAT]], n_bits=N_BITS, counts=False), ref.fps)[0].astype(float)
        chem, nn = _chemistry(q, ref, sims, k)
        cond, cinfo = _conditions(q, ref, sims, models.get("gp"))
        nearm, analogues = _near(q, ref, sims, near)
        mods = _models_section(preds, i)
        cal = _calibration_section(calibration, nn)
        rec["sections"] = {"chemistry": chem, "conditions": cond, "near_compounds": nearm, "models": mods,
                           "calibration": cal}
        rec["analogues"] = analogues
        rec["domain"] = _domain(q, nn, cinfo)
        recs.append(rec)
    return recs


def _query_dict(q) -> dict:
    keys = ["input_smiles", pdata.STRUCT, "BaseMaterial", "Alloy", "alloy_family", "medium_family", "medium_conc_M",
            "conc_mM", "Temperatue_Celsius", "duration_h", "Method", "pH"]
    out = {}
    for c in keys:
        v = q.get(c)
        out[c] = None if v is None or (isinstance(v, float) and math.isnan(v)) or v == "" else (
            float(v) if isinstance(v, (float, np.floating)) else str(v))
    return out


def _chemistry(q, ref: Reference, sims, k):
    out = []
    j = int(np.argmax(sims))
    nn = float(sims[j])
    rows_j = ref.inv == j
    near_name = next((n for n in ref.name[rows_j] if n and n != "nan"), "")
    mine = rows_j & ref.own
    own_note = ""
    if mine.any():                             # measured by the user (training set with own samples)
        labs = ", ".join(str(x) for x in pd.unique(ref.own_label[mine])[:3])
        own_note = (f"; your sample{'s' if mine.sum() > 1 else ''} ({labs})" if mine.all() else
                    f"; measured in ExCorr 2.0 and in your samples ({labs})")
    out.append(metric("nearest_similarity", nn, "Tanimoto (0-1)",
                      "similarity of the structure to the most similar training structure (Morgan bits r2 2048, "
                      "stereo-free parent); 1 = the same structure is in the training data",
                      f"{_pct(nn, ref.loo_nn):.0f} % of the training structures have a nearest other training "
                      f"structure at most this similar; nearest: {ref.keys[j]}" + (f" ({near_name})" if near_name else "")
                      + own_note))
    top = np.sort(sims)[::-1][:k]
    out.append(metric(f"top{k}_mean_similarity", float(top.mean()), "Tanimoto (0-1)",
                      f"mean similarity to the {k} most similar training structures: whether there is a neighbourhood "
                      "or a single close structure",
                      f"training structures: median {np.median(ref.loo_nn):.2f} for their single nearest neighbour"))
    out.append(metric("structure_in_training", bool(nn >= 1.0 - 1e-9 and q[pdata.FLAT] in set(ref.keys)), "yes / no",
                      "the same stereo-free structure was measured in the training rows",
                      f"{int(rows_j.sum())} rows of the nearest structure" if nn >= 1 - 1e-9 else None))
    ik, sk = q["inchikey"], q["inchikey_skeleton"]
    out.append(metric("inchikey_in_training", bool(ik and (ref.inchikey == ik).any()), "yes / no",
                      "the same InChIKey (structure with configuration and charge state) is in the training rows",
                      f"{int((ref.inchikey == ik).sum())} rows" if ik else None))
    out.append(metric("skeleton_in_training", bool(sk and (ref.skeleton == sk).any()), "yes / no",
                      "the same first InChIKey block (connectivity; salts and stereo forms of one compound) is in the "
                      "training rows", f"{int((ref.skeleton == sk).sum())} rows" if sk else None))
    c = feat.compact_table([q[pdata.STRUCT]]).to_numpy(float)[0]
    if np.isfinite(c).all():
        z = (c - ref.c_mu) / ref.c_sd
        dist = float(np.sqrt(((ref.C - z) ** 2).sum(1)).min())
        out.append(metric("compact_distance", dist, "standardised units (46 inputs)",
                          "distance in the compact model's own description (13 numbers + 33 groups, each scaled to "
                          "SD 1) to the nearest training structure: how new the molecule looks to the compact model",
                          f"larger than for {_pct(dist, ref.loo_cdist) if dist > 0 else 0:.0f} % of the training "
                          "structures (their nearest other training structure)"))
    return out, nn


def _own_part(ref: Reference, mask) -> str:
    """"; 3 of them from your samples (each import counts as one paper)" where the user's own samples are among the
    rows of mask (a training set with own rows, training.py); "" otherwise."""
    k = int((mask & ref.own).sum())
    if not k:
        return ""
    return f"; {k} of them from your samples (each import counts as one paper)"


def _conditions(q, ref: Reference, sims, gp):
    out, info = [], {"reasons": []}
    metal, medium = _txt(q["BaseMaterial"]), _txt(q["medium_family"])
    family, method = _txt(q.get("alloy_family")), _txt(q["Method"])
    m_metal = ref.metal == metal
    for label, val, mask in (("base metal", metal, m_metal), ("alloy family", family, ref.family == family),
                             ("medium family", medium, ref.medium == medium), ("method", method, ref.method == method)):
        if not val:
            out.append(metric(f"rows_{label.replace(' ', '_')}", None, "rows", f"training rows with this {label}",
                              f"{label} not given"))
            continue
        n, p = ref.support(mask)
        out.append(metric(f"rows_{label.replace(' ', '_')}", n, "rows", f"training rows with this {label} ({val})",
                          f"from {p} papers" + _own_part(ref, mask)))
    pair = m_metal & (ref.medium == medium) if medium else m_metal
    n_pair, p_pair = ref.support(pair)
    info.update(metal=metal, medium=medium, method=method, n_metal=int(m_metal.sum()), n_pair=n_pair, p_pair=p_pair,
                method_known=bool(method) and bool((ref.method == method).any()),
                own_pair=int((pair & ref.own).sum()), own_metal=int((m_metal & ref.own).sum()))
    out.append(metric("rows_metal_medium", n_pair, "rows",
                      f"training rows on {metal or '?'} in {medium or 'any medium (medium not given)'}",
                      f"from {p_pair} papers" + _own_part(ref, pair)))
    # numeric conditions against the rows on the same metal and medium (else the same metal)
    base = pair if n_pair else m_metal
    where = f"{metal} in {medium}" if n_pair and medium else (metal or "all rows")
    if not base.any():
        base, where = np.ones(len(ref.y), bool), "all rows (no row on this metal)"
    qc = _cond_matrix(pd.DataFrame([q]))[0]
    given = np.isfinite(qc)
    outside = []
    qph = pd.to_numeric(pd.Series([q.get("pH")]), errors="coerce").iloc[0]
    checks = [(label, unit, v, ref.cond[base, j]) for j, ((col, unit, label), v) in enumerate(zip(COND, qc)) if
              np.isfinite(v)]
    if np.isfinite(qph):
        checks.append(("pH", "pH", float(qph), ref.ph[base]))
    for label, unit, v, col_v in checks:
        col_v = col_v[np.isfinite(col_v)]
        name = f"{label.replace(' ', '_')}_in_range"
        if not len(col_v):
            out.append(metric(name, None, "yes / no", f"whether the {label} lies inside the 1-99 % quantiles of the "
                              f"training rows on {where}", "no training row there gives it"))
            if label == "pH":                     # the models never saw a pH there
                outside.append("pH (no training row there gives one)")
            continue
        lo, hi = (float(x) for x in np.quantile(col_v, RANGE_Q))
        inside = lo <= v <= hi
        if not inside:
            outside.append(label)
        shown = (lambda x: f"{10 ** x:.3g}") if unit.startswith("log10") else (lambda x: f"{x:.3g}")
        plain = unit.replace("log10 ", "")
        out.append(metric(name, inside, "yes / no",
                          f"whether the {label} ({shown(v)} {plain}) lies inside the 1-99 % quantiles of the training "
                          f"rows on {where}",
                          f"1-99 % quantiles {shown(lo)} to {shown(hi)} {plain} (all: {shown(col_v.min())} to "
                          f"{shown(col_v.max())}) over {len(col_v)} rows; {_pct(v, col_v):.0f} % of them at or below it"))
    info["outside"] = outside
    info["ph_conflict"] = predict.ph_problems(float(qph), medium, pd.to_numeric(q.get("medium_conc_M"), errors="coerce"))
    if given.any():
        near_rows = base & np.isin(ref.inv, np.flatnonzero(sims >= NEAR))
        for name, rows_, among in (("condition_distance", base, f"any compound on {where}"),
                                   ("condition_distance_near", near_rows,
                                    f"the near compounds (Tanimoto >= {NEAR}) on {where}")):
            dist, idx, n_cmp = _nearest_condition(ref, rows_, qc, given)
            meaning = (f"distance in log concentration, temperature, log duration and log medium strength (those "
                       f"given) to the nearest training row of {among}, each in units of its SD over all training "
                       "rows, among the rows that give the most of these numbers; 0 = a row with the same conditions")
            if idx is None:
                out.append(metric(name, None, "SD (root mean square over the given numbers)", meaning,
                                  "no such row gives these numbers" if rows_.any() else "no such row"))
                continue
            out.append(metric(name, dist, "SD (root mean square over the given numbers)", meaning,
                              f"nearest: {ref.keys[ref.inv[idx]]} at {_cond_text(ref.cond[idx])} "
                              f"({ref.source[idx]}); compared on {n_cmp} of the {int(given.sum())} numbers "
                              "given"))
    # joint similarity: the GP kernel (structure x numbers x categories) against every training row
    ell = getattr(gp, "ell_", 2.0) if gp is not None else 2.0
    rho = getattr(gp, "rho", None) or {"BaseMaterial": 0.1, "medium_family": 0.5, "Method": 0.7}
    Z = np.nan_to_num((ref.cond - qc) / ref.cond_sd) * given            # dimensions the query does not give count 0
    kern = sims[ref.inv] * np.exp(-0.5 * (Z ** 2).sum(1) / ell ** 2)
    for col, r in rho.items():
        qv = _txt(q.get(col))
        if not qv:                                                      # not given: left out, as a missing number
            continue
        tv = {"BaseMaterial": ref.metal, "medium_family": ref.medium, "Method": ref.method}[col]
        kern = kern * np.where(tv == qv, 1.0, r)
    j = int(np.argmax(kern))
    out.append(metric("joint_similarity", float(kern[j]), "kernel value (0-1)",
                      "largest similarity of structure and conditions together to any training row, in the form of "
                      "the GP's kernel: Tanimoto x exp(-d^2 / 2 l^2) over the numbers (log concentration, temperature, "
                      f"log duration, log medium strength in SD units, l = {ell:g}) x {rho.get('BaseMaterial', 0.1):g} "
                      f"for another metal, {rho.get('medium_family', 0.5):g} another medium, {rho.get('Method', 0.7):g} "
                      "another method. A number missing on either side, and a metal, medium or method the query "
                      "does not give, is left out (counts as matching); the GP itself sets a missing number to the "
                      "training mean and averages over the methods for a missing method. 1 = the same structure "
                      "measured under the same conditions",
                      f"row: {ref.keys[ref.inv[j]]}, {ref.metal[j]} in {ref.medium[j]}, {ref.method[j]}, "
                      f"{_cond_text(ref.cond[j])} ({ref.source[j]})"))
    return out, info


def _nearest_condition(ref: Reference, rows_, qc, given):
    """(distance, row, numbers compared) of the nearest of the rows in the given numbers: RMS of SD units over the
    numbers both give, among the rows that give the most of the query's numbers (a row giving only the temperature
    does not count as a perfect match for a query that gives three numbers); (nan, None, 0) when no row gives any."""
    if not rows_.any():
        return float("nan"), None, 0
    Z = (ref.cond[rows_] - qc) / ref.cond_sd
    Z[:, ~given] = np.nan
    cnt = np.isfinite(Z).sum(1)
    if cnt.max() == 0:
        return float("nan"), None, 0
    d2 = np.where(cnt == cnt.max(), np.nansum(Z ** 2, 1) / cnt.max(), np.nan)
    j = int(np.nanargmin(d2))
    return float(np.sqrt(d2[j])), int(np.flatnonzero(rows_)[j]), int(cnt.max())


def _cond_text(c) -> str:
    parts = []
    for (col, unit, label), v in zip(COND, c):
        if np.isfinite(v):
            parts.append(f"{10 ** v:.3g} {unit.replace('log10 ', '')}" if unit.startswith("log10") else f"{v:.3g} {unit}")
    return ", ".join(parts) or "no conditions given"


def _near(q, ref: Reference, sims, near):
    metal, medium = _txt(q["BaseMaterial"]), _txt(q["medium_family"])
    S = np.flatnonzero(sims >= near)
    if not len(S):
        return [metric("near_structures", 0, "structures",
                       f"training structures with Tanimoto >= {near}: none, so no measured analogues to compare with",
                       f"the nearest has {sims.max():.2f}")], []
    in_near = np.isin(ref.inv, S)
    levels = [("same metal and medium", in_near & (ref.metal == metal) & (ref.medium == medium)),
              ("same metal", in_near & (ref.metal == metal)), ("any metal", in_near)]
    level, rows_ = next(((n, m) for n, m in levels if m.any()), levels[-1])
    y = ref.y[rows_]
    w = sims[ref.inv[rows_]] ** 3
    own = (metal, medium) in ref.repeat_sd_by.index and ref.repeat_sd_by["size"].get((metal, medium), 0) >= 20
    rep = float(ref.repeat_sd_by["median"].get((metal, medium))) if own else ref.repeat_sd
    rep_where = (f"{metal} in {medium} ({int(ref.repeat_sd_by['size'].get((metal, medium)))} compounds with >= 2 "
                 "values)" if own else "all metals and media (fewer than 20 compounds with >= 2 values on "
                 f"{metal or '?'} in {medium or '?'})")
    out = [metric("near_structures", len(S), "structures", f"training structures with Tanimoto >= {near}",
                  f"values taken at the level '{level}'"),
           metric("near_values", int(rows_.sum()), "values", f"measured values of these structures ({level})",
                  f"from {len(np.unique(ref.paper[rows_]))} papers, {len(np.unique(ref.inv[rows_]))} structures"),
           metric("near_mean", float(y.mean()), "IP", "mean of these measured values",
                  f"IE {_ie(y.mean()):.0f} %"),
           metric("near_weighted_mean", float((w * y).sum() / w.sum()), "IP",
                  "their mean weighted by similarity^3 (closer analogues count more, as knn)",
                  f"IE {_ie((w * y).sum() / w.sum()):.0f} %"),
           metric("near_sd", float(y.std()) if len(y) >= 2 else None, "IP", "spread (SD) of these measured values",
                  (f"typical repeat spread of one compound on one metal and medium ({rep_where}): {rep:.2f} IP"
                   if len(y) >= 2 else "one value: no spread to show")),
           metric("near_range", [float(y.min()), float(y.max())], "IP", "lowest and highest of these values",
                  f"IE {_ie(y.min()):.0f} to {_ie(y.max()):.0f} %"),
           metric("repeat_sd", rep, "IP", "the reference: median SD of the values of one compound on one metal and "
                  "medium in the training rows (scatter between measurements, papers and conditions)", rep_where)]
    analogues = []
    for s in S[np.argsort(-sims[S], kind="stable")][:10]:
        m = rows_ & (ref.inv == s)
        if not m.any():
            continue
        yy = ref.y[m]
        mine = m & ref.own
        dois = [x for x in pd.unique(ref.doi[m & ~ref.own]) if x and x != "nan"][:3]
        a = {"smiles": str(ref.keys[s]), "name": next((n for n in ref.name[m] if n and n != "nan"), ""),
             "similarity": round(float(sims[s]), 3), "values": int(m.sum()),
             "papers": int(len(np.unique(ref.paper[m]))), "mean_ip": round(float(yy.mean()), 3),
             "min_ip": round(float(yy.min()), 3), "max_ip": round(float(yy.max()), 3),
             "mean_ie": round(_ie(yy.mean()), 1), "level": level, "dois": dois}
        if mine.any():                         # the user's own samples among these values: their batches, no DOI
            a["own_values"] = int(mine.sum())
            a["batches"] = [str(x) for x in pd.unique(ref.own_label[mine])][:3]
        analogues.append(a)
    return out, analogues


def _model_parts(models: dict, Q: pd.DataFrame) -> dict:
    ok = Q["smiles_ok"].to_numpy()
    out = {}
    if not ok.any():
        return out
    X = Q[ok].reset_index(drop=True)
    pos = np.flatnonzero(ok)
    for name, m in models.items():
        mean, lo, hi = m.predict(X)
        part = {"mean": mean, "lo": lo, "hi": hi, "interval": getattr(m, "interval", ""), "pos": pos,
                "level": getattr(m, "level", None), "uses": getattr(m, "uses", "")}
        if hasattr(m, "member_sd"):
            part["member_sd"] = m.member_sd(X)
        if hasattr(m, "tree_sd"):
            part["tree_sd"] = m.tree_sd(X)
        if hasattr(m, "predict_parts"):
            _, part["latent_sd"], part["noise_sd"] = m.predict_parts(X)
        out[name] = part
    return out


def _models_section(preds: dict, i: int) -> list:
    out, means = [], []
    for name, p in preds.items():
        hit = np.flatnonzero(p["pos"] == i)
        if not len(hit):
            continue
        j = hit[0]
        mu, lo, hi = float(p["mean"][j]), float(p["lo"][j]), float(p["hi"][j])
        means.append(mu)
        lv = f"{p['level']:.0%} " if p.get("level") else ""
        uses = f"; uses {p['uses']}" if p.get("uses") else ""
        out.append(metric(f"{name}_prediction", [mu, lo, hi], f"IP (prediction, {lv}interval low, high)",
                          f"{name}: point prediction and its {lv}interval ({p['interval'].split(':')[0]}){uses}",
                          f"IE {_ie(mu):.0f} % [{_ie(lo):.0f}, {_ie(hi):.0f}] ({lv}interval)"))
        if "member_sd" in p:
            out.append(metric(f"{name}_member_sd", float(p["member_sd"][j]), "IP",
                              f"{name}: SD over the bootstrap ensemble over papers: how much the prediction depends on "
                              "which papers the model learnt from (epistemic)"))
        if "tree_sd" in p:
            out.append(metric(f"{name}_tree_sd", float(p["tree_sd"][j]), "IP",
                              f"{name}: SD of the single trees' predictions"))
        if "latent_sd" in p:
            out.append(metric(f"{name}_latent_sd", float(p["latent_sd"][j]), "IP",
                              f"{name}: the GP's uncertainty about the mean value at these inputs (epistemic), "
                              "conditioned on the training rows nearest by its kernel: small for a compound measured "
                              "on this metal in this medium under similar conditions, about the prior SD far from "
                              "every row (a missing number counts as the training mean)",
                              f"noise SD (scatter of one measurement): {float(p['noise_sd'][j]):.2f} IP"))
    if len(means) >= 2:
        out.append(metric("model_disagreement_sd", float(np.std(means)), "IP",
                          f"SD of the point predictions of the {len(means)} models: large when models built on "
                          "different descriptions disagree",
                          f"range {min(means):.2f} to {max(means):.2f} IP (IE {_ie(min(means)):.0f} to {_ie(max(means)):.0f} %)"))
    return out


def _calibration_section(cal: Calibration | None, nn: float) -> list:
    if cal is None:
        return []
    r = cal.lookup(nn)
    few = " (few rows: rough)" if r["rows"] < 30 else ""
    cover = f"; the {cal.model} interval held {r['cover']:.0%} of them" if "cover" in r and pd.notna(r.get("cover")) else ""
    out = [metric("expected_abs_error", [r["median_abs_error"], r["q90_abs_error"]], "IP (median, 90 % quantile)",
                  f"in the cross-validation by paper group of {cal.model} ({cal.scheme}), rows whose structure was this "
                  f"similar to their training structures (bin {r['bin']}) had these absolute errors",
                  f"{r['rows']} rows in the bin{few}{cover}")]
    if "r2c" in r and pd.notna(r["r2c"]):
        out.append(metric("skill_in_cells", r["r2c"], "R2 inside cells",
                          f"in the same cross-validation, how well {cal.model} ordered the compounds inside a cell (same "
                          "paper and conditions) for rows this far from their training structures: 0 = no better than "
                          "the cell mean, 1 = perfect",
                          f"{r['rows_in_cells']} rows in cells in the bin; all bins: "
                          + ", ".join(f"{x.bin.split(' ')[0]} {x.r2c:.2f}" for x in cal.table.itertuples()
                                      if pd.notna(x.r2c))))
    return out


def _given(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v)) and v != ""


def _domain(q, nn, cinfo) -> dict:
    reasons = []
    chem = "inside" if nn >= NEAR else "borderline" if nn >= FAR else "outside"
    reasons.append(f"chemistry {chem}: nearest training structure Tanimoto {nn:.2f}")
    cond = "inside"
    if not cinfo["metal"]:
        cond = "outside"
        reasons.append("conditions outside: base metal not given")
    elif cinfo["n_metal"] == 0:
        cond = "outside"
        reasons.append(f"conditions outside: no training row on {cinfo['metal']}")
    elif cinfo["medium"] and cinfo["n_pair"] == 0:
        cond = "outside"
        reasons.append(f"conditions outside: no training row on {cinfo['metal']} in {cinfo['medium']}")
    else:
        why = []
        if not cinfo["medium"]:
            why.append("medium not given")
        elif cinfo["n_pair"] < MIN_ROWS or cinfo["p_pair"] < MIN_PAPERS:
            why.append(f"only {cinfo['n_pair']} rows from {cinfo['p_pair']} papers on {cinfo['metal']} in {cinfo['medium']}"
                       + (f" ({cinfo['own_pair']} of them from your samples, each import counting as one paper)"
                          if cinfo.get("own_pair") else ""))
        if not _given(q.get("conc_mM")) and not q.get("conc_not_used"):
            why.append("concentration not given (the efficiency depends on it strongly)")
        unused = q.get("inputs_not_used")
        if isinstance(unused, str) and unused:          # given but dropped: the prediction is for a missing value
            why.append("a value given was not used, so the prediction treats it as missing: "
                       + "; ".join(unused.split(" | ")))
        if cinfo["outside"]:
            why.append("outside the 1-99 % quantiles of those rows: " + ", ".join(cinfo["outside"]))
        why += cinfo.get("ph_conflict", [])
        if cinfo["method"] and not cinfo["method_known"]:
            why.append(f"method {cinfo['method']} not in the training rows")
        if why:
            cond = "borderline"
            reasons.append("conditions borderline: " + "; ".join(why))
        else:
            reasons.append("conditions inside")
        own_n = cinfo.get("own_pair")             # the pair is the metal alone when no medium is given
        named = cinfo["medium"] and (cinfo["n_pair"] < MIN_ROWS or cinfo["p_pair"] < MIN_PAPERS)   # said above
        if own_n and not named:
            reasons.append(f"{own_n} of the {cinfo['n_pair']} rows on {cinfo['metal']}"
                           + (f" in {cinfo['medium']}" if cinfo["medium"] else "") + " are from your samples "
                           "(each import counts as one paper)")
    order = {"inside": 0, "borderline": 1, "outside": 2}
    verdict = max((chem, cond), key=order.get)
    if verdict == "inside":
        reasons.append(INSIDE_MEANS)
    return {"verdict": verdict, "chemistry": chem, "conditions": cond, "reasons": reasons, "meaning": INSIDE_MEANS,
            "rules": DOMAIN_RULES}


# ================================================================================================ command
QUERY_KEYS = {"smiles", "metal", "base_metal", "alloy", "alloy_family", "medium", "medium_family", "medium_conc_M",
              "conc", "concentration", "conc_unit", "conc_mM", "temperature_C", "temperature", "T", "duration_h",
              "time_h", "method", "pH"}


def parse_query(text: str) -> dict:
    """'smiles=O=C(O)c1ccccc1O;metal=Mg;medium=NaCl;conc_mM=5' -> dict. A part counts as key=value only when the key
    is one of QUERY_KEYS (SMILES hold "=" themselves); any other part is the SMILES."""
    out = {}
    for part in (p.strip() for p in text.split(";") if p.strip()):
        key, _, value = part.partition("=")
        if key.strip() in QUERY_KEYS and value:
            out[key.strip()] = value.strip()
        else:
            out["smiles"] = part
    return out


def main(argv=None) -> int:
    """python -m excorr_workbench.modeling.uncertainty --data <parquet> --query "smiles=...;metal=Fe;medium=HCl;
    conc_mM=1;temperature_C=30;duration_h=24;method=weight loss" [--query ...] [--models compact,lgbm_fp,rf,knn,gp]
    [--json FILE]: fits the models on every row (models for use), calibrates the compact model's errors in a 5-fold
    cross-validation by paper group, and prints one record per query."""
    import argparse
    import json
    import sys
    import time

    from .. import config
    from . import evaluate, models as models_mod, rows as rows_mod
    p = argparse.ArgumentParser(prog="python -m excorr_workbench.modeling.uncertainty")
    p.add_argument("--data")
    p.add_argument("--query", action="append", required=True, help="smiles=...;metal=...;medium=...;conc_mM=...")
    p.add_argument("--models", default="compact,lgbm_fp,rf,knn,gp")
    p.add_argument("--calibration-model", default="compact", help="model whose cross-validated errors calibrate")
    p.add_argument("--json", help="write the records as JSON")
    a = p.parse_args(argv)
    path = config.data_path(a.data)
    if path is None:
        print("no data file: give --data or set EXCORR2_DATA", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    d = rows_mod.load(path)
    fitted = {}
    for name in [m.strip() for m in a.models.split(",") if m.strip()]:
        fitted[name] = models_mod.make(name).fit(d, d.y)
        print(f"{name} fitted on {len(d)} rows ({fitted[name].info['fit_seconds']:.0f} s)", file=sys.stderr)
    s, res = evaluate.evaluate(models_mod.make(a.calibration_model), d, k=5)
    cal = calibrate(d, res.mean, res.folds, lo=res.lo, hi=res.hi, model=a.calibration_model)
    ref = Reference(d)
    recs = assess([parse_query(q) for q in a.query], reference=ref, models=fitted, calibration=cal)
    for r in recs:
        print(format_record(r) + "\n")
    print(f"calibration ({a.calibration_model}, 5-fold CV by paper group):\n"
          + cal.table.to_string(index=False, float_format="%.3f"))
    print(f"total time {time.perf_counter() - t0:.0f} s")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump({"records": recs, "calibration": cal.table.to_dict("records")}, f, indent=1)
    return 0


# ================================================================================================ text
def format_record(rec: dict) -> str:
    """A record as plain text (for a terminal or a report)."""
    q = rec["query"]
    lines = [f"query: {q['input_smiles']} on {q['BaseMaterial'] or '?'}"
             + (f" ({q['Alloy']})" if q.get("Alloy") else "") + f" in {q['medium_family'] or '?'}, "
             + ", ".join(f"{k} {v}" for k, v in q.items() if k in ("conc_mM", "Temperatue_Celsius", "duration_h",
                                                                   "medium_conc_M", "Method") and v is not None)]
    if rec.get("messages"):
        lines += [f"  ! {m}" for m in rec["messages"]]
    if "error" in rec:
        return "\n".join(lines + [f"  {rec['error']}"])
    d = rec["domain"]
    lines.append(f"domain: {d['verdict'].upper()} ({'; '.join(d['reasons'])})")
    for sec, ms in rec["sections"].items():
        if not ms:
            continue
        lines.append(f"[{sec}]")
        for m in ms:
            v = m["value"]
            v = (f"[{', '.join(f'{x:.3f}' if isinstance(x, float) else str(x) for x in v)}]" if isinstance(v, list)
                 else f"{v:.3f}" if isinstance(v, float) else str(v))
            lines.append(f"  {m['name']} = {v} {m['unit']}" + (f"  | {m['context']}" if m["context"] else ""))
    if rec.get("analogues"):
        lines.append("[analogues]")
        for a in rec["analogues"][:5]:
            lines.append(f"  {a['similarity']:.2f}  {a['smiles']}  {a['name'][:40]}  {a['values']} values, "
                         f"{a['papers']} papers, IP {a['mean_ip']:.2f} ({a['min_ip']:.2f} to {a['max_ip']:.2f}), "
                         f"{a['level']}; {', '.join(a['dois'] + [f'your sample ({b})' for b in a.get('batches', [])])}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    sys.exit(main())
