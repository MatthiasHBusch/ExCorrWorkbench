"""Cross-validation by paper group and the scores of the paper. Everything here serves evaluation; a model fitted for
use (prediction) always trains on every row.

Folds (make_folds): the paper groups of the rows that define the folds (default: all rows; with a selection: the
selected rows) are split, and every row of such a group gets its fold, so a held-out paper is out of the training rows
completely, also with its rows outside the selection (transfer mode). Rows of other groups get fold -1: they are
training rows in every fold and never predicted.
    kfold  the paper's group_folds: groups in random order, each to the fold with the fewest rows so far; fold sizes
           within 25 % where the groups allow it (5 folds by default)
    lopo   leave one paper group out: every group is its own fold. Many fits (one model per paper group, times the
           bootstrap members of LightGBM); worth it for small selections such as one metal, where one large paper
           makes k folds uneven (Mg: Lamaka et al. 2017 holds 56 % of the rows)

Repetitions (reps > 1): seeds seed, seed+1, ... for the folds and the models, as the paper's repetitions; every
score is the mean over them, and the bootstrap resamples papers and repetitions (CellScorer).

Scores (score.CellScorer of the paper, on the IP scale, every value counted, accelerators included):
    r2, mae      on all scored rows (R2 with the level: SST around the mean of the scored rows)
    r2c          R2 inside cells: one paper, alloy, medium, method, temperature, concentration; the cell mean taken
                 off truth and prediction; cells with >= 2 compounds; pooled over cells (large papers weigh more)
    pairs        share of the row pairs of different compounds inside a cell in the right order (ties count 0.5)
    per paper    (per_paper=True) r2c_mp, pairs_mp, mae_mp: the score of every paper, then the plain mean over
                 papers, so that each paper counts once (CellScorer's r2c_mp / pairs_mp; papers with SST > 0 in cells
                 resp. >= 1 pair; mae_mp over papers with scored rows). Read pairs_mp first: a paper with almost no
                 spread inside its cells gives a large negative R2 inside cells, and the plain mean r2c_mp follows it
                 (Mg: -2 to -42 while the pooled r2c is 0.1 to 0.2)
    cover        share of the scored rows whose measured value lies inside the model's interval; cover_neg the same
                 on the accelerators (IP < 0), where the interval may behave differently
    width        mean width of the interval (IP)
With ci=True: 95 % bootstrap intervals over papers (and repetitions) of r2c, pairs, r2, mae (and the per-paper means).

paired(): the difference of two arms scored on the same rows and folds, with the CellScorer's paired bootstrap
(the same paper draws and repetition indices for both arms).

paper_protocol(): the rows of the paper's own cross-validation over papers (t_cells.py): the 10 steel test papers'
groups held out, scored on the nine families (fam.AGG, "other metals" trained on but not scored), groups = families.
"""
import time
import warnings

import numpy as np
import pandas as pd

from . import holdout as holdout_mod
from .paper import fam
from .paper import models as pmodels
from .paper import score as pscore
from .vendored import guard

SCHEMES = ("kfold", "lopo")


def make_folds(d: pd.DataFrame, rows=None, scheme: str = "kfold", k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per row (see the module docstring); -1 for rows of groups outside `rows`."""
    if scheme not in SCHEMES:
        raise ValueError(f"scheme must be one of {', '.join(SCHEMES)}")
    rows = np.ones(len(d), bool) if rows is None else np.asarray(rows, bool)
    g = d["paper_group"].astype(str).to_numpy()
    if scheme == "kfold":
        with warnings.catch_warnings():          # uneven folds: fold_note says so, with the reason
            warnings.simplefilter("ignore", UserWarning)
            f = pmodels.group_folds(g[rows], k, seed)
        fold_of = dict(zip(g[rows], f))
    else:
        fold_of = {name: i for i, name in enumerate(np.unique(g[rows]))}
    return pd.Series(g).map(fold_of).fillna(-1).astype(int).to_numpy()


def paper_folds(d: pd.DataFrame, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold number per row (0..k-1) by paper group over all rows: the paper's group_folds(d.paper_group, k, seed)."""
    return make_folds(d, None, "kfold", k, seed)


def n_groups(d: pd.DataFrame, rows=None) -> int:
    rows = np.ones(len(d), bool) if rows is None else np.asarray(rows, bool)
    return int(d["paper_group"][rows].nunique())


def fold_note(d: pd.DataFrame, folds, rows=None) -> str:
    """'' when the folds are even; else a line saying which paper group makes them uneven."""
    rows = np.ones(len(d), bool) if rows is None else np.asarray(rows, bool)
    f = np.asarray(folds)[rows]
    size = np.bincount(f[f >= 0])
    size = size[size > 0]
    if len(size) < 2 or len(size) > 50 or (size.max() - size.min()) / size.mean() <= pmodels.MAX_SPREAD:
        return ""
    g = d["paper_group"][rows].value_counts()
    return (f"folds uneven ({', '.join(map(str, size))} rows): the largest paper group, {g.index[0]}, holds {g.iloc[0]} "
            f"of {int(rows.sum())} scored rows; leave-one-paper-out (--scheme lopo) and per-paper scores (--per-paper) "
            "weigh the papers more evenly")


class CVResult:
    """Out-of-fold predictions (NaN outside the scored rows) and what the folds cost."""

    def __init__(self, name, n):
        self.name = name
        self.mean, self.lo, self.hi = (np.full(n, np.nan) for _ in range(3))
        self.fit_seconds = self.predict_seconds = 0.0
        self.infos = []

    def as_frame(self, d: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"sample_id": d["sample_id"].to_numpy(), "y": d["y"].to_numpy(), "fold": self.folds,
                             "pred": self.mean, "lo": self.lo, "hi": self.hi})


def cross_validate(model, d: pd.DataFrame, k: int = 5, seed: int = 0, folds=None, score_rows=None, train_rows=None,
                   scheme: str = "kfold", log=None) -> CVResult:
    """Out-of-fold predictions of `model` (an unfitted prototype; each fold fits a clone) on the rows of d.

    folds       fold number per row; default make_folds(d, score_rows, scheme, k, seed)
    score_rows  rows to predict and score (default: all rows with a fold >= 0)
    train_rows  rows a model may train on (default all): the selection for a model of the selection only; every row
                for the transfer mode. A row of the held-out fold never trains."""
    y = d["y"].to_numpy(float)
    folds = make_folds(d, score_rows, scheme, k, seed) if folds is None else np.asarray(folds)
    rows = (folds >= 0) if score_rows is None else np.asarray(score_rows, bool) & (folds >= 0)
    can_train = np.ones(len(d), bool) if train_rows is None else np.asarray(train_rows, bool)
    res = CVResult(model.name, len(d))
    res.folds, res.rows = folds, rows
    todo = np.unique(folds[rows])
    t_start = time.perf_counter()
    for i, j in enumerate(todo):
        te, tr = rows & (folds == j), can_train & (folds != j)
        m = model.clone()
        t0 = time.perf_counter()
        m.fit(d[tr], y[tr])
        t1 = time.perf_counter()
        res.mean[te], res.lo[te], res.hi[te] = m.predict(d[te])
        t2 = time.perf_counter()
        res.fit_seconds += t1 - t0
        res.predict_seconds += t2 - t1
        res.infos.append(m.info)
        if log and (len(todo) <= 10 or i == 0 or (i + 1) % 10 == 0 or i + 1 == len(todo)):
            spent = time.perf_counter() - t_start
            left = len(todo) - i - 1
            est = f"; about {spent / (i + 1) * left:.0f} s to go" if len(todo) > 10 and left else ""
            log(f"  {model.name} fold {i + 1}/{len(todo)}: {int(tr.sum())} training rows, {int(te.sum())} predicted, "
                f"fit {t1 - t0:.1f} s, predict {t2 - t1:.1f} s{est}")
    return res


def repeat(model, d: pd.DataFrame, reps: int = 1, seed: int = 0, scheme: str = "kfold", k: int = 5, fold_rows=None,
           score_rows=None, train_rows=None, folds=None, log=None) -> list[CVResult]:
    """cross_validate with seeds seed..seed+reps-1 for the folds (kfold) and the model. folds: a list of fold vectors,
    one per repetition (to share them between arms); default make_folds(d, fold_rows or score_rows, ...)."""
    out = []
    for r in range(reps):
        s = seed + r
        f = folds[r] if folds is not None else make_folds(d, score_rows if fold_rows is None else fold_rows, scheme, k, s)
        res = cross_validate(model.with_seed(s), d, folds=f, score_rows=score_rows, train_rows=train_rows, log=log)
        res.seed = s
        out.append(res)
    return out


def _as_dict(x):
    if x is None or isinstance(x, dict):
        return x
    return {0: np.asarray(x, float)}


def scores(d: pd.DataFrame, mean, lo=None, hi=None, rows=None, group=None, ci=False, B=1000, seed=0, label="model",
           per_paper=False) -> dict:
    """Scores of one prediction vector (len(d); NaN allowed outside `rows`), or of several repetitions given as
    {seed: vector} (then the mean over them), on the rows of d. group: a label per row (e.g. fam.family_of) that
    stratifies the bootstrap and the per-paper units, as in the paper; None: one group."""
    P, L, H = _as_dict(mean), _as_dict(lo), _as_dict(hi)
    first = next(iter(P.values()))
    rows = np.isfinite(first) if rows is None else np.asarray(rows, bool)
    S = pscore.CellScorer(d, rows, group=group, B=B if ci else 1, seed=seed)
    s = S.summary(P, label, ci=ci)
    c = S.counts()["all"]
    out = {"rows": c["rows"], "papers": c["papers_any_row"], "cells": c["cells"], "pair_count": c["pairs"],
           "r2": s["r2_all"], "mae": s["mae_all"], "r2c": s["r2c_all"], "pairs": s["pairs_all"]}
    keys = ["r2", "mae", "r2c", "pairs"]
    if per_paper:
        out["r2c_mp"], out["pairs_mp"] = s["r2c_mp_all"], s["pairs_mp_all"]
        out["mae_mp"] = float(np.mean([_mae_mp(S, p) for p in P.values()]))
        keys += ["r2c_mp", "pairs_mp"]
    if ci:
        for m in keys:
            out[f"{m}_lo"], out[f"{m}_hi"] = s[f"{m}_all_lo"], s[f"{m}_all_hi"]
    if L is not None and H is not None:
        y = d["y"].to_numpy(float)[S.rows]
        neg = y < 0
        cov, cov_neg, wid = [], [], []
        for k in P:
            lo_, hi_ = L[k][S.rows], H[k][S.rows]
            ok = np.isfinite(lo_) & np.isfinite(hi_)
            inside = (y >= lo_) & (y <= hi_)
            cov.append(inside[ok].mean() if ok.any() else np.nan)
            cov_neg.append(inside[ok & neg].mean() if (ok & neg).any() else np.nan)
            wid.append((hi_ - lo_)[ok].mean() if ok.any() else np.nan)
        out.update(cover=float(np.mean(cov)), cover_neg=float(np.mean(cov_neg)), width=float(np.mean(wid)),
                   rows_neg=int(neg.sum()))
    return out


def _mae_mp(S, p) -> float:
    o = S.per_unit(p)
    ok = o["n"] > 0
    return float((o["ae"][ok] / o["n"][ok]).mean())


def paper_table(d: pd.DataFrame, mean, rows=None) -> pd.DataFrame:
    """Scores per paper (rankm.paper_key): rows, rows in cells, pairs, R2 inside cells, pair share, MAE; with several
    repetitions ({seed: vector}) the mean over them. Largest papers first."""
    P = _as_dict(mean)
    first = next(iter(P.values()))
    rows = np.isfinite(first) if rows is None else np.asarray(rows, bool)
    S = pscore.CellScorer(d, rows, B=1)
    per = []
    for p in P.values():
        o = S.per_unit(p)
        with np.errstate(all="ignore"):
            per.append(pd.DataFrame({"r2c": np.where(o["sst"] > 0, 1 - o["sse"] / o["sst"], np.nan),
                                     "pairs": np.where(o["npairs"] > 0, o["right"] / o["npairs"], np.nan),
                                     "mae": o["ae"] / o["n"]}))
    m = sum(per) / len(per)
    o = S.per_unit(first)
    t = pd.DataFrame({"paper": S.upaper, "rows": o["n"].astype(int), "rows_in_cells": o["rows_in_cells"].astype(int),
                      "pair_count": o["npairs"].astype(int)}).join(m)
    return t.sort_values(["rows", "paper"], ascending=[False, True]).reset_index(drop=True)


def paired(d: pd.DataFrame, a, b, rows, label_a="A", label_b="B", group=None, B=1000, seed=0, per_paper=False) -> dict:
    """Difference a - b of two arms on the same rows ({seed: vector} each, matched seeds), with the CellScorer's
    paired bootstrap 95 % interval: d_<metric>, d_<metric>_lo, d_<metric>_hi for r2c, pairs, r2, mae (and r2c_mp,
    pairs_mp with per_paper)."""
    S = pscore.CellScorer(d, np.asarray(rows, bool), group=group, B=B, seed=seed)
    metrics = ("r2c", "pairs", "r2", "mae") + (("r2c_mp", "pairs_mp") if per_paper else ())
    c = S.compare(_as_dict(a), _as_dict(b), label_a, label_b, metrics=metrics)
    out = {"arm": label_a, "ref": label_b, "seeds": len(_as_dict(a))}
    for m in metrics:
        out[f"d_{m}"], out[f"d_{m}_lo"], out[f"d_{m}_hi"] = c[f"d_{m}_all"], c[f"d_{m}_all_lo"], c[f"d_{m}_all_hi"]
    return out


def paper_protocol(d: pd.DataFrame):
    """The rows of the paper's cross-validation over papers (fm_run.py --split study, t_cells.py): (d without the
    paper groups of the 10 steel test papers, scored rows = the nine families fam.AGG, family per row, holdout info).
    "other metals" are training rows only; the folds run over all remaining rows."""
    dd, info = holdout_mod.apply(d, "steel-test")
    with guard("families of the rows (the paper's fam.family_of)"):
        G = fam.family_of(dd)
    return dd, np.isin(G, fam.AGG), G, info


# t_cells.py, experiments/results/t_numbers.txt of the release (build f51ccae9a5cf), section "cells per family", line
# "all": compact (lgbm_sar) and conditions only (lgbm_cond), PAPER_REPS repetitions, 2,000 bootstrap draws
PAPER_REPS = 20                # reps.N_REPS of the experiments: repetition r uses fold seed = model seed = r
PAPER_REFERENCE = {"compact": {"r2c": 0.073, "r2c_lo": 0.033, "r2c_hi": 0.115, "pairs": 0.572, "pairs_lo": 0.555,
                               "pairs_hi": 0.624, "r2": 0.223, "mae": 0.329},
                   "cond": {"r2c": -0.012, "pairs": 0.498}}
# the paper's arm labels: CellScorer draws the repetition indices of its bootstrap from a stream keyed by the label,
# so the paper's intervals come out only under its labels
PAPER_LABELS = {"compact": "compact (lgbm_sar)", "cond": "conditions only (lgbm_cond)"}


def evaluate(model, d, k=5, seed=0, score_rows=None, ci=False, B=1000, folds=None, train_rows=None, scheme="kfold",
             per_paper=False, log=None) -> tuple[dict, CVResult]:
    """cross_validate + scores on the scored rows, plus the times (one repetition)."""
    res = cross_validate(model, d, k, seed, folds=folds, score_rows=score_rows, train_rows=train_rows, scheme=scheme,
                         log=log)
    s = scores(d, res.mean, res.lo, res.hi, rows=res.rows, ci=ci, B=B, seed=seed, label=model.name, per_paper=per_paper)
    s.update(model=model.name, fit_s=res.fit_seconds, predict_s=res.predict_seconds,
             folds=int(len(np.unique(res.folds[res.rows]))))
    return s, res
