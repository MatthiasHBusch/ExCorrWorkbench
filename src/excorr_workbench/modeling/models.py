"""Prediction models behind one small interface, so that every model runs through the same cross-validation and the
same scores.

    model.fit(X, y, sample_weight=None) -> model     X: rows as rows.load() returns them (structure, conditions,
                                                     material, paper_group); y: the target IP of these rows
    model.predict(X) -> (mean, lo, hi)               point prediction and a two-sided interval (default 90 %)
    model.name, model.params, model.info             info: what the fit saw (build id of the data, feature version,
                                                     rows, paper groups, seed, time); set by fit()
    model.clone()                                    an unfitted copy with the same settings

Models (make(name)):
    compact  the paper's compact LightGBM (paper settings models.LGBM, seed), on the compact description +
             conditions + material. Interval (LGBMModel): by default predictive, from the out-of-bag residuals of a
             bootstrap ensemble over paper groups (where a new measurement falls); interval="model": the spread of
             that ensemble only.
    lgbm_fp  the same LightGBM on Morgan count fingerprints + conditions + material.
    cond     the same LightGBM on conditions + material only: the paper's baseline without the molecule.
    rf       random forest (scikit-learn) on the compact inputs, categories one-hot. Interval: quantiles of the
             predictions of the single trees.
    knn      the measured analogues as a model: Tanimoto neighbours, weighted by similarity and by how well their
             conditions match (TanimotoKNN). Interval: spread of the analogues' values.
    gp       Gaussian process with a Tanimoto kernel on the structure times kernels on the conditions, fitted on a
             subsample (TanimotoGP). Interval: the GP's predictive interval for a new measurement.

What an interval means differs between the models (attribute `interval`); evaluate.scores reports how often the
measured values fall inside, so they can be compared.

Sample weights: rows with weight 0 are dropped before fitting; every model takes the weights (LightGBM and the
forest as sample weights, kNN in its weighted means, the GP as noise variance / weight). The transfer mode
(transfer.Transfer) sets them.
"""
import copy
import time
from datetime import datetime, timezone
from statistics import NormalDist

import numpy as np
import pandas as pd

from . import features as feat
from .paper import models as pmodels
from .rows import TARGET, build_of


class Model:
    name = "model"
    feature_version = ""
    interval = ""          # what lo / hi mean, in words
    uses = ""              # which inputs the model reads, in words

    def __init__(self, level=0.9, seed=0):
        if not 0 < level < 1:
            raise ValueError("level must lie between 0 and 1")
        self.level, self.seed = float(level), int(seed)
        self.info = None

    # settings ------------------------------------------------------------------------------------------------
    def _kw(self) -> dict:
        return {"level": self.level, "seed": self.seed}

    @property
    def params(self) -> dict:
        return self._kw()

    def clone(self) -> "Model":
        return type(self)(**copy.deepcopy(self._kw()))

    def with_seed(self, seed: int) -> "Model":
        """An unfitted copy with another seed (repetitions of a cross-validation)."""
        kw = copy.deepcopy(self._kw())
        kw["seed"] = int(seed)
        return type(self)(**kw)

    @property
    def z(self) -> float:
        """Half-width of the interval in standard deviations under a normal approximation (1.645 for 90 %)."""
        return NormalDist().inv_cdf(0.5 + self.level / 2)

    # fit / predict --------------------------------------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, sample_weight=None) -> "Model":
        X = X.reset_index(drop=True)
        y = np.asarray(y, float)
        if len(y) != len(X):
            raise ValueError(f"{len(X)} rows but {len(y)} targets")
        if not np.isfinite(y).all():
            raise ValueError("the target has missing or infinite values")
        w = None
        if sample_weight is not None:
            w = np.asarray(sample_weight, float)
            if len(w) != len(y) or not np.isfinite(w).all() or (w < 0).any():
                raise ValueError("sample_weight must be finite, >= 0 and one per row")
            keep = w > 0                     # a row of weight 0 is not part of the training set
            if not keep.all():
                X, y, w = X[keep].reset_index(drop=True), y[keep], w[keep]
        if len(y) == 0:
            raise ValueError("no training rows")
        t0 = time.perf_counter()
        self._fit(X, y, w)
        self.info = {
            "model": self.name, "params": self.params, "build": build_of(X), "data_sha256": X.attrs.get("sha256"),
            "target": X.attrs.get("target", TARGET), "feature_version": self.feature_version, "interval": self.interval,
            "rows": int(len(y)),
            "paper_groups": int(X["paper_group"].nunique()) if "paper_group" in X.columns else None,
            "weight_sum": float(len(y) if w is None else w.sum()), "seed": self.seed, "level": self.level,
            "fit_seconds": round(time.perf_counter() - t0, 3), "fitted_at": datetime.now(timezone.utc).isoformat(),
            "versions": _versions(), **self._extra_info(),
        }
        return self

    def _extra_info(self) -> dict:
        """What a model adds to `info` after fitting (e.g. which interval it could give)."""
        return {}

    def predict(self, X: pd.DataFrame):
        if self.info is None:
            raise RuntimeError(f"{self.name}: fit before predict")
        mean, lo, hi = self._predict(X.reset_index(drop=True))
        return np.asarray(mean, float), np.asarray(lo, float), np.asarray(hi, float)

    def _fit(self, X, y, w):
        raise NotImplementedError

    def _predict(self, X):
        raise NotImplementedError


def _versions() -> dict:
    import lightgbm
    import rdkit
    import sklearn

    from .. import __version__
    import scipy
    return {"workbench": __version__, "rdkit": rdkit.__version__, "lightgbm": lightgbm.__version__,
            "scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__}


def group_bootstrap(groups, members: int, seed: int) -> np.ndarray:
    """members x rows matrix of counts: in each draw the paper groups are drawn with replacement (as many as there
    are) and a row counts as often as its group was drawn (0: left out). Group names are sorted first, so the draws
    do not depend on the row order."""
    g = pd.Series(np.asarray(groups, dtype=object)).astype(str).to_numpy()
    names = np.unique(g)
    code = np.searchsorted(names, g)
    rng = np.random.default_rng([int(seed), 7919])
    out = np.empty((members, len(g)), np.int32)
    for b in range(members):
        out[b] = np.bincount(rng.integers(0, len(names), len(names)), minlength=len(names))[code]
    return out


def weighted_quantile(values, weights, q):
    """Quantiles q of values with row weights (midpoint rule, linear interpolation): each value sits at the middle
    of its share of the total weight. An integer weight counts about like repeating the value (exactly in the limit
    of many values)."""
    v, w = np.asarray(values, float), np.asarray(weights, float)
    o = np.argsort(v, kind="stable")
    v, w = v[o], w[o]
    c = (np.cumsum(w) - 0.5 * w) / w.sum()
    return np.interp(q, c, v)


# ================================================================================================ LightGBM
INTERVALS = {
    "predictive": "predictive: the point prediction plus quantiles of out-of-bag residuals over paper groups (per base "
                  "metal with enough of them, else all): where a new measurement from a new paper falls",
    "model": "model spread: SD over a bootstrap ensemble over paper groups (normal approximation); not the scatter of "
             "a new measurement",
}


class LGBMModel(Model):
    """LightGBM with the paper's settings (models.LGBM: 500 trees, learning rate 0.05, 63 leaves, column share 0.3,
    ...); min_child_samples 10, or 3 below 200 training rows (as the transfer experiment fm_fewshot.lgbm does for
    small supports). `lgbm` overrides single settings.

    Point prediction: one fit on all training rows with the seed: exactly the paper's model (fit_predict).
    `members` further fits on bootstrap draws of the paper groups (group_bootstrap; a row's weight times the number
    of draws of its group) give the interval, of one of two kinds:

    interval="predictive" (default): where a new measurement falls. Each member leaves out the paper groups it did
        not draw (about a third); its predictions for their rows are out of bag, made without the row's paper, as for
        a new paper. Residual r = y - mean of the row's out-of-bag predictions; lo / hi = prediction + the
        (1-level)/2 and (1+level)/2 quantiles of r, weighted by the rows' sample weights. The quantiles are taken per
        base metal (`by`) where that metal has at least `min_group` out-of-bag rows, else over all rows, because the
        scatter differs between metals. Rows that were drawn by every member (about 1 % with 10 members) have no
        out-of-bag prediction and give no residual. With fewer than 20 out-of-bag rows in all (tiny data) the model
        falls back to the model spread (info["interval_used"] says so). Every value counts, accelerators included;
        the interval always contains the point prediction.
    interval="model": lo / hi = mean -/+ z * SD of the members' predictions: the spread of the model over which
        papers it learnt from. Narrow; it covers about a third of new measurements.
    members < 2: no interval (NaN)."""
    NAMES = {"compact": "compact", "fp": "lgbm_fp", "cond": "cond"}
    MIN_OOB = 20

    def __init__(self, features="compact", members=10, interval="predictive", by="BaseMaterial", min_group=100,
                 lgbm=None, level=0.9, seed=0):
        super().__init__(level, seed)
        if features not in self.NAMES:
            raise ValueError(f"unknown features {features!r}")
        if interval not in INTERVALS:
            raise ValueError(f"interval must be one of {', '.join(INTERVALS)}")
        self.features, self.members, self.lgbm = features, int(members), dict(lgbm or {})
        self.interval_kind, self.by, self.min_group = interval, by, int(min_group)
        self.interval = INTERVALS[interval]
        self.name = self.NAMES[features]
        self.feature_version = feat.VERSIONS[features]
        self.uses = feat.USES[features]

    def _kw(self):
        return {"features": self.features, "members": self.members, "interval": self.interval_kind, "by": self.by,
                "min_group": self.min_group, "lgbm": self.lgbm, **super()._kw()}

    @property
    def params(self):
        return {**self._kw(), "lgbm_settings": {**pmodels.LGBM, **self.lgbm}}

    def _extra_info(self):
        out = {"interval_used": self.interval_used_}
        if getattr(self, "oob_", None):
            out["out_of_bag"] = self.oob_
        return out

    def settings(self, n_rows: int) -> dict:
        return {**pmodels.LGBM, "min_child_samples": 10 if n_rows >= 200 else 3, **self.lgbm}

    def _one(self, F, y, w, seed):
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**self.settings(len(y)), random_state=seed)
        m.fit(F, y, sample_weight=w)
        return m

    def _fit(self, X, y, w):
        self.feat_ = feat.Features(self.features).fit(X)
        F = self._matrix(X)
        self.model_ = self._one(F, y, w, self.seed)
        self.members_, self.oob_, self.qtab_ = [], None, None
        predictive = self.interval_kind == "predictive"
        oob_sum, oob_n = np.zeros(len(y)), np.zeros(len(y))
        if self.members:
            groups = X["paper_group"] if "paper_group" in X.columns else np.arange(len(X))
            for b, c in enumerate(group_bootstrap(groups, self.members, self.seed)):
                keep = c > 0
                wb = c[keep].astype(float) * (1.0 if w is None else w[keep])
                m = self._one(F[keep], y[keep], wb, self.seed + 1 + b)
                self.members_.append(m)
                if predictive and not keep.all():
                    oob_sum[~keep] += m.predict(F[~keep])
                    oob_n[~keep] += 1
        if len(self.members_) < 2:
            self.interval_used_ = "none (fewer than 2 bootstrap members)"
        elif predictive and (oob_n > 0).sum() >= self.MIN_OOB:
            self._residual_quantiles(X, y, w, oob_sum, oob_n)
            self.interval_used_ = "predictive"
        elif predictive:
            self.interval_used_ = f"model (fallback: fewer than {self.MIN_OOB} out-of-bag rows)"
        else:
            self.interval_used_ = "model"

    def _residual_quantiles(self, X, y, w, oob_sum, oob_n):
        """Quantiles of the out-of-bag residuals, over all rows ("*") and per value of `by` with >= min_group rows."""
        ok = oob_n > 0
        r = y[ok] - oob_sum[ok] / oob_n[ok]
        rw = np.ones(ok.sum()) if w is None else w[ok]
        a = (1 - self.level) / 2

        def q(m):
            lo, hi = weighted_quantile(r[m], rw[m], [a, 1 - a])
            return min(float(lo), 0.0), max(float(hi), 0.0)      # the interval always holds the point prediction

        self.qtab_ = {"*": q(np.ones(len(r), bool))}
        if self.by and self.by in X.columns:
            g = X[self.by].astype(str).to_numpy()[ok]
            for v, n in zip(*np.unique(g, return_counts=True)):
                if n >= self.min_group:
                    self.qtab_[v] = q(g == v)
        self.oob_ = {"rows": int(ok.sum()), "rows_without": int((~ok).sum()), "by": self.by,
                     "min_group": self.min_group, "quantiles": {k: [round(x, 4) for x in v] for k, v in self.qtab_.items()},
                     "residual_mae": float(np.average(np.abs(r), weights=rw))}

    def _matrix(self, X):
        F = self.feat_.transform(X)
        cols = getattr(self.feat_, "columns", None)
        if cols is not None and list(F.columns) != list(cols):     # e.g. a model read from a file of other code
            raise ValueError(f"{self.name}: the feature columns differ from those the model was fitted on")
        self.feature_names_ = list(F.columns)
        return F.set_axis([f"f{i}" for i in range(F.shape[1])], axis=1)     # LightGBM refuses ":" and "/" in names

    def _predict(self, X):
        F = self._matrix(X)
        mean = self.model_.predict(F)
        if len(self.members_) < 2:
            return mean, np.full(len(F), np.nan), np.full(len(F), np.nan)
        if self.qtab_ is not None:
            g = X[self.by].astype(str).to_numpy() if self.by and self.by in X.columns else np.full(len(X), "*")
            qs = np.array([self.qtab_.get(v, self.qtab_["*"]) for v in g]).reshape(-1, 2)
            return mean, mean + qs[:, 0], mean + qs[:, 1]
        sd = np.stack([m.predict(F) for m in self.members_]).std(0, ddof=1)
        return mean, mean - self.z * sd, mean + self.z * sd

    def member_sd(self, X) -> np.ndarray:
        """SD of the bootstrap members' predictions per row: how much the model depends on which papers it learnt
        from (epistemic). NaN with fewer than 2 members."""
        if self.info is None:
            raise RuntimeError(f"{self.name}: fit before member_sd")
        if len(self.members_) < 2:
            return np.full(len(X), np.nan)
        F = self._matrix(X.reset_index(drop=True))
        return np.stack([m.predict(F) for m in self.members_]).std(0, ddof=1)


# ================================================================================================ random forest
class RandomForestModel(Model):
    """Random forest (scikit-learn) on the compact inputs (or `features="fp"`), categories one-hot, missing
    numbers left to the trees (scikit-learn >= 1.4). Point prediction: the forest mean. Interval: the (1-level)/2
    and (1+level)/2 quantiles of the single trees' predictions; each tree sees a bootstrap sample of rows and a third
    of the inputs per split, so the spread holds part of the scatter of the data as well as the model's
    uncertainty."""
    name = "rf"
    interval = "quantiles of the single trees' predictions"

    def __init__(self, features="compact", n_estimators=300, min_samples_leaf=3, max_features=0.33, n_jobs=-1,
                 level=0.9, seed=0):
        super().__init__(level, seed)
        self.features, self.n_estimators, self.min_samples_leaf = features, int(n_estimators), int(min_samples_leaf)
        self.max_features, self.n_jobs = max_features, n_jobs
        self.feature_version = feat.VERSIONS[features] + "; categories one-hot"
        self.uses = feat.USES[features]

    def _kw(self):
        return {"features": self.features, "n_estimators": self.n_estimators, "min_samples_leaf": self.min_samples_leaf,
                "max_features": self.max_features, "n_jobs": self.n_jobs, **super()._kw()}

    def _fit(self, X, y, w):
        from sklearn.ensemble import RandomForestRegressor
        self.feat_ = feat.Features(self.features).fit(X)
        F = self.feat_.transform(X)
        self.feature_names_ = feat.onehot_names(F.columns, self.feat_.categories)
        self.model_ = RandomForestRegressor(n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                                            max_features=self.max_features, n_jobs=self.n_jobs, random_state=self.seed)
        self.model_.fit(feat.onehot(F, self.feat_.categories), y, sample_weight=w)

    def _trees(self, X):
        A = feat.onehot(self.feat_.transform(X), self.feat_.categories)
        return np.stack([t.predict(A) for t in self.model_.estimators_])

    def _predict(self, X):
        P = self._trees(X)
        a = (1 - self.level) / 2
        lo, hi = np.quantile(P, [a, 1 - a], axis=0)
        return P.mean(0), lo, hi

    def tree_sd(self, X) -> np.ndarray:
        """SD of the single trees' predictions per row."""
        if self.info is None:
            raise RuntimeError(f"{self.name}: fit before tree_sd")
        return self._trees(X.reset_index(drop=True)).std(0)


# ================================================================================================ k nearest neighbours
class TanimotoKNN(Model):
    """The measured analogues as a model.

    For a row to predict: the k training structures most similar to its structure (Tanimoto on Morgan bits, radius
    2, 2048 bits, of the stereo-free parent; at least `min_similarity`; the structure itself counts if it was
    measured). For each analogue, its measured values under the most similar conditions it has:
        level 0  same base metal and same medium family   (weight 1)
        level 1  same base metal, other medium            (weight 0.5)
        level 2  any metal                                (weight 0.25)
    (level_weights). The prediction is the mean of the analogues' means, weighted by similarity^power x level weight
    x mean sample weight of the values used. Rows without any analogue get the mean of their base metal (else of all
    rows).
    Interval: mean -/+ z * SD, the SD of the analogues' values (their spread inside and between analogues, same
    weights), at least the typical spread of one compound on one metal and medium in the training rows (median SD
    of such groups with >= 2 values; sd_floor_).
    Concentration, temperature and time are not used: a value at 1 mM and one at 10 mM count alike."""
    name = "knn"
    feature_version = "knn/1: Morgan bits r2 2048 of the stereo-free parent; BaseMaterial, medium_family"
    uses = ("the structure, the base metal and the medium family only: concentration, temperature, time, pH, medium "
            "strength and method are ignored (a value at 1 mM and one at 10 mM count alike)")
    interval = "spread of the analogues' measured values (normal approximation), at least the typical repeat spread"
    N_BITS = 2048

    def __init__(self, k=10, power=3.0, min_similarity=0.2, level_weights=(1.0, 0.5, 0.25), level=0.9, seed=0):
        super().__init__(level, seed)
        self.k, self.power, self.min_similarity = int(k), float(power), float(min_similarity)
        self.level_weights = tuple(float(x) for x in level_weights)

    def _kw(self):
        return {"k": self.k, "power": self.power, "min_similarity": self.min_similarity,
                "level_weights": self.level_weights, **super()._kw()}

    @staticmethod
    def _table(X, y=None, w=None):
        t = pd.DataFrame({"s": feat.structure_key(X).to_numpy(), "metal": X["BaseMaterial"].astype(str).to_numpy(),
                          "medium": X["medium_family"].astype(str).to_numpy()})
        if y is not None:
            t["y"], t["w"] = y, (np.ones(len(y)) if w is None else w)
        return t

    @staticmethod
    def _agg(t, cols):
        """Weighted mean, variance (ddof 0), mean weight and count of y per group."""
        g = t.assign(wy=t.w * t.y, wyy=t.w * t.y ** 2).groupby(cols, sort=True)[["w", "wy", "wyy"]].sum()
        n = t.groupby(cols, sort=True).size()
        m = g.wy / g.w
        return pd.DataFrame({"m": m, "v": (g.wyy / g.w - m ** 2).clip(lower=0), "mw": g.w / n, "n": n})

    def _fit(self, X, y, w):
        t = self._table(X, y, w)
        self.keys_ = np.array(sorted(t.s.unique()), dtype=object)
        self.fps_ = feat.morgan(list(self.keys_), n_bits=self.N_BITS, counts=False)
        self.aggs_ = [self._agg(t, ["s", "metal", "medium"]), self._agg(t, ["s", "metal"]), self._agg(t, ["s"])]
        self.metal_ = self._agg(t, ["metal"])
        self.all_ = self._agg(t.assign(one=1), ["one"]).iloc[0]
        g0 = self.aggs_[0][self.aggs_[0].n >= 2]
        self.sd_floor_ = float(np.median(np.sqrt(g0.v))) if len(g0) else 0.0

    def neighbours(self, X) -> pd.DataFrame:
        """One line per (row, analogue): row position, analogue structure, similarity, level, its mean and SD, number
        of values, weight. The basis of the prediction, for showing the analogues."""
        q = self._table(X)
        uq, inv = np.unique(q.s.to_numpy().astype(str), return_inverse=True)
        k = min(self.k, len(self.keys_))
        fq = feat.morgan(list(uq), n_bits=self.N_BITS, counts=False)
        nb, sim = np.empty((len(uq), k), int), np.empty((len(uq), k), np.float32)
        for a in range(0, len(uq), 1024):
            S = feat.tanimoto(fq[a:a + 1024], self.fps_)
            part = np.argpartition(-S, k - 1, axis=1)[:, :k]
            ps = np.take_along_axis(S, part, 1)
            order = np.lexsort((part, -ps), axis=1)            # by similarity, ties by index: deterministic
            nb[a:a + 1024], sim[a:a + 1024] = np.take_along_axis(part, order, 1), np.take_along_axis(ps, order, 1)
        p = pd.DataFrame({"row": np.repeat(np.arange(len(q)), k), "s": self.keys_[nb[inv].ravel()],
                          "sim": sim[inv].ravel().astype(float), "metal": np.repeat(q.metal.to_numpy(), k),
                          "medium": np.repeat(q.medium.to_numpy(), k)})
        p = p[p.sim >= self.min_similarity].reset_index(drop=True)
        cols = [["s", "metal", "medium"], ["s", "metal"], ["s"]]
        got = [p[c].merge(a.reset_index(), on=c, how="left") for c, a in zip(cols, self.aggs_)]
        lvl = np.where(got[0].m.notna(), 0, np.where(got[1].m.notna(), 1, 2))
        for name in ("m", "v", "mw", "n"):
            p[name] = np.choose(lvl, [g[name].to_numpy(float) for g in got])
        p["level"] = lvl
        p["weight"] = p.sim ** self.power * np.asarray(self.level_weights)[lvl] * p.mw
        p["sd"] = np.sqrt(p.v)
        return p.drop(columns=["v", "mw"])

    def _predict(self, X):
        p = self.neighbours(X)
        p = p[p.weight > 0]
        W = p.groupby("row").weight.sum()
        M = (p.weight * p.m).groupby(p.row).sum() / W
        V = (p.weight * (p.sd ** 2 + p.m ** 2)).groupby(p.row).sum() / W - M ** 2
        mean = M.reindex(range(len(X))).to_numpy(float, copy=True)           # copies: pandas hands out read-only views
        var = V.clip(lower=0).reindex(range(len(X))).to_numpy(float, copy=True)
        none = np.isnan(mean)
        if none.any():                       # no analogue: the base metal's mean and spread, else all rows'
            metal = X["BaseMaterial"].astype(str).to_numpy()[none]
            fm = self.metal_.reindex(metal)
            mean[none] = fm.m.fillna(self.all_.m).to_numpy()
            var[none] = fm.v.fillna(self.all_.v).to_numpy()
        sd = np.maximum(np.sqrt(var), self.sd_floor_)
        return mean, mean - self.z * sd, mean + self.z * sd


# ================================================================================================ Gaussian process
class TanimotoGP(Model):
    """Gaussian process regression, conditioned for each query on the training rows nearest to it by the kernel.

    Kernel: s2 * Tanimoto(structure) * RBF(numeric conditions) * prod over categories (1 if equal, else rho).
      structure   Morgan bits, radius 2, 2048 bits, of the stereo-free parent
      numeric     log10 mM, temperature, log10 hours, log10 medium strength (M); standardised on the training rows,
                  a missing value set to the training mean (so it counts as matching a row at the mean); one length
                  scale for all
      categories  base metal (rho 0.1), medium family (0.5), method (0.7): a value on another metal says little,
                  one in another medium or by another method somewhat more (fixed, not fitted). A category a query
                  leaves empty (often the method) stands for the average over the training rows' levels, weighted by
                  their shares: the GP then predicts the mean over methods, exactly (a linear functional of the GP),
                  instead of a method unlike every training row's. A level the training rows lack counts as
                  unlike all.
    Mean: the weighted training mean. Noise: s2 * r / w per row (a row of weight w counts like w repeats).

    Hyperparameters: the length scale and r on grids by the marginal likelihood, s2 in closed form, on a subsample of
    at most max_rows rows (a 3,000 x 3,000 Cholesky per grid point takes about a second), drawn at random with the
    seed; rows weighted above the others (the target rows of the transfer mode) come first, up to half of it. (A
    subsample of whole compounds was tried: on the release it chose a shorter length scale and less noise and did
    slightly worse in the 5-fold cross-validation by paper: R2 0.154 against 0.179, intervals 1.53 against 1.40 IP
    wide at the same coverage.)
    Prediction: for each query the local_rows training rows with the highest kernel value (all rows are candidates;
    ties by row order), and the exact GP on those rows with the fitted hyperparameters. A measured compound on its
    own metal and medium brings its own rows and gets a small latent SD; a structure unlike every training compound
    gets about the prior SD sqrt(s2). Leaving out the farther rows can only make the latent SD larger than the GP on
    all rows would give, never smaller (and they would add little: their kernel values are small). On the release,
    128 rows give the same predictions as 512 within 0.003 IP (median) at a quarter of the time (about 3 ms a row).
    Interval: the predictive interval for a new measurement (latent variance + noise), normal."""
    name = "gp"
    feature_version = ("gp/2: Morgan bits r2 2048 of the stereo-free parent; log mM, T, log h, log medium M; "
                       "BaseMaterial, medium_family, Method (an empty one averaged over the levels); local GP on the "
                       "rows nearest by the kernel")
    uses = ("the structure, base metal, medium family, method, concentration, temperature, time and medium strength "
            "(not the pH, not the alloy)")
    interval = "predictive interval of the GP for a new measurement (latent variance + noise)"
    NUM = ["log_conc_mM", "Temperatue_Celsius", "log_duration_h", "log_medium_M"]
    RHO = {"BaseMaterial": 0.1, "medium_family": 0.5, "Method": 0.7}
    N_BITS = 2048
    BATCH_CELLS = 2_000_000          # queries per batch x training rows: bounds the memory of a batch
    MAX_T_KEYS = 8000                # up to this many training structures their Tanimoto matrix is kept in memory
    MISSING = ("", "(none)", "nan", "None")      # a query category not given
    NOT_GIVEN = -2                   # its code (-1: a level the training rows lack)

    def __init__(self, max_rows=3000, local_rows=128, noise_grid=(0.1, 0.3, 1.0, 3.0),
                 lengthscale_grid=(1.0, 2.0, 4.0), rho=None, level=0.9, seed=0):
        super().__init__(level, seed)
        self.max_rows, self.local_rows = int(max_rows), int(local_rows)
        if self.local_rows < 1:
            raise ValueError("local_rows must be at least 1")
        self.noise_grid, self.lengthscale_grid = tuple(noise_grid), tuple(lengthscale_grid)
        self.rho = dict(self.RHO if rho is None else rho)
        if not all(0 < r <= 1 for r in self.rho.values()):
            raise ValueError("every rho must lie in (0, 1]")

    def _kw(self):
        return {"max_rows": self.max_rows, "local_rows": self.local_rows, "noise_grid": self.noise_grid,
                "lengthscale_grid": self.lengthscale_grid, "rho": self.rho, **super()._kw()}

    def _inputs(self, X):
        key = feat.structure_key(X).to_numpy().astype(str)
        med = pd.to_numeric(X["medium_conc_M"], errors="coerce")
        num = np.column_stack([pd.to_numeric(X[c], errors="coerce").to_numpy(float) for c in self.NUM[:3]]
                              + [np.log10(med.where(med > 0)).to_numpy(float)])
        cats = {c: X[c].astype(str).to_numpy() for c in self.rho}
        return key, num, cats

    def _codes(self, cats, query=False) -> np.ndarray:
        """Category codes (rows x categories) of the training levels; -1 for a level the training rows lack; for
        query rows NOT_GIVEN for an empty one."""
        out = np.full((len(next(iter(cats.values()))), len(self.rho)), -1, np.int32)
        for j, c in enumerate(self.rho):
            lv = self.levels_[c]
            pos = np.clip(np.searchsorted(lv, cats[c]), 0, max(len(lv) - 1, 0))
            out[:, j] = np.where((len(lv) > 0) & (lv[pos] == cats[c]), pos, -1)
            if query:
                out[np.isin(cats[c], self.MISSING), j] = self.NOT_GIVEN
        return out

    def _subsample(self, w):
        """Rows for the hyperparameters: weighted-up rows first (up to half), the rest at random."""
        n = len(w)
        if n <= self.max_rows:
            return np.arange(n)
        rng = np.random.default_rng(self.seed)
        high = np.flatnonzero(w > w.min())
        first = rng.choice(high, min(len(high), self.max_rows // 2), replace=False) if len(high) else np.zeros(0, int)
        rest = np.setdiff1d(np.arange(n), first)
        return np.sort(np.concatenate([first, rng.choice(rest, self.max_rows - len(first), replace=False)]))

    def _kernel(self, Ts, Za, Zb, ca, cb, ell):
        """s2-free kernel between rows a and b: Ts (Tanimoto, a x b), Z (standardised numbers), c (codes)."""
        d2 = (Za ** 2).sum(-1)[..., :, None] + (Zb ** 2).sum(-1)[..., None, :] - 2 * Za @ np.swapaxes(Zb, -1, -2)
        K = Ts * np.exp(-0.5 / ell ** 2 * np.maximum(d2, 0))
        rho = list(self.rho.values())
        miss = np.zeros(K.shape, np.uint8)             # which categories differ, as bits; one lookup for the factor
        for j in range(len(rho)):
            miss |= (ca[..., :, None, j] != cb[..., None, :, j]).astype(np.uint8) << np.uint8(j)
        factor = np.array([np.prod([r for j, r in enumerate(rho) if b >> j & 1]) for b in range(2 ** len(rho))])
        return K * factor.astype(K.dtype)[miss]

    def _fit(self, X, y, w):
        from scipy.linalg import cho_factor, cho_solve
        w = np.ones(len(y)) if w is None else w
        key, num, cats = self._inputs(X)
        self.keys_, self.inv_ = np.unique(key, return_inverse=True)
        self.fps_ = feat.morgan(list(self.keys_), n_bits=self.N_BITS, counts=False)
        mu, sd = np.nanmean(num, 0), np.nanstd(num, 0)
        self.mu_ = np.where(np.isfinite(mu), mu, 0.0)
        self.sd_ = np.where((sd > 0) & np.isfinite(sd), sd, 1.0)
        self.Z_ = np.nan_to_num((num - self.mu_) / self.sd_, nan=0.0)
        self.levels_ = {c: np.unique(v) for c, v in cats.items()}
        self.C_ = self._codes(cats)
        self.shares_ = [np.bincount(self.C_[:, j], minlength=len(self.levels_[c])) / len(y)
                        for j, c in enumerate(self.rho)]
        self.mean_ = float((w * y).sum() / w.sum())
        self.yc_ = y - self.mean_
        self.wn_ = w / w.mean()
        # hyperparameters on the subsample
        pick = self._subsample(w)
        u, ui = np.unique(self.inv_[pick], return_inverse=True)
        T = feat.tanimoto(self.fps_[u], self.fps_[u]).astype(float)[ui][:, ui]
        Z, C, yc, wn = self.Z_[pick], self.C_[pick], self.yc_[pick], self.wn_[pick]
        n = len(pick)
        best = None
        for ell in self.lengthscale_grid:
            K0 = self._kernel(T, Z, Z, C, C, ell)
            for r in self.noise_grid:
                c = cho_factor(K0 + np.diag(r / wn + 1e-8), lower=True)
                s2 = max(float(yc @ cho_solve(c, yc)) / n, 1e-12)
                ll = -0.5 * n * np.log(s2) - np.log(np.diag(c[0])).sum() - 0.5 * n * (1 + np.log(2 * np.pi))
                if best is None or ll > best[0]:
                    best = (ll, ell, r, s2)
        self.loglik_, self.ell_, self.r_, self.s2_ = best
        self.hyper_rows_ = int(n)

    def local(self, X):
        """Per query row: the positions of the training rows the GP is conditioned on (rows x local_rows, highest
        kernel value first) and their kernel values (s2 * k). For showing what a GP prediction rests on."""
        return self._local(X, want_rows=True)[3:]

    def predict_parts(self, X):
        """(mean, latent SD, noise SD) per row: the latent SD is the GP's uncertainty about the mean value at these
        inputs (epistemic; small where the nearest rows by the kernel are many and close, about sqrt(s2) far from
        every row), the noise SD the scatter of one measurement around it (the same for every row of weight 1)."""
        mean, latent, noise = self._local(X)[:3]
        return mean, latent, noise

    def _local(self, X, want_rows=False):
        from scipy.linalg import cho_factor, cho_solve
        if self.info is None:
            raise RuntimeError(f"{self.name}: fit before predicting")
        X = X.reset_index(drop=True)
        key, num, cats = self._inputs(X)
        uq, qinv = np.unique(key, return_inverse=True)
        Tq = feat.tanimoto(feat.morgan(list(uq), n_bits=self.N_BITS, counts=False), self.fps_)
        Zq = np.nan_to_num((num - self.mu_) / self.sd_, nan=0.0)
        Cq = self._codes(cats, query=True)
        rho = list(self.rho.values())
        # a category not given: the average over the levels by their shares (factor per training level, and the
        # prior variance of the averaged value)
        avg = [(p + (1 - p) * r) for p, r in zip(self.shares_, rho)]
        avg_var = [float((p ** 2).sum() + (1 - (p ** 2).sum()) * r) for p, r in zip(self.shares_, rho)]
        # identical query inputs are solved once
        U, back = np.unique(np.column_stack([qinv, Cq, Zq]), axis=0, return_inverse=True)
        back = np.asarray(back).ravel()
        uqi, uC, uZ = U[:, 0].astype(int), U[:, 1:1 + Cq.shape[1]].astype(np.int32), U[:, 1 + Cq.shape[1]:]
        N, M = len(self.yc_), min(self.local_rows, len(self.yc_))
        mean, latent, prior = np.empty(len(U)), np.empty(len(U)), np.full(len(U), self.s2_)
        rows_out, k_out = (np.empty((len(U), M), int), np.empty((len(U), M))) if want_rows else (None, None)
        B = max(1, min(256, self.BATCH_CELLS // max(N, 1)))
        Tall = self._tanimoto_all()
        Z32 = self.Z_.astype(np.float32)
        for a in range(0, len(U), B):
            s = slice(a, a + B)
            # kernel with every training row in single precision (to pick the rows; twice as fast), then the GP on
            # the picked rows in double precision
            Kq = self._kernel(Tq[uqi[s]][:, self.inv_], uZ[s].astype(np.float32), Z32, uC[s], self.C_, self.ell_)
            for j, r in enumerate(rho):                   # not given: counted as unlike all (r) above; average instead
                m = uC[s][:, j] == self.NOT_GIVEN
                if m.any():
                    Kq[m] *= (avg[j] / r).astype(np.float32)[self.C_[:, j]]
                    prior[s][m] *= avg_var[j]
            S = self._top(Kq, M)                                          # (b, M) training rows
            kS = self.s2_ * np.take_along_axis(Kq, S, 1).astype(float)
            ks = self.inv_[S]
            if Tall is not None:
                TSS = Tall[ks[:, :, None], ks[:, None, :]].astype(float)
            else:                                          # many structures: Tanimoto per local set
                TSS = np.empty(S.shape + (M,))
                for b, kb in enumerate(ks):
                    u, pos = np.unique(kb, return_inverse=True)
                    TSS[b] = feat.tanimoto(self.fps_[u], self.fps_[u])[pos][:, pos]
            KSS = self.s2_ * self._kernel(TSS, self.Z_[S], self.Z_[S], self.C_[S], self.C_[S], self.ell_)
            idx = np.arange(M)
            KSS[:, idx, idx] += self.s2_ * (self.r_ / self.wn_[S] + 1e-8)
            rhs = np.stack([self.yc_[S], kS], -1)
            sol = np.stack([cho_solve(cho_factor(KSS[b], lower=True, check_finite=False), rhs[b], check_finite=False)
                            for b in range(len(KSS))])            # a loop of Cholesky: 8x faster than a batched solve
            mean[s] = self.mean_ + np.einsum("bm,bm->b", kS, sol[..., 0])
            latent[s] = np.maximum(prior[s] - np.einsum("bm,bm->b", kS, sol[..., 1]), 0.0)
            if want_rows:
                rows_out[s], k_out[s] = S, kS
        noise = np.full(len(X), np.sqrt(self.s2_ * self.r_))
        if want_rows:
            return mean[back], np.sqrt(latent[back]), noise, rows_out[back], k_out[back]
        return mean[back], np.sqrt(latent[back]), noise

    def _tanimoto_all(self):
        """Tanimoto among all training structures (float32), computed at the first prediction and kept in memory
        but not stored (81 MB for the 4,500 structures of the release); None above MAX_T_KEYS structures."""
        if len(self.keys_) > self.MAX_T_KEYS:
            return None
        if getattr(self, "_T", None) is None:
            self._T = feat.tanimoto(self.fps_, self.fps_)
        return self._T

    def __getstate__(self):
        state = dict(self.__dict__)
        state.pop("_T", None)
        return state

    @staticmethod
    def _top(K, M):
        """Per row the positions of the M largest values, largest first, ties by position (deterministic)."""
        N = K.shape[1]
        if M >= N:
            return np.argsort(-K, axis=1, kind="stable")
        kth = np.partition(K, N - M, axis=1)[:, N - M][:, None]
        gt = K > kth
        need = M - gt.sum(1, keepdims=True)
        eq = (K == kth) & (np.cumsum(K == kth, axis=1) <= need)
        S = np.nonzero(gt | eq)[1].reshape(len(K), M)
        order = np.argsort(-np.take_along_axis(K, S, 1), axis=1, kind="stable")
        return np.take_along_axis(S, order, 1)

    def _predict(self, X):
        mean, latent, noise = self.predict_parts(X)
        sd = np.sqrt(latent ** 2 + noise ** 2)
        return mean, mean - self.z * sd, mean + self.z * sd

    @property
    def params(self):
        out = self._kw()
        if getattr(self, "ell_", None) is not None:
            out.update(fitted={"lengthscale": self.ell_, "noise_ratio": self.r_, "signal_var": self.s2_,
                               "hyperparameter_rows": self.hyper_rows_, "training_rows": int(len(self.yc_))})
        return out


# ================================================================================================ registry
MODELS = {
    "compact": lambda **kw: LGBMModel("compact", **kw),
    "lgbm_fp": lambda **kw: LGBMModel("fp", **kw),
    "cond": lambda **kw: LGBMModel("cond", **kw),
    "rf": lambda **kw: RandomForestModel(**kw),
    "knn": lambda **kw: TanimotoKNN(**kw),
    "gp": lambda **kw: TanimotoGP(**kw),
}


def make(name: str, **kw) -> Model:
    """A model by its name (MODELS), with settings."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    return MODELS[name](**kw)
