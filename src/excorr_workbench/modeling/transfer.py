"""The transfer model of the paper as a mode for any model: train on the pool (all other rows) plus the target rows
(the test system: a base metal, an alloy family, a medium ...), the target rows weighted up.

Paper rule (fm_fewshot.pooled_w, the default): every target row weighs  min(50, max(1, n_pool / (3 n_target))),
every pool row 1. The target then holds a quarter of the total weight, unless the cap of 50 per row or the floor of
1 applies (many pool rows and few target rows: less than a quarter; many target rows: more).

Adjustable, one of:
    share   the target's share of the total weight, exactly: 0 = pool only (target rows weigh 0), 0.25 = the paper's
            share where its rule is not capped, 1 = target only (pool rows weigh 0)
    factor  the weight of one target row (pool rows weigh 1)
plus own_factor: the user's own results (target rows marked `own`) count own_factor times a target row of ExCorr.
With `share` the target's share stays exact and own_factor shifts weight inside the target; with the paper rule or
`factor` an own row simply weighs own_factor times a target row.

target_weights() and target_share() are pure functions; Transfer wraps a model.
"""
import numpy as np
import pandas as pd

from . import rows as rowsmod
from .models import Model
from .paper import fm_fewshot


def paper_target_weight(n_pool: int, n_target: int) -> float:
    """Weight of one target row under the paper's rule (fm_fewshot.weights without share)."""
    if n_target <= 0:
        return 1.0
    return float(fm_fewshot.weights(int(n_pool), int(n_target))[-1])


def target_weights(is_target, share=None, factor=None, own=None, own_factor=1.0) -> np.ndarray:
    """Row weights for pool + target rows (aligned with is_target). Default: the paper's rule. See the module
    docstring for share, factor and own_factor. Edge cases: no target row -> all weights 1; no pool row -> the
    target rows weigh 1 (times own_factor), whatever share says."""
    t = np.asarray(is_target, bool)
    own = np.zeros(len(t), bool) if own is None else np.asarray(own, bool)
    if len(own) != len(t):
        raise ValueError("own must have one value per row")
    if (own & ~t).any():
        raise ValueError("own results must be target rows")
    if share is not None and factor is not None:
        raise ValueError("give either share or factor, not both")
    own_factor = float(own_factor)
    if not np.isfinite(own_factor) or own_factor < 0:
        raise ValueError("own_factor must be >= 0")
    n_t, n_p = int(t.sum()), int((~t).sum())
    w = np.ones(len(t))
    if n_t == 0:
        return w
    rel = np.where(own, own_factor, 1.0)          # weight of a target row relative to an ExCorr target row
    if share is None:
        if factor is None:
            wt = paper_target_weight(n_p, n_t)
        else:
            wt = float(factor)
            if not np.isfinite(wt) or wt < 0:
                raise ValueError("factor must be >= 0")
        w[t] = wt * rel[t]
        return w
    s = float(share)
    if not 0 <= s <= 1:
        raise ValueError("share must lie between 0 and 1")
    if n_p == 0:
        w[t] = rel[t]
    elif s == 1:
        w[~t] = 0.0
        w[t] = rel[t]
    elif rel[t].sum() > 0:
        # the target block weighs s / (1 - s) times the pool (fm_fewshot.weights with share), spread over the target
        # rows in proportion to rel
        w[t] = rel[t] * (s / (1 - s) * n_p / rel[t].sum())
    else:
        w[t] = 0.0
    return w


def target_share(weights, is_target) -> float:
    """Share of the total weight on the target rows."""
    w, t = np.asarray(weights, float), np.asarray(is_target, bool)
    return float(w[t].sum() / w.sum()) if w.sum() > 0 else float("nan")


class Transfer(Model):
    """Any model in the transfer mode. fit(X, y) takes pool and target rows together; the target rows are those
    matching `target` ({column: value or list}, as rows.mask); a boolean column `own_column` marks the user's own
    results (optional). The weights of target_weights() are multiplied with a given sample_weight and passed to the
    model; rows of weight 0 are left out. Predictions are the wrapped model's. info adds what the weights were."""

    def __init__(self, base: Model, target: dict, share=None, factor=None, own_factor=1.0, own_column="own_result"):
        super().__init__(base.level, base.seed)
        self.base, self.target = base, dict(target)
        self.share, self.factor, self.own_factor, self.own_column = share, factor, float(own_factor), own_column
        self.name = f"{base.name}+transfer"
        self.feature_version = base.feature_version
        self.interval = base.interval
        self.uses = base.uses

    def _kw(self):
        return {"base": self.base.clone(), "target": self.target, "share": self.share, "factor": self.factor,
                "own_factor": self.own_factor, "own_column": self.own_column}

    def with_seed(self, seed):
        return Transfer(**{**self._kw(), "base": self.base.with_seed(seed)})

    @property
    def params(self):
        rule = "share" if self.share is not None else "factor" if self.factor is not None else "paper (fm_fewshot.pooled_w)"
        return {"base": self.base.name, "base_params": self.base.params, "target": self.target, "rule": rule,
                "share": self.share, "factor": self.factor, "own_factor": self.own_factor}

    def weights(self, X: pd.DataFrame, sample_weight=None):
        """(weights, target mask, own mask) for the rows of X."""
        t = rowsmod.mask(X, self.target)
        own = (X[self.own_column].fillna(False).astype(bool).to_numpy() if self.own_column in X.columns
               else np.zeros(len(X), bool))
        w = target_weights(t, self.share, self.factor, own, self.own_factor)
        if sample_weight is not None:
            w = w * np.asarray(sample_weight, float)
        return w, t, own

    def fit(self, X, y, sample_weight=None):
        X = X.reset_index(drop=True)
        w, t, own = self.weights(X, sample_weight)
        self.base.fit(X, y, sample_weight=w)
        ex = t & ~own
        self.info = {**self.base.info, "model": self.name, "params": self.params,
                     "transfer": {"target_rows": int(t.sum()), "own_rows": int(own.sum()), "pool_rows": int((~t).sum()),
                                  "target_row_weight": float(np.median(w[ex])) if ex.any() else None,
                                  "target_share": target_share(w, t)}}
        return self

    def predict(self, X):
        if self.info is None:
            raise RuntimeError(f"{self.name}: fit before predict")
        return self.base.predict(X)
