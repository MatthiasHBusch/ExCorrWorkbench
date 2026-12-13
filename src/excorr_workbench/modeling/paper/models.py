"""Frozen copy of experiments/models.py of the ExCorr 2.0 release (build f51ccae9a5cf):
the LightGBM settings of the paper (LGBM), group_folds (the grouped folds) and
fit_predict.

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: the tuned LightGBM (lgbm_settings, lgbm_inner_tuned), cv_predict, scores, Metrics, summarise.
"""
import os
import warnings

import numpy as np
import pandas as pd

LGBM = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=10, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.3, reg_lambda=1.0, verbose=-1, n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))

# group_folds: a partition is accepted when (largest fold - smallest fold) / mean fold size <= MAX_SPREAD (in rows)
MAX_SPREAD = 0.25

FOLD_TRIES = 500


def _assign(n, order, k):
    """Groups in `order` (indices into the sizes n), each to the fold with the fewest rows so far."""
    load, fold = [0] * k, np.empty(len(n), dtype=int)
    for i in order:
        j = load.index(min(load))
        fold[i] = j
        load[j] += int(n[i])
    return fold, np.asarray(load, float)


def group_folds(groups, k=5, seed=0):
    """Fold number (0..k-1) per row; all rows of a group go to one fold.

    Random assignment: the groups are put in a random order and each goes to the fold
    with the fewest rows so far. A partition whose fold sizes differ too much ((largest - smallest) / mean fold size
    above MAX_SPREAD = 0.25) is rejected and a new order is drawn; after FOLD_TRIES draws the most even one is kept
    (with a warning). Finally the fold labels are permuted at random, so fold 0 is not the fold of the first group.
    The groups are not sorted by size before the assignment, so large groups do not land in the same fold in every
    repetition. The same (groups, k, seed) gives the same folds; the group names are
    sorted first, so the result does not depend on the row order."""
    g = pd.Series(np.asarray(groups, dtype=object)).astype(str)
    sizes = g.value_counts().sort_index()
    n = sizes.to_numpy()
    rng = np.random.default_rng(seed)
    best, best_spread = None, np.inf
    for _ in range(FOLD_TRIES):
        fold, load = _assign(n, rng.permutation(len(n)), k)
        spread = (load.max() - load.min()) / load.mean()
        if spread < best_spread:
            best, best_spread = fold, spread
        if spread <= MAX_SPREAD:
            break
    if best_spread > MAX_SPREAD:
        warnings.warn(f"group_folds: no partition within the size rule in {FOLD_TRIES} draws; spread {best_spread:.2f} "
                      f"(largest group {n.max()} of {n.sum()} rows, k {k})")
    relabel = rng.permutation(k)
    return g.map(dict(zip(sizes.index, relabel[best]))).to_numpy().astype(int)


def fit_predict(Xtr, ytr, Xte, model="lgbm", seed=0, params=None):
    if model == "lgbm":
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**dict(LGBM, **(params or {})), random_state=seed)
        m.fit(Xtr, ytr)
        return m.predict(Xte)
    if model == "mean":
        return np.full(len(Xte), float(np.mean(ytr)))
    raise ValueError(model)
