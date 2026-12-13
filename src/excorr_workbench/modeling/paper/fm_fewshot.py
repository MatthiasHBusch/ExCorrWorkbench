"""Frozen copy of experiments/fm_fewshot.py of the ExCorr 2.0 release (build f51ccae9a5cf):
weights and support_share, the row weights of the transfer model pooled_w
(pool = rows of all other classes, support = the target class's rows, weighted up).

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

fm_fewshot.py is a script that runs when imported; only these two pure functions are copied.
"""
import numpy as np


def weights(n_pool, n_sup, share=None):
    """Row weights for pool + support. Without `share`: the support weighted up to a quarter of the total weight,
    capped at 50 per row (pooled_w, as before). With `share`: the support gets exactly that share of the total weight
    (same_metal_w, other_metal_w get the share pooled_w has, so the decomposition compares pools, not weights)."""
    w = np.ones(n_pool + n_sup)
    w[n_pool:] = (min(50.0, max(1.0, n_pool / (3.0 * n_sup))) if share is None
                  else share / (1.0 - share) * n_pool / n_sup)
    return w


def support_share(n_pool, n_sup):
    """The support's share of the total weight under weights(n_pool, n_sup)."""
    w = min(50.0, max(1.0, n_pool / (3.0 * n_sup)))
    return w * n_sup / (w * n_sup + n_pool)
