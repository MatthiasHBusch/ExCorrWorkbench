"""Frozen copy of experiments/split.py of the ExCorr 2.0 release (build f51ccae9a5cf):
the 10 steel test papers of the paper (test_papers) and the masks of the rows they
block (masks: test, blocked = every row of their paper groups, dev = not blocked, dev_newcomp, seen),
test_compound_rows, dev_folds.

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

The list of test papers is data, not a rule: 10 of the 21 papers that passed the paper's rule, drawn at random and
then fixed (column `draw` of the file). It is kept as a copy of the release's experiments/results/fs_steel_papers.csv;
tests/test_modeling_paper.py checks that the copy equals it byte for byte.
"""
import pathlib

import numpy as np
import pandas as pd

from . import fam, rankm        # WORKBENCH: relative imports (RESULTS of data.py is not needed)
from .models import group_folds

# WORKBENCH: the experiments read results/fs_steel_papers.csv of their folder; here a verbatim copy shipped with the
# package (fs_steel_papers.csv beside this module; source and hash in fs_steel_papers.SOURCE.txt)
TEST_FILE = pathlib.Path(__file__).with_name("fs_steel_papers.csv")

N_TEST_PAPERS = 10            # the ten steel test papers
N_TEST_ROWS = 684             # they hold 684 rows, 603 of them in cells with >= 2 compounds


def test_papers():
    t = pd.read_csv(TEST_FILE)
    t = t[t.test.astype(str).str.lower() == "true"]
    assert len(t) == N_TEST_PAPERS, "fs_steel_papers.csv: expected the 10 test papers"
    return t[["paper"]].astype(str).reset_index(drop=True)


def masks(d, check=True):
    tp = test_papers()
    paper = rankm.paper_key(d).astype(str).to_numpy()
    G = fam.family_of(d)
    is_tp = np.isin(paper, tp.paper.to_numpy())
    test = is_tp & (G == "steel")
    pg = d.paper_group.astype(str).to_numpy()
    blocked = np.isin(pg, np.unique(pg[is_tp]))
    if check:
        assert test.sum() == N_TEST_ROWS, f"split.masks: {test.sum()} test rows, expected {N_TEST_ROWS}"
        assert len(np.unique(paper[test])) == N_TEST_PAPERS
    out = {"test": test, "blocked": blocked, "dev": ~blocked, "paper": paper, "family": G}
    tc = test_compound_rows(d.compound, d.inchikey_skeleton, d, out)
    out["dev_newcomp"] = out["dev"] & ~tc
    c, k = d.compound.astype(str).to_numpy(), d.inchikey_skeleton.astype(str).to_numpy()
    dv = out["dev"]
    out["seen"] = test & (np.isin(c, np.unique(c[dv])) | np.isin(k, np.unique(k[dv])))
    return out


def test_compound_rows(compound, skeleton, d, m):
    """Rows (of any frame, given its compound keys and InChIKey skeletons) that hold a compound of the test rows of d:
    same compound key or same skeleton (a salt and its parent count as one compound)."""
    c, k = d.compound.astype(str).to_numpy(), d.inchikey_skeleton.astype(str).to_numpy()
    tc, tk = set(c[m["test"]]) - {"", "nan"}, set(k[m["test"]]) - {"", "nan"}
    return (np.isin(np.asarray(compound).astype(str), list(tc)) | np.isin(np.asarray(skeleton).astype(str), list(tk)))


def dev_folds(d, k=5, seed=0, groups=None, dev=None):
    dev = masks(d)["dev"] if dev is None else dev
    g = d.paper_group.astype(str).to_numpy() if groups is None else np.asarray(groups).astype(str)
    f = np.full(len(d), -2)
    f[dev] = group_folds(g[dev], k, seed)
    return f
