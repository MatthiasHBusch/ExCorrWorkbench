"""Papers held out of an evaluation (never of a model fitted for use: a prediction trains on every
row).

    steel-test     the paper's 10 steel test papers (paper/split.py with its list fs_steel_papers.csv, a copy of the
                   release's experiments/results/fs_steel_papers.csv, build f51ccae9a5cf): every row of their paper groups, in any family, is left
                   out, as the paper's split.masks "blocked" (703 rows on that build, 684 of them the steel test rows)
    a DOI file     one DOI (or paper key, as rankm.paper_key gives it) per line; empty lines and lines starting with
                   "#" are skipped; "https://doi.org/" and "doi:" prefixes and case are ignored. Every row of the paper
                   groups of the listed papers is left out, as for the steel test papers.

Holding out a paper's group (not only the paper) keeps papers that the build links to it (repeats) out as well.
No value is filtered: the rows of a held-out paper go whatever their efficiency, and nothing else goes.
"""
import pathlib
import re

import numpy as np
import pandas as pd

from .paper import rankm, split
from .vendored import guard

NAMES = ("steel-test",)


def _groups_of(d: pd.DataFrame, listed: np.ndarray) -> np.ndarray:
    """Every row of the paper groups of the listed rows."""
    pg = d["paper_group"].astype(str).to_numpy()
    return np.isin(pg, np.unique(pg[listed]))


def steel_test(d: pd.DataFrame) -> np.ndarray:
    """Rows of the paper groups of the paper's 10 steel test papers (split.masks "blocked")."""
    with guard("the steel test papers (the paper's split.masks)"):
        return split.masks(d, check=False)["blocked"]


def normalise_key(text: str) -> str:
    s = text.strip().lower()
    s = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", s)
    return s


def read_keys(path) -> list[str]:
    keys = []
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            keys.append(normalise_key(s))
    return keys


def from_keys(d: pd.DataFrame, keys) -> np.ndarray:
    """Rows of the paper groups of the papers whose key (DOI, else reference) is in `keys`."""
    want = {normalise_key(k) for k in keys}
    pk = rankm.paper_key(d).astype(str).str.lower().to_numpy()
    return _groups_of(d, np.isin(pk, list(want)))


def apply(d: pd.DataFrame, name: str | None = None, dois=None) -> tuple[pd.DataFrame, dict]:
    """d without the held-out rows (index reset, attrs kept), and what was held out. name: "steel-test" or None;
    dois: path of a DOI file, or None."""
    out = np.zeros(len(d), bool)
    info = {}
    pk = rankm.paper_key(d).astype(str).str.lower()
    if name:
        if name not in NAMES:
            raise ValueError(f"unknown holdout {name!r}; known: {', '.join(NAMES)}")
        m = steel_test(d)
        with guard("the steel test papers (the paper's split.test_papers)"):
            tp = set(split.test_papers().paper.str.lower())
        info["steel-test"] = {"papers_listed": len(tp), "papers_found": int(pk[pk.isin(tp)].nunique()),
                              "rows": int(m.sum())}
        out |= m
    if dois:
        keys = set(read_keys(dois))
        m = from_keys(d, keys)
        info["dois"] = {"file": str(dois), "papers_listed": len(keys), "papers_found": int(pk[pk.isin(keys)].nunique()),
                        "rows": int(m.sum())}
        out |= m
    kept = d[~out].reset_index(drop=True)
    kept.attrs.update(d.attrs, holdout={**info, "rows_removed": int(out.sum())})
    return kept, {**info, "rows_removed": int(out.sum())}
