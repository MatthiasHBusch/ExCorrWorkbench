"""Frozen copy of experiments/rankm.py of the ExCorr 2.0 release (build f51ccae9a5cf):
paper_key (the paper of a row) and cell_key (the cell of identical conditions).

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: rank_scores, pair_scores, size_inputs, spearman (the paper's earlier order scores; the
standard scorer is score.CellScorer).
"""
import numpy as np


def paper_key(d):
    ref = d.References.fillna("").astype(str)
    doi = d.DOI.fillna("").astype(str)
    doi = doi.where(doi.str.contains("/", regex=False), "")
    return doi.where(doi != "", ("ref:" + ref).where(ref != "", "noref:" + d.source_block.astype(str)))


def cell_key(d, paper=None):
    paper = paper_key(d) if paper is None else paper
    conc = (d.conc_value.astype(str) + " " + d.conc_unit.astype(str)).where(d.conc_value.astype(str) != "")
    conc = conc.fillna(("mM " + d.conc_mM.map("{:.3g}".format)).where(d.conc_mM.notna()))
    conc = conc.fillna(("ppm " + d.conc_ppm.map("{:.3g}".format)).where(d.conc_ppm.notna()))
    cell = d.assign(P=paper, T=d.Temperatue_Celsius.round(0), M=d.medium_conc_M.round(4), ck=conc).groupby(
        ["P", "Alloy", *[c for c in ("alloy_group", "alloy_family") if c in d.columns][:1], "AggressiveComponent", "M", "Method", "T", "ck"],
        dropna=False, observed=True,
        sort=False).ngroup().to_numpy()
    return np.where(conc.notna().to_numpy(), cell, -1)
