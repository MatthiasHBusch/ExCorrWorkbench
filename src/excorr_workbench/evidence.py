"""Evidence in the form the agent gets it: rows with their source in a compact form, the
measurements of a compound summarised, and the ranking of compounds inside cells.

A cell is a set of rows that one paper measured under identical conditions, as the paper's scorer defines it
(experiments/score.py of the release, with rankm.cell_key): the same paper, alloy, alloy family, medium and its strength, method,
temperature (to 1 degree C) and concentration as printed. Rows without a concentration are in no cell. A cell is
compared when it holds at least two different compounds (compound = `compound_key`, else `inchikey_skeleton`).
Inside a cell, the blank, the specimen, the laboratory and the way the efficiency was computed are the same, so the
order of the compounds says more than a comparison of values from different papers (half of the variance of the
efficiencies lies between papers).
"""
import threading
import weakref

import numpy as np
import pandas as pd

from . import scale
from .data import STRUCT, Dataset, py
from .search import _bool, _col, paper_key

ROW_COLUMNS = ["sample_id", "compound", "inchikey", "metal", "alloy", "medium", "conc", "T_C", "time_h", "pH", "method",
               "IP", "IE", "DOI", "locator", "flags"]
RANK_COLUMNS = ["rank", "compound", "inchikey", "IP", "IE", "n_rows", "sample_ids", "locator"]
CELL_DEFINITION = ("A cell holds the rows of one paper with the same alloy, alloy family, medium and its strength, "
                   "method, temperature (to 1 degree C) and concentration as printed (the definition of the paper's "
                   "scorer, score.py). Rows without a concentration are in no cell. Only cells with at least two "
                   "different compounds (by compound_key) are compared. Compounds are ranked by IP, as in the paper; "
                   "several rows of one compound in a cell (for example other immersion times) are averaged on the IP "
                   "scale, and their IE values are listed.")


def _short(text, n: int) -> str:
    text = "" if text is None else str(text)
    return text if len(text) <= n else text[: n - 1] + "…"


def _num(v, digits: int = 4):
    v = py(v)
    if isinstance(v, float):
        return int(round(v)) if digits == 0 else round(v, digits)
    return v


class Frame:
    """Per-dataset arrays the evidence functions need: paper, compound and cell of every row (built once), and the
    columns as plain numpy arrays (built on first use): reading single cells from pandas' Arrow-backed strings costs
    milliseconds each, from a numpy array nothing."""

    def __init__(self, ds: Dataset):
        df = ds.df
        self.df = df
        self._txt, self._numc = {}, {}
        self._lock = threading.Lock()
        self.paper = paper_key(df)
        ck = _col(df, "compound_key").to_numpy(object)
        skel = _col(df, "inchikey_skeleton").to_numpy(object)
        ik = _col(df, "inchikey").to_numpy(object)
        smiles = _col(df, STRUCT).to_numpy(object)
        fallback = np.where(skel != "", skel, np.array([x[:14] for x in ik], object))
        comp = np.where(ck != "", ck, fallback)
        self.compound = np.where(comp != "", comp, np.where(smiles != "", "smiles:" + smiles.astype(str), "")).astype(object)
        self.ie = pd.to_numeric(df["IE"], errors="coerce").to_numpy(float)
        self.ip = scale.ip_of(self.ie)
        self.conc = self._conc_key(df)
        self.cell = self._cell(df)
        self.doi_low = _col(df, "DOI").str.lower().to_numpy(object)
        self.ok = _bool(df, "value_ok", True)
        self.in_df = _bool(df, "default_filter", False)

    def txt(self, col: str) -> np.ndarray:
        """A text column as an object array of str ('' where missing or where the build lacks it)."""
        a = self._txt.get(col)
        if a is None:
            with self._lock:
                a = self._txt[col] = _col(self.df, col).to_numpy(object)
        return a

    def num(self, col: str) -> np.ndarray:
        a = self._numc.get(col)
        if a is None:
            with self._lock:
                a = self._numc[col] = (pd.to_numeric(self.df[col], errors="coerce").to_numpy(float)
                                       if col in self.df.columns else np.full(len(self.df), np.nan))
        return a

    @staticmethod
    def _conc_key(df) -> np.ndarray:
        """The concentration as printed (value and unit), else mM, else ppm; None = no concentration (rankm.cell_key)."""
        value, unit = _col(df, "conc_value"), _col(df, "conc_unit")
        conc = (value + " " + unit).where(value != "")
        for col, label in (("conc_mM", "mM "), ("conc_ppm", "ppm ")):
            if col in df.columns:
                v = pd.to_numeric(df[col], errors="coerce")
                conc = conc.fillna((label + v.map("{:.3g}".format)).where(v.notna()))
        return conc.to_numpy(object)

    def _cell(self, df) -> np.ndarray:
        fam = "alloy_group" if "alloy_group" in df.columns else "alloy_family"
        key = pd.DataFrame({
            "P": self.paper, "Alloy": _col(df, "Alloy").to_numpy(object), "fam": _col(df, fam).to_numpy(object),
            "Agg": _col(df, "AggressiveComponent").to_numpy(object),
            "M": pd.to_numeric(df["medium_conc_M"], errors="coerce").round(4).to_numpy(float),
            "Method": _col(df, "Method").to_numpy(object),
            "T": pd.to_numeric(df["Temperatue_Celsius"], errors="coerce").round(0).to_numpy(float),
            "ck": self.conc})
        cell = key.groupby(list(key.columns), dropna=False, sort=False).ngroup().to_numpy()
        return np.where(pd.notna(self.conc), cell, -1)


_FRAMES: "weakref.WeakKeyDictionary[Dataset, Frame]" = weakref.WeakKeyDictionary()
_LOCK = threading.Lock()


def frame(ds: Dataset) -> Frame:
    with _LOCK:
        f = _FRAMES.get(ds)
        if f is None:
            f = _FRAMES[ds] = Frame(ds)
        return f


# ---------------------------------------------------------------------- rows
def conc_text(fr: Frame, i: int) -> str:
    """The concentration as printed, else the converted mM value."""
    value = fr.txt("conc_value")[i]
    if value:
        return f"{value} {fr.txt('conc_unit')[i]}".strip()
    mm = fr.num("conc_mM")[i]
    return "" if np.isnan(mm) else f"{mm:g} mM"


def flags_text(fr: Frame, i: int) -> str:
    """The marks of a row a reader should see beside its value, in one short string."""
    out = []
    if not fr.ok[i]:
        out.append(f"NOT A VALID VALUE (verdict {fr.txt('verdict')[i] or '?'})")
    elif not fr.in_df[i]:
        how = "/".join(x for x in (fr.txt("application")[i], fr.txt("substrate_kind")[i]) if x)
        out.append(f"outside the default filter ({how})")
    tokens = [t for t in fr.txt("scope_flags")[i].split(";") if t]
    inconsistent = fr.txt("paper_inconsistent")[i]
    out += [t for t in tokens if not (t == "paper_inconsistent" and inconsistent)]
    if fr.txt("value_from_figure")[i] == "yes" and "value_from_figure" not in tokens:
        out.append("value_from_figure")
    if inconsistent:
        out.append("paper_inconsistent: " + _short(inconsistent, 160))
    if fr.txt("inferred_fields")[i]:
        out.append("inferred: " + fr.txt("inferred_fields")[i])
    if fr.txt("repeats_values_of")[i]:
        out.append("repeats values of " + fr.txt("repeats_values_of")[i])
    return _short("; ".join(out), 400)


def source_text(fr: Frame, i: int) -> str:
    """The DOI, else the reference text: every value carries where it comes from."""
    doi = fr.txt("DOI")[i]
    if "/" in doi:
        return doi
    ref = fr.txt("References")[i]
    return ("ref: " + _short(ref, 100)) if ref else (doi or "no source given")


def compact_row(fr: Frame, i: int) -> list:
    """One row in the order of ROW_COLUMNS: what was measured, the value, and where it stands in its source."""
    t, n = fr.txt, fr.num
    return [t("sample_id")[i], _short(t("IUPAC")[i], 80), t("inchikey")[i] or None, t("BaseMaterial")[i],
            _short(t("Alloy")[i], 40), _short(t("AggressiveComponent")[i], 60), conc_text(fr, i),
            _num(n("Temperatue_Celsius")[i], 1), _num(n("duration_h")[i], 3), _num(n("pH")[i], 2), t("Method")[i],
            _num(fr.ip[i], 3), _num(fr.ie[i], 2), source_text(fr, i), _short(t("locator")[i], 140), flags_text(fr, i)]


def rows_table(ds: Dataset, idx) -> dict:
    fr = frame(ds)
    return {"columns": ROW_COLUMNS, "rows": [compact_row(fr, int(i)) for i in idx]}


# ---------------------------------------------------------------------- summaries
SUMMARY_COLUMNS = ["value", "n", "papers", "IP_median", "IP_min", "IP_max", "IE_median", "IE_min", "IE_max"]


def summary(ds: Dataset, idx: np.ndarray, col: str, top: int = 12) -> list:
    """Rows grouped by one column: count, papers, median and range of IP and of IE; the largest groups first."""
    if len(idx) == 0 or col not in ds.df.columns:
        return []
    fr = frame(ds)
    t = pd.DataFrame({"v": fr.txt(col)[idx], "p": fr.paper[idx], "ip": fr.ip[idx], "ie": fr.ie[idx]})
    g = t.groupby("v", sort=False)
    s = pd.DataFrame({"n": g.size(), "papers": g["p"].nunique(),
                      "pmed": g["ip"].median(), "plo": g["ip"].min(), "phi": g["ip"].max(),
                      "med": g["ie"].median(), "lo": g["ie"].min(), "hi": g["ie"].max()}
                     ).reset_index().sort_values(["n", "v"], ascending=[False, True])
    out = [[r.v or "(empty)", int(r.n), int(r.papers), _num(r.pmed, 2), _num(r.plo, 2), _num(r.phi, 2),
            _num(r.med, 1), _num(r.lo, 1), _num(r.hi, 1)] for r in s.head(top).itertuples()]
    if len(s) > top:
        rest = s.iloc[top:]
        out.append([f"({len(rest)} more)", int(rest.n.sum())] + [None] * 7)
    return out


# ---------------------------------------------------------------------- cells
def _ranks(values: list[float]) -> list[int]:
    """Competition ranks, highest value first (1, 2, 2, 4)."""
    return [1 + sum(1 for w in values if w > v) for v in values]


def compare_in_cells(ds: Dataset, rows: np.ndarray, focus: set | None = None, doi: str | None = None,
                     min_compounds: int = 2, max_cells: int = 20, max_per_cell: int = 12) -> dict:
    """Cells among the selected rows (boolean mask `rows`) and the ranking of the compounds inside each.

    focus: compound ids (compound_key, as in Frame.compound): only cells that hold one of them, with a summary of how
    it ranks. doi: only cells of that paper (exact DOI, else a part of it)."""
    fr = frame(ds)
    min_compounds = max(2, int(min_compounds))
    sel = np.asarray(rows, bool) & (fr.cell >= 0) & np.isfinite(fr.ie) & (fr.compound != "")
    out = {"definition": CELL_DEFINITION}
    if doi:
        d = doi.strip().lower()
        for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
            if d.startswith(prefix):
                d = d[len(prefix):]
        exact = fr.doi_low == d
        if not exact.any():
            exact = np.array([d in x for x in fr.doi_low], bool) if d else exact
            if exact.any():
                found = sorted(set(fr.doi_low[exact]))
                out["doi_matched"] = found[:10]
        sel &= exact
        out["paper_rows_selected"] = int((np.asarray(rows, bool) & exact).sum())
    idx = np.flatnonzero(sel)
    # ranked on IP, as the paper's scorer does: an average of several rows is then an average of IPs
    t = pd.DataFrame({"i": idx, "cell": fr.cell[idx], "c": fr.compound[idx], "ip": fr.ip[idx], "ie": fr.ie[idx]})
    ncomp = t.groupby("cell")["c"].nunique()
    good = ncomp[ncomp >= min_compounds].index
    t = t[t.cell.isin(good)]
    if focus:
        hold = t[t.c.isin(focus)].cell.unique()
        t = t[t.cell.isin(hold)]
    stats = t.groupby("cell").agg(k=("c", "nunique"), first=("i", "min"))
    # largest cells first, then the order of the rows in the data (roughly the order of the paper's tables)
    cells = stats.sort_values(["k", "first"], ascending=[False, True]).index.tolist()
    out.update({"cells_found": len(cells), "papers": int(pd.Series(fr.paper[t.i.to_numpy()]).nunique())})

    focus_stats = []
    if focus:
        # where the focus compound stands in each of its cells (all cells, also those not shown)
        for _, means in t.groupby(["cell", "c"], sort=False)["ip"].mean().groupby(level=0, sort=False):
            means = means.droplevel(0)
            for comp in focus & set(means.index):
                v = means[comp]
                above, below = int((means > v).sum()), int((means < v).sum())
                focus_stats.append({"rank": 1 + above, "k": len(means), "above": above, "below": below,
                                    "delta_median": float(v - means.median())})

    names, iks, sids, locs = fr.txt("IUPAC"), fr.txt("inchikey"), fr.txt("sample_id"), fr.txt("locator")
    by_cell = t.set_index("cell").sort_index()
    shown = []
    for c in cells[:max_cells]:
        g = by_cell.loc[[c]].sort_values("i")
        per = []
        for comp, h in g.groupby("c", sort=False):
            ii = h.i.to_numpy()
            common = pd.Series(names[ii]).value_counts()
            per.append({"c": comp, "ip": float(h.ip.mean()), "vals": [round(float(x), 2) for x in h.ie],
                        "n": len(ii), "name": common.index[0] if len(common) else "",
                        "inchikey": iks[ii[0]] or None, "sids": list(sids[ii]), "locator": locs[ii[0]]})
        per.sort(key=lambda x: -x["ip"])
        ranks = _ranks([x["ip"] for x in per])
        i0 = int(g.i.iloc[0])
        ranking = []
        # the best max_per_cell compounds, and the focus compound wherever it stands
        keep = [k for k in range(len(per)) if k < max_per_cell or (focus and per[k]["c"] in focus)]
        for x, r in ((per[k], ranks[k]) for k in keep):
            vals = ", ".join(f"{v:g}" for v in x["vals"][:8]) + (" ..." if x["n"] > 8 else "")
            ranking.append([r, _short(x["name"], 70), x["inchikey"], round(x["ip"], 3), vals, x["n"],
                            ", ".join(x["sids"][:4]) + (" ..." if len(x["sids"]) > 4 else ""),
                            _short(x["locator"], 100)])
        cell = {"source": source_text(fr, i0), "year": _num(fr.num("Year")[i0], 0),
                "alloy": fr.txt("Alloy")[i0], "alloy_family": fr.txt("alloy_family")[i0],
                "medium": fr.txt("AggressiveComponent")[i0], "medium_conc_M": _num(fr.num("medium_conc_M")[i0]),
                "method": fr.txt("Method")[i0], "T_C": _num(fr.num("Temperatue_Celsius")[i0], 1),
                "conc": fr.conc[i0], "compounds": len(per), "ranking": ranking}
        if len(per) > len(keep):
            cell["cut"] = f"{len(per) - len(keep)} lower-ranked compounds not shown"
        shown.append(cell)

    out["shown"] = len(shown)
    if len(cells) > len(shown):
        out["cut"] = f"{len(cells) - len(shown)} further cells not shown (raise max_cells, at most 100, or narrow the selection)"
    if focus:
        fs = focus_stats
        if fs:
            out["focus_summary"] = {
                "cells": len(fs), "ranked_first": sum(1 for x in fs if x["rank"] == 1),
                "ranked_last": sum(1 for x in fs if x["below"] == 0 and x["above"] > 0),
                "compounds_below_it": sum(x["below"] for x in fs), "compounds_above_it": sum(x["above"] for x in fs),
                "median_IP_minus_cell_median": round(float(np.median([x["delta_median"] for x in fs])), 3),
                "reading": "In how many cells the compound beat or lost to the other compounds of the same paper "
                           "and conditions. Each cell counts once, whatever its size."}
    out["ranking_columns"] = RANK_COLUMNS
    out["cells"] = shown
    return out
