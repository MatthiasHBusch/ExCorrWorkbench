"""Frozen copy of experiments/score.py of the ExCorr 2.0 release (build f51ccae9a5cf):
CellScorer (R2 inside cells, pairs in the right order, R2 and MAE, bootstrap of papers
and seeds), pair_acc, centred_r2, self_test, fmt, reading, fmt_diff.

MUST STAY IDENTICAL IN BEHAVIOUR to the source (see modeling/paper/__init__.py); checked by tests/test_modeling_paper.py.

Left out: size_prediction (needs the molecule-feature cache of the experiments) and canonical (reads the result
files of the experiments).

What a cell is: rankm.cell_key, one paper, alloy, medium and its strength, method, temperature and
concentration as reported; scored when it holds >= 2 different compounds (d.compound).
"""
import zlib

import numpy as np
import pandas as pd

from . import data, rankm        # WORKBENCH: relative imports


class CellScorer:
    def __init__(self, d, rows, group=None, B=2000, seed=0, cell=None):
        """rows: mask of the rows that are scored. group: label per row (e.g. size class or family); None: one group
        "all". cell: optional cell key per row instead of rankm.cell_key(d) (e.g. cell x held-out fold for
        cross-validation splits that put the compounds of one cell into different folds; -1 = no cell)."""
        rows = np.asarray(rows, bool)
        self.d = d
        self.y = d.y.to_numpy(float)
        self.ie = np.minimum(d.IE.to_numpy(float), data.IE_CAP)
        grp = np.full(len(d), "all", dtype=object) if group is None else np.asarray(group, dtype=object)
        self.groups = [g for g in pd.unique(grp[rows])]
        paper = rankm.paper_key(d).astype(str).to_numpy()
        unit = np.where(rows, grp.astype(str) + "|" + paper, "")
        self.rows = rows & np.isfinite(self.y)
        self.uid, self.units = pd.factorize(unit[self.rows])
        self.uid_row = np.full(len(d), -1)
        self.uid_row[self.rows] = self.uid
        self.nu = len(self.units)
        self.ugroup = np.array([u.split("|", 1)[0] for u in self.units], dtype=object)
        self.upaper = np.array([u.split("|", 1)[1] for u in self.units], dtype=object)
        cell = np.asarray(rankm.cell_key(d)) if cell is None else np.asarray(cell)
        comp = d.compound.astype(str).to_numpy()
        t = pd.DataFrame({"cell": cell, "c": comp})[self.rows & (cell != -1)]
        nc = t.groupby("cell").c.nunique()
        self.inc = self.rows & (cell != -1) & (pd.Series(cell).map(nc).fillna(0).to_numpy() >= 2)
        self.cell, self.comp = cell, comp
        idx = np.flatnonzero(self.inc)
        idx = idx[np.argsort(cell[idx], kind="stable")]
        b = np.flatnonzero(np.r_[True, cell[idx][1:] != cell[idx][:-1], True])
        I, J = [], []
        for a, z in zip(b[:-1], b[1:]):
            r = idx[a:z]
            yy, cc = self.y[r], comp[r]
            ii, jj = np.nonzero((cc[:, None] != cc[None, :]) & (yy[:, None] - yy[None, :] > 0))
            I.append(r[ii]); J.append(r[jj])
        self.pI = np.concatenate(I) if I else np.zeros(0, int)
        self.pJ = np.concatenate(J) if J else np.zeros(0, int)
        # stratified bootstrap weights over units (column 0 is not the sample: the point value uses weights 1)
        rng = np.random.default_rng(seed)
        self.seed = seed
        W = np.zeros((self.nu, B))
        for g in self.groups:
            u = np.flatnonzero(self.ugroup == g)
            W[u] = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=B).T
        self.W = W

    # ------------------------------------------------------------------ sums per unit
    def per_unit(self, p):
        p = np.asarray(p, float)
        assert np.isfinite(p[self.rows]).all(), "score.CellScorer: prediction missing on scored rows"
        y, inc, nu = self.y, self.inc, self.nu
        cm_y = pd.Series(y[inc]).groupby(self.cell[inc]).transform("mean").to_numpy()
        cm_p = pd.Series(p[inc]).groupby(self.cell[inc]).transform("mean").to_numpy()
        u = self.uid_row[inc]
        o = {"sse": np.bincount(u, ((y[inc] - cm_y) - (p[inc] - cm_p)) ** 2, nu),
             "sst": np.bincount(u, (y[inc] - cm_y) ** 2, nu),
             "rows_in_cells": np.bincount(u, minlength=nu).astype(float)}
        dp = p[self.pI] - p[self.pJ]
        up = self.uid_row[self.pI]
        o["right"] = np.bincount(up, (dp > 0) + 0.5 * (dp == 0), nu)
        o["npairs"] = np.bincount(up, minlength=nu).astype(float)
        r = self.rows
        ur = self.uid_row[r]
        o["n"] = np.bincount(ur, minlength=nu).astype(float)
        o["sy"] = np.bincount(ur, y[r], nu)
        o["sy2"] = np.bincount(ur, y[r] ** 2, nu)
        o["sse_raw"] = np.bincount(ur, (y[r] - p[r]) ** 2, nu)
        o["ae"] = np.bincount(ur, np.abs(y[r] - p[r]), nu)
        o["ae_ie"] = np.bincount(ur, np.abs(self.ie[r] - data.ie_of(p[r])), nu)
        return o

    def _metrics(self, o, W):
        """o: sums per unit; W: (units, draws). Returns {name: array (draws,)} for every group and "all"."""
        out = {}
        for g in self.groups + ["all"]:
            m = (self.ugroup == g) if g != "all" else np.ones(self.nu, bool)
            M = W * m[:, None]
            s = {k: v @ M for k, v in o.items()}
            with np.errstate(all="ignore"):
                out[f"r2c_{g}"] = 1 - s["sse"] / s["sst"]
                out[f"pairs_{g}"] = s["right"] / s["npairs"]
                vr = (o["sst"] > 0).astype(float)
                out[f"r2c_mp_{g}"] = ((1 - np.where(vr > 0, o["sse"] / np.where(vr > 0, o["sst"], 1), 0)) * vr) @ M / (vr @ M)
                vp = (o["npairs"] > 0).astype(float)
                out[f"pairs_mp_{g}"] = (np.where(vp > 0, o["right"] / np.where(vp > 0, o["npairs"], 1), 0) * vp) @ M / (vp @ M)
                out[f"r2_{g}"] = 1 - s["sse_raw"] / (s["sy2"] - s["sy"] ** 2 / s["n"])
                out[f"mae_{g}"] = s["ae"] / s["n"]
                out[f"mae_ie_{g}"] = s["ae_ie"] / s["n"]
        return out

    def counts(self):
        o = self.per_unit(np.zeros(len(self.d)))
        out = {}
        for g in self.groups + ["all"]:
            m = (self.ugroup == g) if g != "all" else np.ones(self.nu, bool)
            # papers: units (paper, or family x paper) with scored rows in cells; papers_any_row: with any scored row
            out[g] = {"papers": int((m & (o["rows_in_cells"] > 0)).sum()), "papers_any_row": int(m.sum()),
                      "rows": int(o["n"][m].sum()), "rows_in_cells": int(o["rows_in_cells"][m].sum()),
                      "cells": int(len(np.unique(self.cell[self.inc & np.isin(self.uid_row, np.flatnonzero(m))]))),
                      "pairs": int(o["npairs"][m].sum())}
        return out

    # ------------------------------------------------------------------ public
    def summary(self, preds, label, ci=True):
        """preds: {seed: prediction (len(d))} or one array. One flat dict: arm, seeds, every metric (mean over seeds),
        its SD over seeds, and its 95 % bootstrap interval (_lo, _hi) with papers AND seeds resampled (boot_seeds)."""
        preds = preds if isinstance(preds, dict) else {0: preds}
        O = [self.per_unit(preds[s]) for s in sorted(preds)]
        return self.summary_units(O, label, ci)

    def summary_units(self, O, label, ci=True):
        """The same from a list of per-unit sums (one per seed or draw; units in the order of this scorer)."""
        one = np.ones((self.nu, 1))
        pts = [self._metrics(o, one) for o in O]
        out = {"arm": label, "seeds": len(O)}
        for k in pts[0]:
            v = np.array([p[k][0] for p in pts])
            out[k] = float(v.mean())
            out[k + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else np.nan
        if ci:
            b = self.boot_seeds(O, label)
            for k, v in b.items():
                out[k + "_lo"], out[k + "_hi"] = (float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
        return out

    def boot_seeds(self, O, label, idx=None):
        """Bootstrap distribution (B draws) of every metric: in draw b the papers are weighted by W[:, b] and the
        seeds (draws) of the arm are drawn with replacement (as many as it has; own stream per arm label), and the
        metric is the mean over the drawn seeds.
        idx: given seed indices (n, B) to pair two arms (paired_idx); a deterministic arm (n = 1) is used as is."""
        bs = [self._metrics(o, self.W) for o in O]
        n, B = len(O), self.W.shape[1]
        rng = np.random.default_rng([self.seed, zlib.crc32(str(label).encode())])
        if idx is None or n == 1:
            idx = rng.integers(0, n, size=(n, B))
        return {k: np.take_along_axis(np.stack([x[k] for x in bs]), idx, 0).mean(0) for k in bs[0]}

    def paired_idx(self, n, label):
        """Seed (draw) indices (n, B) drawn once and used for BOTH arms of a difference: papers and seeds are resampled once per draw, so two identical arms give a difference of exactly 0."""
        rng = np.random.default_rng([self.seed, zlib.crc32(("pair|" + str(label)).encode())])
        return rng.integers(0, n, size=(n, self.W.shape[1]))

    def compare(self, preds, ref, label, ref_label, metrics=("r2c", "pairs", "r2c_mp", "pairs_mp")):
        """Difference arm - reference on MATCHED seeds (the seeds both have; an arm with one deterministic prediction,
        e.g. a size baseline, is compared with all seeds of the other and used as is). Paired bootstrap: each draw
        resamples the papers once and the seed indices once (paired_idx), and both arms use the same papers and the
        same seed indices, so two identical arms give a difference of exactly 0."""
        preds = preds if isinstance(preds, dict) else {0: preds}
        ref = ref if isinstance(ref, dict) else {0: ref}
        if len(preds) > 1 and len(ref) > 1:
            common = sorted(set(preds) & set(ref))
            assert common, f"compare {label} / {ref_label}: no common seeds"
            preds, ref = {s: preds[s] for s in common}, {s: ref[s] for s in common}
        OA = [self.per_unit(preds[s]) for s in sorted(preds)]
        OR = [self.per_unit(ref[s]) for s in sorted(ref)]
        one = np.ones((self.nu, 1))
        a0 = {k: np.mean([self._metrics(o, one)[k][0] for o in OA]) for k in self._metrics(OA[0], one)}
        r0 = {k: np.mean([self._metrics(o, one)[k][0] for o in OR]) for k in a0}
        idx = self.paired_idx(len(OA), label + "|" + ref_label) if len(OA) == len(OR) else None
        ab, rb = self.boot_seeds(OA, "A|" + label, idx), self.boot_seeds(OR, "R|" + ref_label, idx)
        out = {"arm": label, "ref": ref_label, "seeds_arm": len(OA), "seeds_ref": len(OR),
               "seeds_matched": len(OA) if len(OA) == len(OR) and len(OA) > 1 else 0}
        for g in self.groups + ["all"]:
            for m in metrics:
                k = f"{m}_{g}"
                out[f"d_{k}"] = float(a0[k] - r0[k])
                out[f"d_{k}_lo"], out[f"d_{k}_hi"] = (float(x) for x in np.nanpercentile(ab[k] - rb[k], [2.5, 97.5]))
        return out


def pair_acc(y, p, cell, compound):
    """Pair share of one set of rows: row pairs of a cell with different compounds and
    y_i > y_j; a tie in p counts 0.5. The per-unit count of CellScorer is the same (self_test)."""
    right = total = 0.0
    for k in np.unique(cell):
        i = np.flatnonzero(cell == k)
        if len(i) < 2:
            continue
        dy = y[i][:, None] - y[i][None, :]
        ok = (compound[i][:, None] != compound[i][None, :]) & (dy > 0)
        dp = p[i][:, None] - p[i][None, :]
        right += (dp[ok] > 0).sum() + 0.5 * (dp[ok] == 0).sum()
        total += ok.sum()
    return right / total if total else np.nan


def centred_r2(y, p, key):
    """R2 with the mean per key taken off both sides, pooled over the keys with >= 2 rows. With key = cell it is r2c of CellScorer (self_test)."""
    k = pd.Series(key)
    big = (k.map(k.value_counts()) >= 2).to_numpy()
    if big.sum() < 4:
        return np.nan
    ym = y[big] - pd.Series(y[big]).groupby(key[big]).transform("mean").to_numpy()
    pm = p[big] - pd.Series(p[big]).groupby(key[big]).transform("mean").to_numpy()
    return 1 - ((ym - pm) ** 2).sum() / (ym ** 2).sum() if (ym ** 2).sum() > 0 else np.nan


def self_test(d, rows, p):
    """CellScorer per unit against centred_r2 / pair_acc on the cells (>= 2 compounds) of every unit."""
    S = CellScorer(d, rows, B=1)
    o = S.per_unit(p)
    y = d.y.to_numpy(float)
    worst = 0.0
    for i in range(S.nu):
        m = S.inc & (S.uid_row == i)
        if m.sum() < 4:
            continue
        a = centred_r2(y[m], p[m], S.cell[m])
        b = pair_acc(y[m], p[m], S.cell[m], S.comp[m])
        if o["sst"][i] > 0:
            worst = max(worst, abs(a - (1 - o["sse"][i] / o["sst"][i])))
        if o["npairs"][i] > 0:
            worst = max(worst, abs(b - o["right"][i] / o["npairs"][i]))
    assert worst < 1e-9, f"score.self_test: difference {worst}"
    return worst


def fmt(s, metric, g, digits=3):
    """'0.123 [0.045, 0.200]' from a summary dict."""
    v = s.get(f"{metric}_{g}", np.nan)
    lo, hi = s.get(f"{metric}_{g}_lo", np.nan), s.get(f"{metric}_{g}_hi", np.nan)
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


# ---------------------------------------------------------------- one reading rule and one interval per quantity
NOISE = 0.01   # spread of an interval end over bootstrap seeds (up to about 0.01)


def reading(lo, hi, eps=NOISE):
    """The one rule for the wording of an interval of a difference (used by every numbers file and table writer):
    an end within eps of 0 'touches 0'; else 'above 0', 'below 0' or 'includes 0'."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return ""
    if min(abs(lo), abs(hi)) < eps:
        return "touches 0"
    return "above 0" if lo > 0 else "below 0" if hi < 0 else "includes 0"


def fmt_diff(v, lo, hi, digits=3):
    """'+0.123 [+0.045, +0.200] (above 0)' for a difference; the reading of reading()."""
    if not np.isfinite(lo):
        return f"{v:+.{digits}f}"
    return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}] ({reading(lo, hi)})"
