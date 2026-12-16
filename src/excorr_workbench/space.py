"""The chemical space map: one point per structure (InChIKey), a 2D layout fixed per data build, and the placing of
new molecules into that layout.

ExCorr's rows are values (one compound on one metal in one medium by one method); a point of the map is a structure.
The properties of a point therefore summarise the values of that structure in the rows a filter of the data view
chooses, while its position depends on the structure only: the layout is computed once per data build over all
structures of the valid rows (`value_ok`) and stored, so the map does not move when the filters change.

Layouts:
- UMAP of Morgan fingerprints (radius 2, 2048 bits, Jaccard distance), fixed seed, umap-learn's 0.5.x pipeline
  (`compatibility_layout=True` where umap-learn offers it, as 0.6 does);
- PCA of 14 scaled RDKit descriptors, an alternative whose axes can be read.
With fewer than UMAP_MIN structures UMAP is not fitted and its coordinates are the PCA ones.

Placing molecules (`Layout.place`): the UMAP position is the mean position of the K_PLACE most similar structures of
the layout. Similar means Tanimoto on the bit fingerprints the layout was fitted on (Morgan radius 2, 2048 bits), and
among equal bit similarities the higher Tanimoto on count fingerprints (same radius and folding) comes first: bits
alone cannot tell chain lengths apart (hexadecyl- and octylimidazole: 1.0 on bits, 0.61 on counts). The PCA position
is the exact projection. UMAP's own `transform` works with the Jaccard metric in umap-learn 0.6, but needs the fitted
model, which for the release is an 85 MB pickle per build, tied to the exact umap / pynndescent / numba versions, and
costs about 13 s (import, loading, compilation) at the first placement after a start. The neighbour mean needs only
the stored layout, is deterministic, and is explained by the neighbours it returns (the nearest measured analogues).
Check on the release (build f51ccae9a5cf): a structure left out of its own neighbour mean lands a median 0.08 units (90 %:
1.15) from its UMAP position, on a map of about 26 x 28 units. Counts alone as the similarity gave 0.21 (1.8): they
choose some neighbours that UMAP, fitted on bits, did not treat as nearest; using them only to break ties keeps the
accuracy of the bits and still separates chain lengths.

Structures of the data without a fitted position (those found only outside `value_ok`, and the rare one UMAP leaves
without position: on the release [Ce+3], a single fingerprint bit that 33 structures share, which UMAP's approximate
neighbour search apparently missed) are placed the same way once per build and stored next to the layout
(`placed_<build>_v<VERSION>.parquet`). The points carry a flag per layout (`umap_placed`, `pca_placed`),
since a structure can have a fitted PCA position but a placed UMAP one.
"""
import inspect
import json
import logging
import math
import os
import pathlib
import threading
import time
import warnings

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

from . import chem, scale
from .data import STRUCT, DataError, Dataset

RDLogger.DisableLog("rdApp.*")
log = logging.getLogger(__name__)

VERSION = 1                    # of the stored layout; a change of the method needs a new number
PLACE_VERSION = 2              # of the stored placements (placed_*.parquet), checked inside the file; 2: bit
                               # similarity first, counts break ties
SEED = 20261202                # fixed seed of the layout
UMAP_MIN = 50                  # fewer structures: UMAP's neighbour graph says little, PCA stands in
K_PLACE = 5
NEEDS = ["inchikey", "value_ok", "compound_key"]

DESCRIPTORS = {
    "MW": Descriptors.MolWt,
    "logP": Descriptors.MolLogP,
    "TPSA": rdMolDescriptors.CalcTPSA,
    "HBD": rdMolDescriptors.CalcNumHBD,
    "HBA": rdMolDescriptors.CalcNumHBA,
    "rotatable bonds": rdMolDescriptors.CalcNumRotatableBonds,
    "aromatic rings": rdMolDescriptors.CalcNumAromaticRings,
    "heavy atoms": lambda m: m.GetNumHeavyAtoms(),
    "N atoms": lambda m: sum(a.GetSymbol() == "N" for a in m.GetAtoms()),
    "O atoms": lambda m: sum(a.GetSymbol() == "O" for a in m.GetAtoms()),
    "S atoms": lambda m: sum(a.GetSymbol() == "S" for a in m.GetAtoms()),
    "P atoms": lambda m: sum(a.GetSymbol() == "P" for a in m.GetAtoms()),
    "fraction sp3 C": rdMolDescriptors.CalcFractionCSP3,
    "net charge": lambda m: Chem.GetFormalCharge(m),
}

# properties of a point, in the order the page offers them; kind tells the page how to colour by it, scale which of
# the two efficiency scales (scale.py) a property belongs to: the page offers the IP ones and shows IE beside them
PROPERTIES = [
    {"key": "IP_median", "label": "IP median", "unit": "", "kind": "ip", "scale": "IP",
     "description": "median inhibition power IP = -log10(1 - IE/100) of the structure's values in the chosen rows"},
    {"key": "IP_max", "label": "IP max", "unit": "", "kind": "ip", "scale": "IP", "description": "highest IP"},
    {"key": "IP_min", "label": "IP min", "unit": "", "kind": "ip", "scale": "IP",
     "description": "lowest IP (negative: accelerator)"},
    {"key": "IE_median", "label": "IE median", "unit": "%", "kind": "ie", "scale": "IE",
     "description": "median efficiency of the structure's values in the chosen rows"},
    {"key": "IE_max", "label": "IE max", "unit": "%", "kind": "ie", "scale": "IE", "description": "highest efficiency"},
    {"key": "IE_min", "label": "IE min", "unit": "%", "kind": "ie", "scale": "IE",
     "description": "lowest efficiency (negative: accelerator)"},
    {"key": "n_values", "label": "number of valid values", "unit": "", "kind": "count",
     "description": "number of values of the structure in the chosen rows"},
    {"key": "n_papers", "label": "number of papers", "unit": "", "kind": "count",
     "description": "number of sources (DOI, or the reference where there is no DOI)"},
    {"key": "main_metal", "label": "main base metal", "unit": "", "kind": "category",
     "description": "base metal with the most values of the structure"},
    {"key": "metals", "label": "base metals tested", "unit": "", "kind": "text",
     "description": "all base metals of the structure's values"},
]
SUMMARY = ["smiles", "name", "compound_key", "n_values", "n_papers", "IP_median", "IP_max", "IP_min", "IE_median",
           "IE_max", "IE_min", "main_metal", "metals"]
EFFICIENCY = ["IP_median", "IP_max", "IP_min", "IE_median", "IE_max", "IE_min"]


def check_share(share) -> dict | None:
    """The optional property `share` (off by default: the map applies no threshold unless asked): {"scale": "IP" or
    "IE", "at": a number}, the share of a structure's values at or above `at` on that scale. None when off."""
    if share is None:
        return None
    sc, at = share.get("scale"), share.get("at")
    if sc not in scale.SCALES:
        raise ValueError(f"share: scale must be one of {', '.join(scale.SCALES)}")
    try:
        at = float(at)
    except (TypeError, ValueError):
        raise ValueError("share: at must be a number") from None
    if not math.isfinite(at):
        raise ValueError("share: at must be a finite number")
    return {"scale": sc, "at": at}


def share_property(share: dict) -> dict:
    """The colour property of a share threshold, labelled on both scales."""
    at = share["at"]
    if share["scale"] == "IP":
        both = f"IP ≥ {at:g} (IE ≥ {float(scale.ie_of(at)):.4g} %)"
    else:
        both = f"IE ≥ {at:g} % (IP ≥ {float(scale.ip_of(at)):.3g})"
    return {"key": "share", "label": f"share of values with {both}", "unit": "", "kind": "share",
            "threshold": share, "description": f"share of the structure's values in the chosen rows with {both}; "
                                               "a threshold chosen on the page, off by default"}
COORDS = ["umap_x", "umap_y", "pca_x", "pca_y"]


# ---------------------------------------------------------------------------------------------- helpers

def _codes(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Integer codes of a text column, -1 for empty cells; the codes follow the sorted values, so that ties of a mode
    go to the alphabetically first value."""
    s = s.fillna("").astype(str)
    codes, uniques = pd.factorize(s.where(s.str.strip() != ""), sort=True)
    return codes, np.asarray(uniques, dtype=object)


def _mode(groups: np.ndarray, codes: np.ndarray, uniques: np.ndarray) -> pd.Series:
    """Most frequent non-empty value per group (ties: the first in sorted order)."""
    f = pd.DataFrame({"g": groups, "c": codes})
    f = f[f["c"] >= 0]
    n = f.groupby(["g", "c"]).size().reset_index(name="n")
    n = n.sort_values(["g", "n", "c"], ascending=[True, False, True], kind="stable").drop_duplicates("g")
    return pd.Series(uniques[n["c"].to_numpy()], index=n["g"].to_numpy(), dtype=object)


def _mol(smiles):
    return Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles else None


def _fp_generator():
    return rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _descriptors(mols) -> np.ndarray:
    d = np.array([[float(f(m)) for f in DESCRIPTORS.values()] for m in mols], dtype=float).reshape(len(mols),
                                                                                                    len(DESCRIPTORS))
    return np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)


def _floats(values, digits: int) -> list:
    return [None if v is None or (isinstance(v, float) and math.isnan(v)) else round(float(v), digits)
            for v in values]


# ---------------------------------------------------------------------------------------------- rows -> structures

class Space:
    """Per-row codes of the data, prepared once, from which the per-structure table of any filter takes a few tens of
    milliseconds."""

    def __init__(self, ds: Dataset):
        df = ds.df
        missing = [c for c in NEEDS if c not in df.columns]
        if missing:
            raise DataError(f"{ds.path.name} lacks columns the map needs: {', '.join(missing)}.")
        self.ds = ds
        self.key_codes, self.keys = _codes(df["inchikey"])
        self.key_index = pd.Index(self.keys)
        self.ie = pd.to_numeric(df["IE"], errors="coerce").to_numpy(float)
        doi = df["DOI"].fillna("").astype(str)
        ref = df["References"].fillna("").astype(str) if "References" in df.columns else pd.Series("", index=df.index)
        self.paper, _ = _codes(doi.where(doi.str.strip() != "", ref))
        self.cat = {c: _codes(df[c]) for c in (STRUCT, "IUPAC", "compound_key", "BaseMaterial")}
        self.value_ok = df["value_ok"].fillna(False).astype(bool).to_numpy()

    def summary(self, mask: np.ndarray, share: dict | None = None) -> pd.DataFrame:
        """One row per structure with at least one row in `mask`, indexed by InChIKey (sorted). With `share`
        (check_share) also the column "share": percent of the values at or above its threshold."""
        share = check_share(share)
        cols = SUMMARY + (["share"] if share else [])
        sel = np.asarray(mask, bool) & (self.key_codes >= 0)
        s = self.key_codes[sel]
        if not len(s):
            return pd.DataFrame(columns=cols, index=pd.Index([], name="inchikey", dtype=object))
        # efficiencies of valid values only (value_ok): rows outside it hold duplicates, ordinal scores and values the
        # check did not confirm, which are not efficiencies to summarise (as search.py does)
        ie = np.where(self.value_ok[sel], self.ie[sel], np.nan)
        f = pd.DataFrame({"s": s, "ie": ie, "ip": scale.ip_of(ie), "paper": self.paper[sel]})
        g = f.groupby("s", sort=True)
        out = pd.DataFrame({"n_values": g["ie"].count()})   # valid values (rows outside value_ok have ie NaN)
        # medians on each scale: with an even number of values the IP median is the mean of the two middle IPs, so it
        # can differ slightly from the IP of the IE median
        out["IP_median"], out["IP_max"], out["IP_min"] = g["ip"].median(), g["ip"].max(), g["ip"].min()
        out["IE_median"], out["IE_max"], out["IE_min"] = g["ie"].median(), g["ie"].max(), g["ie"].min()
        if share:
            v = f["ip" if share["scale"] == "IP" else "ie"]
            f["hi"] = (v >= share["at"]).astype(float).where(v.notna())
            n = f.groupby("s", sort=True)["hi"].count()
            out["share"] = 100.0 * f.groupby("s", sort=True)["hi"].sum() / n.where(n > 0)
        papers = f.loc[f["paper"] >= 0, ["s", "paper"]].drop_duplicates()
        out["n_papers"] = papers.groupby("s").size().reindex(out.index, fill_value=0)
        for col, name in ((STRUCT, "smiles"), ("IUPAC", "name"), ("compound_key", "compound_key"),
                          ("BaseMaterial", "main_metal")):
            codes, uniques = self.cat[col]
            out[name] = _mode(s, codes[sel], uniques).reindex(out.index).fillna("")
        codes, uniques = self.cat["BaseMaterial"]
        m = pd.DataFrame({"s": s, "c": codes[sel]})
        m = m[m["c"] >= 0].drop_duplicates().sort_values(["s", "c"])
        m["name"] = uniques[m["c"].to_numpy()]
        out["metals"] = m.groupby("s")["name"].agg(", ".join).reindex(out.index).fillna("")
        out.index = pd.Index(self.keys[out.index.to_numpy()], name="inchikey")
        return out[cols]

    def structure_smiles(self, mask: np.ndarray) -> pd.Series:
        """SMILES (most frequent) of every structure with a row in `mask`, indexed by InChIKey."""
        sel = np.asarray(mask, bool) & (self.key_codes >= 0)
        codes, uniques = self.cat[STRUCT]
        smi = _mode(self.key_codes[sel], codes[sel], uniques)
        smi.index = pd.Index(self.keys[smi.index.to_numpy()], name="inchikey")
        return smi.sort_index()

    def layout_structures(self) -> pd.Series:
        """The structures the layout is computed for: those of the valid rows."""
        return self.structure_smiles(self.value_ok)

    def detail(self, key: str, mask: np.ndarray, limit: int = 50, share: dict | None = None) -> dict | None:
        """One structure: identity, summary over the rows of `mask` (with the share of `share`, if given), counts and
        up to `limit` rows sorted by IE."""
        if key not in self.key_index:
            return None
        mine = self.key_codes == self.key_index.get_loc(key)
        chosen = mine & np.asarray(mask, bool)
        ident = self.summary(mine).iloc[0]          # name and SMILES also when no row is chosen
        rec = {"inchikey": key, "smiles": ident["smiles"], "name": ident["name"],
               "compound_key": ident["compound_key"], "n_rows_all": int(mine.sum()), "n_rows": int(chosen.sum())}
        summ = self.summary(chosen, share)
        rec["summary"] = ({k: _json_value(summ.iloc[0][k]) for k in summ.columns if k not in ("smiles", "name")}
                          if len(summ) else None)
        df = self.ds.df
        idx = np.flatnonzero(chosen)
        rec["counts"] = {c: [[str(v), int(n)] for v, n in df[c].iloc[idx].fillna("").astype(str).value_counts()
                             .sort_index().sort_values(ascending=False, kind="stable").items()]
                         for c in ("BaseMaterial", "medium_family", "Method")}
        ie = self.ie[idx]
        order = np.lexsort((df["sample_id"].iloc[idx].astype(str).to_numpy(), -np.nan_to_num(ie, nan=-np.inf)))
        rows = []
        for i in idx[order][:limit]:
            r = self.ds.table_row(int(i))
            base, alloy = r.get("BaseMaterial") or "", r.get("Alloy") or ""
            rows.append({
                "sample_id": r["sample_id"], "default_filter": r["default_filter"],
                "material": f"{alloy} ({base})" if alloy and alloy != base else base,
                "medium": r.get("AggressiveComponent") or "", "conc": r["conc"], "method": r.get("Method") or "",
                "T": r.get("Temperatue_Celsius"), "IE": r.get("IE"), "IP": r.get("IP"), "DOI": r.get("DOI") or "",
                "locator": _json_value(df.at[int(i), "locator"]) if "locator" in df.columns else None,
            })
            if r.get("own"):                     # a row of the user's samples (ownview.py), never one of the release
                rows[-1].update(own=True, own_label=r.get("own_label") or "")
        rec["rows"] = rows
        rec["truncated"] = len(idx) > limit
        return rec


def _json_value(v):
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if v is None or v is pd.NA:
        return None
    return v


# ---------------------------------------------------------------------------------------------- the layout

class Layout:
    """Positions of the structures of one data build (index InChIKey; columns smiles and COORDS) and how they were
    made (`meta`)."""

    def __init__(self, frame: pd.DataFrame, meta: dict):
        self.frame = frame
        self.meta = meta
        self._fps = None
        self._fp_lock = threading.Lock()

    # ------------------------------------------------------------------ placing new molecules
    def _layout_fps(self):
        """Bit and count fingerprints of the structures with a UMAP position, made at the first placement (about a
        second for the release) because they are cheaper to rebuild than to store."""
        with self._fp_lock:
            if self._fps is None:
                gen = _fp_generator()
                ok = self.frame["umap_x"].notna().to_numpy()
                keys, bits, counts = [], [], []
                for key, smi in zip(self.frame.index[ok], self.frame["smiles"].to_numpy()[ok]):
                    m = _mol(smi)
                    if m is not None:
                        keys.append(key)
                        bits.append(gen.GetFingerprint(m))
                        counts.append(gen.GetCountFingerprint(m))
                self._fps = (keys, bits, counts)
            return self._fps

    def place(self, smiles_list: list[str]) -> list[dict]:
        """Positions of new molecules in both layouts (see the module text for the method), with the nearest
        structures of the layout. A SMILES RDKit cannot read gets an error instead."""
        keys, bits, counts = self._layout_fps()
        xy = self.frame.loc[keys, ["umap_x", "umap_y"]].to_numpy(float)
        gen = _fp_generator()
        out = []
        for smi in smiles_list:
            too_large = chem.size_problem(smi) if isinstance(smi, str) else None
            if too_large:                                # refused before RDKit works on it (see chem.py)
                out.append({"smiles": smi, "error": too_large})
                continue
            m = _mol(smi)
            if m is None:
                out.append({"smiles": smi, "error": "RDKit cannot read this SMILES."})
                continue
            key = Chem.MolToInchiKey(m)
            rec = {"smiles": smi, "inchikey": key, "pca": self._project(m)}
            if bits:
                sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(m), bits))
                tie = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetCountFingerprint(m), counts))
                near = np.lexsort((-tie, -sims))[:K_PLACE]          # bits first, counts break ties
            else:
                sims = tie = np.zeros(0)
                near = np.zeros(0, int)
            near = near[sims[near] > 0]
            rec["neighbours"] = [{"inchikey": keys[i], "smiles": self.frame.at[keys[i], "smiles"],
                                  "similarity": round(float(sims[i]), 3),
                                  "similarity_counts": round(float(tie[i]), 3)} for i in near]
            if key in self.frame.index and not np.isnan(self.frame.at[key, "umap_x"]):
                rec["in_layout"] = True
                rec["umap"] = [float(self.frame.at[key, "umap_x"]), float(self.frame.at[key, "umap_y"])]
            elif self.meta["umap"]["method"] != "umap":
                rec["in_layout"] = False
                rec["umap"] = rec["pca"]                      # the UMAP coordinates are the PCA ones (fallback)
            elif len(near):
                rec["in_layout"] = False
                rec["umap"] = [float(v) for v in xy[near].mean(axis=0)]
            else:
                rec["in_layout"] = False
                rec["umap"] = None
                rec["error"] = "No structure of the layout shares a fingerprint bit with this one: no UMAP position."
            out.append(rec)
        return out

    def _project(self, mol) -> list[float]:
        p = self.meta["pca"]
        z = (_descriptors([mol])[0] - np.array(p["mean"])) / np.array(p["scale"])
        return [float(v) for v in z @ np.array(p["components"]).T]

    def bounds(self, placed: pd.DataFrame | None = None) -> dict:
        """Extent of all positions (fitted and placed), so that the axes do not change with the filters."""
        f = self.frame[COORDS] if placed is None else pd.concat([self.frame[COORDS], placed[COORDS]])
        out = {}
        for name in ("umap", "pca"):
            x, y = f[f"{name}_x"].dropna(), f[f"{name}_y"].dropna()
            out[name] = [float(x.min()), float(x.max()), float(y.min()), float(y.max())] if len(x) else None
        return out

    # ------------------------------------------------------------------ disk
    def save(self, path: pathlib.Path) -> None:
        _write(self.frame, self.meta, path)

    @classmethod
    def load(cls, path: pathlib.Path, sha256: str) -> "Layout":
        frame, meta = _read(path)
        if meta.get("version") != VERSION or meta.get("build") != sha256:
            raise ValueError(f"{path.name} was made for another build or version")
        return cls(frame, meta)


def _write(frame: pd.DataFrame, meta: dict, path: pathlib.Path) -> None:
    """A frame indexed by InChIKey with its description in the parquet metadata; written atomically."""
    table = pa.Table.from_pandas(frame.reset_index(), preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           b"excorr_layout": json.dumps(meta).encode("utf-8")})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def _read(path: pathlib.Path) -> tuple[pd.DataFrame, dict]:
    table = pq.read_table(path)
    return table.to_pandas().set_index("inchikey"), json.loads(table.schema.metadata[b"excorr_layout"])


# ---------------------------------------------------------------------------------------------- placed structures

def place_missing(space: "Space", layout: Layout) -> tuple[pd.DataFrame, dict]:
    """Positions for the structures of the data that have none in the layout, in one layout or both: placed by
    `Layout.place` (UMAP: mean of the nearest structures; PCA: projection). Index InChIKey; COORDS (NaN where the
    layout has a fitted position or where placing fails) and the similarity of the nearest structure."""
    t0 = time.time()
    frame = place_structures(layout, space.structure_smiles(np.ones(space.ds.n, bool)))
    meta = {"version": PLACE_VERSION, "build": layout.meta["build"], "layout_created": layout.meta["created"],
            "method": f"UMAP: mean of the {K_PLACE} nearest structures, Tanimoto on Morgan bits (radius 2, 2048), "
                      f"ties broken by Tanimoto on counts; PCA: projection", "structures": int(len(frame)), "seconds": round(time.time() - t0, 1)}
    return frame, meta


def place_structures(layout: Layout, smiles: pd.Series) -> pd.DataFrame:
    """Positions by `Layout.place` for those of the structures (InChIKey -> SMILES) that lack a fitted position in
    one layout or both; a fitted position is never replaced (NaN there). Index InChIKey; COORDS and the similarity of
    the nearest structure. Used for the placed structures of a build and, in memory, for the structures only the
    user's samples hold (ownview.py)."""
    fitted = layout.frame.reindex(smiles.index)
    todo = smiles[fitted["umap_x"].isna() | fitted["pca_x"].isna()]
    rows = []
    for key, r in zip(todo.index, layout.place(todo.tolist())):
        u, p = r.get("umap") or [np.nan, np.nan], r.get("pca") or [np.nan, np.nan]
        u = u if np.isnan(fitted.at[key, "umap_x"]) else [np.nan, np.nan]       # never replace a fitted position
        p = p if np.isnan(fitted.at[key, "pca_x"]) else [np.nan, np.nan]
        near = r.get("neighbours") or []
        rows.append([u[0], u[1], p[0], p[1], near[0]["similarity"] if near else np.nan])
    return pd.DataFrame(rows, columns=COORDS + ["nearest_similarity"], index=pd.Index(todo.index, name="inchikey"),
                        dtype=float)


def load_placed(path: pathlib.Path, layout: Layout) -> pd.DataFrame:
    frame, meta = _read(path)
    if (meta.get("version") != PLACE_VERSION or meta.get("build") != layout.meta["build"]
            or meta.get("layout_created") != layout.meta["created"]):
        raise ValueError(f"{path.name} was made for another layout or version")
    return frame


def _fit_pca(desc: np.ndarray) -> tuple[np.ndarray, dict]:
    """PCA of the scaled descriptors by SVD; each axis is oriented so that its largest loading is positive, so that the
    map does not flip between builds."""
    n, k = desc.shape
    mean = desc.mean(axis=0) if n else np.zeros(k)
    scale = desc.std(axis=0) if n else np.ones(k)
    scale[scale == 0] = 1.0
    z = (desc - mean) / scale
    comps, var = np.zeros((2, k)), [0.0, 0.0]
    if n >= 2:
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        m = min(2, len(vt))
        comps[:m] = vt[:m] * np.sign(vt[np.arange(m), np.abs(vt[:m]).argmax(axis=1)])[:, None]
        total = float((s ** 2).sum())
        var = [float(s[i] ** 2 / total) if total > 0 and i < m else 0.0 for i in range(2)]
    meta = {"method": "pca", "descriptors": list(DESCRIPTORS), "mean": mean.tolist(), "scale": scale.tolist(),
            "components": comps.tolist(), "explained_variance": var}
    return z @ comps.T, meta


def _fit_umap(fps: np.ndarray) -> tuple[np.ndarray, dict]:
    import umap  # imported here: importing it compiles numba code (5 s, the first time on a machine 45 s)

    kw = {"n_components": 2, "metric": "jaccard", "n_neighbors": 15, "min_dist": 0.1, "random_state": SEED}
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        kw["compatibility_layout"] = True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # one thread because of the seed; no inverse transform for Jaccard
        emb = umap.UMAP(**kw).fit_transform(fps)
    meta = {"method": "umap", "fingerprint": "Morgan radius 2, 2048 bits", **kw,
            "umap_version": getattr(umap, "__version__", None) or _version("umap-learn")}
    return np.asarray(emb, float), meta


def _version(dist: str):
    try:
        import importlib.metadata
        return importlib.metadata.version(dist)
    except Exception:
        return None


def compute_layout(structures: pd.Series, build: str) -> Layout:
    """Layout of the structures (InChIKey -> SMILES). Structures RDKit cannot read get no position; UMAP can leave a
    structure without position (NaN; on the release [Ce+3], see the module text)."""
    t0 = time.time()
    keys = structures.index.to_numpy()
    mols = [_mol(s) for s in structures.to_numpy()]
    ok = np.array([m is not None for m in mols], dtype=bool)
    good = [m for m in mols if m is not None]
    xy = np.full((len(keys), 4), np.nan)

    pca_xy, pca_meta = _fit_pca(_descriptors(good))
    xy[ok, 2:] = pca_xy
    if len(good) >= UMAP_MIN:
        gen = _fp_generator()
        fps = np.array([gen.GetFingerprintAsNumPy(m) for m in good], dtype=bool)
        umap_xy, umap_meta = _fit_umap(fps)
        xy[ok, :2] = umap_xy
    else:
        xy[ok, :2] = pca_xy
        umap_meta = {"method": "pca", "reason": f"fewer than {UMAP_MIN} structures: the UMAP coordinates are the PCA "
                                                f"ones"}
    frame = pd.DataFrame(xy, columns=COORDS, index=pd.Index(keys, name="inchikey"))
    frame.insert(0, "smiles", structures.to_numpy())
    meta = {"version": VERSION, "build": build, "structures": int(len(keys)), "unparsable": int((~ok).sum()),
            "umap_missing": int(np.isnan(xy[:, 0]).sum()), "umap": umap_meta, "pca": pca_meta,
            "rdkit_version": _version("rdkit"), "seconds": round(time.time() - t0, 1),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return Layout(frame, meta)


# ---------------------------------------------------------------------------------------------- points of a filter

def points(space: Space, layout: Layout, mask: np.ndarray, placed: pd.DataFrame | None = None,
           share: dict | None = None) -> dict:
    """The structures with at least one row in `mask` and a position in at least one layout, fitted or placed (see
    `place_missing`), as columns; `<layout>_placed` flags the placed positions. With `share` (check_share) also the
    column and colour property "share"."""
    mask = np.asarray(mask, bool)
    share = check_share(share)
    summ = space.summary(mask, share)
    pos = layout.frame.reindex(summ.index)[COORDS].copy()
    flags = {}
    extra = placed.reindex(summ.index) if placed is not None else None
    for name in ("umap", "pca"):
        cx, cy = f"{name}_x", f"{name}_y"
        fill = pos[cx].isna() & (extra[cx].notna() if extra is not None else False)
        if extra is not None:
            pos.loc[fill, [cx, cy]] = extra.loc[fill, [cx, cy]].to_numpy()
        flags[name] = pd.Series(fill, index=pos.index, dtype=bool)
    unplaced = {"umap": int(pos["umap_x"].isna().sum()), "pca": int(pos["pca_x"].isna().sum())}
    keep = pos["umap_x"].notna() | pos["pca_x"].notna()
    summ, pos = summ[keep], pos[keep]
    cols = {"inchikey": summ.index.tolist()}
    for c in ("compound_key", "smiles", "name", "main_metal", "metals"):
        cols[c] = summ[c].tolist()
    for c in COORDS:
        cols[c] = _floats(pos[c].to_numpy(), 4)
    for name in ("umap", "pca"):
        cols[f"{name}_placed"] = flags[name][keep].tolist()
    for c in EFFICIENCY + (["share"] if share else []):
        cols[c] = _floats(summ[c].to_numpy(float), 3 if c.startswith("IP") else 2)
    for c in ("n_values", "n_papers"):
        cols[c] = [int(v) for v in summ[c].to_numpy()]
    return {
        "build": space.ds.sha256[:12],
        "rows": int(mask.sum()),
        "rows_without_structure": int((mask & (space.key_codes < 0)).sum()),
        "structures": int(len(keep)),
        "points": int(keep.sum()),
        "unplaced": unplaced,
        "placed": {name: int(flags[name][keep].sum()) for name in ("umap", "pca")},
        "bounds": layout.bounds(placed),
        "layouts": layout_labels(layout),
        "properties": PROPERTIES[:len(EFFICIENCY)] + ([share_property(share)] if share else [])
                      + PROPERTIES[len(EFFICIENCY):],
        "columns": cols,
    }


def layout_labels(layout: Layout) -> dict:
    var = layout.meta["pca"]["explained_variance"]
    umap_meta = layout.meta["umap"]
    return {
        "umap": {"label": "UMAP", "axes": ["UMAP 1", "UMAP 2"],
                 "description": "UMAP of Morgan fingerprints (radius 2, 2048 bits, Jaccard distance)",
                 "fallback": umap_meta.get("reason")},
        "pca": {"label": "PCA", "axes": [f"PC 1 ({var[0]:.0%})", f"PC 2 ({var[1]:.0%})"],
                "description": "PCA of 14 scaled RDKit descriptors (size, polarity, rings, heteroatoms, charge)",
                "fallback": None},
    }


# ---------------------------------------------------------------------------------------------- per loaded dataset

class MapData:
    """The map's data for one loaded dataset: the per-row codes at once; the layout and the placed structures from
    their cache files or, the first time for a build, from a background thread (a minute or two for the release), so
    that neither the server start nor a request waits for them. A stored layout is never computed again because the
    placements are missing: those are made on their own (a few seconds)."""

    def __init__(self, ds: Dataset, cache_dir: pathlib.Path):
        self.space = Space(ds)
        self.cache = pathlib.Path(cache_dir) / f"layout_{ds.sha256[:12]}_v{VERSION}.parquet"
        self.placed_cache = pathlib.Path(cache_dir) / f"placed_{ds.sha256[:12]}_v{VERSION}.parquet"
        self.structures = self.space.layout_structures()
        self.state, self.error, self.layout, self.placed = "idle", None, None, None
        self.started = self.seconds = None
        self.cached = False
        self._phase = "layout"
        self._lock = threading.Lock()

    def retry(self) -> None:
        """After a failed layout: forget the error and start again (the page's 'Try again')."""
        with self._lock:
            if self.state == "error":
                self.state = "idle"
        self.start()

    def start(self, compute: bool = True) -> None:
        """Load the stored layout and placements or start computing what is missing; does nothing when that has
        happened already. compute=False (an agent below the level run, agent.py): only what is stored is loaded;
        nothing is computed and the state stays idle."""
        with self._lock:
            if self.state != "idle":
                return
            layout = self._load(lambda: Layout.load(self.cache, self.space.ds.sha256), self.cache)
            placed = self._load(lambda: load_placed(self.placed_cache, layout), self.placed_cache) if layout else None
            if placed is not None:
                self.layout, self.placed, self.state, self.cached = layout, placed, "ready", True
                return
            if not compute:
                return
            self.state, self.started = "computing", time.time()
            self._phase = "placing" if layout else "layout"
            threading.Thread(target=self._compute, args=(layout,), name="excorr-map-layout", daemon=True).start()

    @staticmethod
    def _load(read, path):
        if not path.is_file():
            return None
        try:
            return read()
        except Exception as e:      # unreadable or stale: compute it again
            log.warning("%s not used (%s); computing it again", path, e)
            return None

    def _compute(self, layout: Layout | None) -> None:
        try:
            if layout is None:
                layout = compute_layout(self.structures, self.space.ds.sha256)
                self._store(layout.frame, layout.meta, self.cache)
            with self._lock:
                self._phase = "placing"
            placed, meta = place_missing(self.space, layout)
            self._store(placed, meta, self.placed_cache)
        except Exception as e:
            log.exception("map layout failed")
            with self._lock:
                self.state, self.error = "error", f"{type(e).__name__}: {e}"
                self.seconds = time.time() - self.started
            return
        with self._lock:
            self.layout, self.placed = layout, placed
            self.state, self.seconds = "ready", time.time() - self.started

    @staticmethod
    def _store(frame, meta, path):
        try:
            _write(frame, meta, path)
        except OSError as e:          # the map still works in this session
            log.warning("map data not stored in %s: %s", path, e)

    def status(self) -> dict:
        with self._lock:
            st = {"state": self.state, "error": self.error, "build": self.space.ds.sha256[:12],
                  "structures": int(len(self.structures)), "cache_file": str(self.cache)}
            if self.state == "computing":
                st["elapsed"] = round(time.time() - self.started, 1)
                st["message"] = (
                    f"Computing the layout of the map for this data build ({len(self.structures):,} structures). "
                    f"This happens once and takes a minute or two; the layout is stored for later starts."
                    if self._phase == "layout" else
                    "Placing the structures without a position of their own (those outside the valid rows) into "
                    "the layout. This happens once and takes a few seconds.")
            elif self.state == "ready":
                m = self.layout.meta
                st.update({"cached": self.cached, "seconds": m["seconds"], "unparsable": m["unparsable"],
                           "umap_missing": m["umap_missing"], "placed": int(len(self.placed)),
                           "layouts": layout_labels(self.layout)})
            elif self.state == "error":
                st["message"] = f"The layout of the map could not be computed: {self.error}"
            elif self.state == "idle":
                st["message"] = ("The map is not prepared yet: it is computed when the user opens the page Map (or an "
                                 "agent at the level run asks for it).")
            return st
