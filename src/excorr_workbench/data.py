"""The release table of ExCorr 2.0 and the queries of the data view.

The table is read once into memory (62,858 rows, about 200 MB as pandas); every filter is a boolean mask over all rows,
so a query, its facet counts and a page of rows take a few tens of milliseconds. Nothing here writes to the file.
"""
import hashlib
import math
import pathlib

import numpy as np
import pandas as pd

from . import scale

# Structure column, as in the paper's code (experiments/data.py of the release): `isomeric_SMILES`, RDKit's canonical
# SMILES with the configuration where it is known. A table that names the structure column `canonical_SMILES` is read
# as well (the column is renamed on load).
STRUCT = "isomeric_SMILES"
OLD_STRUCT = "canonical_SMILES"
# (column, label) of the facets of the data view, in the order shown
FACETS = [("source_block", "Source block"), ("BaseMaterial", "Base metal"), ("alloy_family", "Alloy family"),
          ("medium_family", "Medium family"), ("Method", "Method"), ("verdict", "Check verdict")]
# columns a row of the table carries
TABLE = ["sample_id", "default_filter", STRUCT, "IUPAC", "BaseMaterial", "Alloy", "AggressiveComponent",
         "medium_conc_M", "conc_value", "conc_unit", "conc_mM", "Temperatue_Celsius", "duration_h", "pH", "Method", "IE",
         "IP", "Year", "DOI"]
SORT_KEYS = {"sample_id", "default_filter", "IUPAC", "BaseMaterial", "Alloy", "AggressiveComponent", "medium_conc_M",
             "conc_mM", "Temperatue_Celsius", "duration_h", "pH", "Method", "IE", "IP", "Year", "DOI"}
# columns the workbench adds to the release table on load (not in the file)
DERIVED = {"IP": scale.EXPLAIN["IP"] + "; computed from IE on load, IE capped at 99.99 %"}
REQUIRED = (set(TABLE) - set(DERIVED)) | {k for k, _ in FACETS}
# the keys of a filter spec (check_filters), the same for the data view, the map and the agent tools
FILTER_KEYS = {"df", "facets", "text", "doi", "sid", "year", "ip", "ie", "structures"}


class DataError(Exception):
    """The data file cannot be used; the message says why, in words for the user."""


PARQUET_MAGIC = b"PAR1"


def check_file(path) -> int:
    """Whether a file is a table the loader (Dataset) can use, without loading it: the parquet magic bytes at both
    ends, a readable footer (the metadata) and the columns of ExCorr 2.0 (REQUIRED). Returns the number of rows;
    DataError with the reason otherwise. The download checks a new file with it before it replaces the old one."""
    import pyarrow.parquet as pq
    path = pathlib.Path(path)
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(4)
            f.seek(max(0, size - 4))
            tail = f.read(4)
    except OSError as e:
        raise DataError(f"{path.name} cannot be read ({e}).") from None
    if size < 12 or head != PARQUET_MAGIC or tail != PARQUET_MAGIC:
        raise DataError(f"{path.name} is not a parquet file ({size:,} bytes, without the parquet marks at start "
                        "and end).")
    try:
        meta = pq.read_metadata(path)
        names = set(meta.schema.to_arrow_schema().names)
    except Exception as e:  # pyarrow raises several types for a damaged footer
        raise DataError(f"{path.name} is not a readable parquet file ({type(e).__name__}: {e}).") from None
    if STRUCT not in names and OLD_STRUCT in names:
        names.add(STRUCT)
    missing = sorted(REQUIRED - names)
    if missing:
        raise DataError(f"{path.name} lacks columns of ExCorr 2.0: {', '.join(missing)}.")
    return meta.num_rows


def file_hash(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class FilterError(ValueError):
    """A filter spec of the wrong shape; the message says which key (the API answers 400)."""


def check_filters(f) -> None:
    """The shape of a filter spec: df 'on'/'off'/'all'; facets {column: [values]} with the columns of FACETS; text,
    doi, sid text; structures a list of InChIKeys; year, ie, ip [from, to]. An unknown key or facet column is an
    error, not ignored (it would select every row); the pages send only these keys."""
    if f is None:
        return
    if not isinstance(f, dict):
        raise FilterError("filters must be an object")
    bad = sorted(map(str, set(f) - FILTER_KEYS))
    if bad:
        raise FilterError(f"unknown key{'s' if len(bad) > 1 else ''} {', '.join(map(repr, bad))}; the keys are "
                          + ", ".join(sorted(FILTER_KEYS)))
    if f.get("df") not in (None, "on", "off", "all"):
        raise FilterError("df must be 'on', 'off' or 'all'")
    fac = f.get("facets")
    if fac is not None and (not isinstance(fac, dict) or
                            any(not isinstance(v, (list, tuple, str)) for v in fac.values())):
        raise FilterError("facets must be {column: [values]}")
    cols = [k for k, _ in FACETS]
    bad = sorted(map(str, set(fac or {}) - set(cols)))
    if bad:
        raise FilterError(f"unknown facet column{'s' if len(bad) > 1 else ''} {', '.join(map(repr, bad))}; the "
                          f"facet columns are {', '.join(cols)}")
    for k in ("text", "doi", "sid"):
        if f.get(k) is not None and not isinstance(f[k], str):
            raise FilterError(f"{k} must be text")
    if f.get("structures") is not None and not isinstance(f["structures"], (list, tuple, str)):
        raise FilterError("structures must be a list of InChIKeys")
    for k in ("year", "ie", "ip"):
        v = f.get(k)
        if v is not None and (not isinstance(v, (list, tuple)) or len(v) > 2):
            raise FilterError(f"{k} must be a pair [from, to]")


def py(v):
    """A cell as a JSON value: missing values (NaN, NA, None) become None, numpy scalars plain numbers."""
    if isinstance(v, (list, tuple, np.ndarray)):
        return [py(x) for x in v]
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


def _num_or_none(x):
    if x is None or x == "":
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) else x


class Dataset:
    def __init__(self, path):
        path = pathlib.Path(path)
        if not path.is_file():
            raise DataError(f"There is no file at {path}.")
        try:
            df = pd.read_parquet(path)
        except Exception as e:  # pyarrow raises several types for files that are not parquet
            raise DataError(f"{path.name} is not a readable parquet file ({type(e).__name__}: {e}).") from None
        if STRUCT not in df.columns and OLD_STRUCT in df.columns:
            df = df.rename(columns={OLD_STRUCT: STRUCT})
        missing = sorted(REQUIRED - set(df.columns))
        if missing:
            raise DataError(f"{path.name} lacks columns of ExCorr 2.0: {', '.join(missing)}.")
        df = df.reset_index(drop=True)
        if df["sample_id"].duplicated().any():
            raise DataError(f"{path.name} has repeated sample_id values.")
        if "IP" in df.columns:              # a later build might carry its own IP: keep it visible under another name
            df = df.rename(columns={"IP": "IP_in_file"})
        df.insert(df.columns.get_loc("IE") + 1, "IP", scale.ip_of(pd.to_numeric(df["IE"], errors="coerce")))
        self.path = path.resolve()
        self.df = df
        self.sha256 = file_hash(path)
        self._prepare()

    def _prepare(self) -> None:
        """The per-row arrays the filters, sorting and lookups use, from self.df (also for the view with the user's
        samples, ownview.py)."""
        df = self.df
        self.n = len(df)
        self.columns = list(df.columns)
        self._in_df = df["default_filter"].fillna(False).astype(bool).to_numpy()
        self._name = df["IUPAC"].fillna("").astype(str).str.lower()
        self._smiles = df[STRUCT].fillna("").astype(str)
        self._smiles_low = self._smiles.str.lower()
        self._doi = df["DOI"].fillna("").astype(str)
        self._doi_low = self._doi.str.lower()
        self._sid = df["sample_id"].astype(str)
        self._sid_up = self._sid.str.upper()
        ik = df["inchikey"] if "inchikey" in df.columns else pd.Series("", index=df.index)
        self._inchikey = ik.fillna("").astype(str)
        self._has_inchikey = "inchikey" in df.columns
        self._facet = {k: df[k].fillna("").astype(str) for k, _ in FACETS}
        self._num = {k: pd.to_numeric(df[k], errors="coerce").to_numpy(float) for k in ("Year", "IE", "IP")}
        self._sid_rank = self._sid.rank(method="first").to_numpy()
        self._row_of = pd.Series(np.arange(self.n), index=self._sid)

    # ------------------------------------------------------------------ description
    def meta(self) -> dict:
        return {"file": self.path.name, "path": str(self.path), "sha256": self.sha256, "rows": self.n,
                "default_filter": int(self._in_df.sum()), "columns": self.columns, "structure_column": STRUCT,
                "derived": DERIVED,
                "scales": {"default": scale.DEFAULT, "explain": scale.EXPLAIN, "ip_cap": scale.IP_CAP}}

    # ------------------------------------------------------------------ filters
    def _parts(self, f: dict) -> dict:
        """One mask per active filter; facet masks are keyed 'facet:<column>' so that a facet's own counts can leave
        that facet out."""
        check_filters(f)
        parts = {}
        sel = f.get("df", "all")
        if sel == "on":
            parts["df"] = self._in_df
        elif sel == "off":
            parts["df"] = ~self._in_df
        for k, _ in FACETS:
            vals = (f.get("facets") or {}).get(k)
            if vals:
                parts["facet:" + k] = self._facet[k].isin([str(v) for v in vals]).to_numpy()
        text = (f.get("text") or "").strip().lower()
        if text:
            parts["text"] = (self._name.str.contains(text, regex=False) |
                             self._smiles_low.str.contains(text, regex=False)).to_numpy()
        doi = (f.get("doi") or "").strip().lower()
        if doi:
            parts["doi"] = self._doi_low.str.contains(doi, regex=False).to_numpy()
        sid = (f.get("sid") or "").strip().upper()
        if sid:
            parts["sid"] = self._sid_up.str.contains(sid, regex=False).to_numpy()
        keys = f.get("structures")          # InChIKeys, e.g. a selection on the map
        if keys:
            keys = [keys] if isinstance(keys, str) else keys
            parts["structures"] = self._inchikey.isin([str(k) for k in keys]).to_numpy()
        for key, col in (("year", "Year"), ("ie", "IE"), ("ip", "IP")):
            lo, hi = (list(f.get(key) or []) + [None, None])[:2]
            lo, hi = _num_or_none(lo), _num_or_none(hi)
            if lo is None and hi is None:
                continue
            v = self._num[col]
            m = ~np.isnan(v)
            if lo is not None:
                m &= v >= lo
            if hi is not None:
                m &= v <= hi
            parts[key] = m
        return parts

    def _combine(self, parts: dict, skip: str | None = None) -> np.ndarray:
        m = np.ones(self.n, bool)
        for k, p in parts.items():
            if k != skip:
                m &= p
        return m

    def mask(self, f: dict) -> np.ndarray:
        return self._combine(self._parts(f))

    # ------------------------------------------------------------------ query of the data view
    def query(self, f: dict, sort: str = "sample_id", desc: bool = False, page: int = 0, size: int = 100) -> dict:
        parts = self._parts(f)
        m = self._combine(parts)
        idx = np.flatnonzero(m)
        counts = self._counts(m)

        facets = {}
        for k, _ in FACETS:
            fm = self._combine(parts, "facet:" + k)
            vc = self._facet[k][fm].value_counts()
            chosen = [str(v) for v in ((f.get("facets") or {}).get(k) or [])]
            for v in chosen:
                if v not in vc.index:
                    vc.loc[v] = 0
            facets[k] = [[v, int(c)] for v, c in sorted(vc.items(), key=lambda t: (-t[1], t[0]))]

        idx = self.order(idx, sort, desc)
        size = max(1, min(int(size), 500))
        pages = max(1, math.ceil(len(idx) / size))
        page = max(0, min(int(page), pages - 1))
        rows = [self.table_row(i) for i in idx[page * size:(page + 1) * size]]
        return {"counts": counts, "facets": facets, "page": page, "pages": pages, "size": size, "rows": rows}

    def _counts(self, m: np.ndarray) -> dict:
        """Values, papers, values without DOI and structures of the rows of mask m."""
        doi = self._doi[m]
        # a structure is an InChIKey, as on the map, in the agent tools and in the docs (several isomeric SMILES
        # strings can share one); a table without the column falls back to the SMILES strings
        keys = self._keys()[m]
        return {"values": int(m.sum()), "papers": int(doi[doi != ""].nunique()), "without_doi": int((doi == "").sum()),
                "structures": int(keys[keys != ""].nunique())}

    def _keys(self) -> pd.Series:
        return self._inchikey if self._has_inchikey else self._smiles

    def order(self, idx: np.ndarray, sort: str, desc: bool = False) -> np.ndarray:
        """The row positions idx sorted by a column of SORT_KEYS (others: sample_id); missing values last in both
        directions, ties by sample_id. Used by the data view and the MCP server."""
        key = sort if sort in SORT_KEYS else "sample_id"
        tie = self._sid_rank[idx]
        if key == "sample_id":
            order = np.argsort(-tie if desc else tie, kind="stable")
            return idx[order]
        col = self.df[key].iloc[idx]
        if pd.api.types.is_numeric_dtype(col) or pd.api.types.is_bool_dtype(col):
            v = pd.to_numeric(col, errors="coerce").astype(float).to_numpy()
            missing = np.isnan(v)
            v = np.where(missing, 0.0, v)
            frame = pd.DataFrame({"miss": missing, "v": v, "t": tie})
        else:
            s = col.fillna("").astype(str)
            frame = pd.DataFrame({"miss": (s == "").to_numpy(), "v": s.str.lower().to_numpy(), "t": tie})
        order = frame.sort_values(["miss", "v", "t"], ascending=[True, not desc, True], kind="stable").index.to_numpy()
        return idx[order]

    # ------------------------------------------------------------------ rows
    def table_row(self, i: int) -> dict:
        r = {c: py(self.df.at[i, c]) for c in TABLE}
        r["smiles"] = r[STRUCT]
        value, unit = r.get("conc_value"), r.get("conc_unit")
        if value not in (None, ""):
            r["conc"] = f"{value} {unit or ''}".strip()
        elif r.get("conc_mM") is not None:
            r["conc"] = f"{r['conc_mM']:g} mM"
        else:
            r["conc"] = ""
        return r

    def row(self, sample_id: str) -> dict | None:
        i = self._row_of.get(sample_id)
        if i is None:
            return None
        return {c: py(self.df.at[int(i), c]) for c in self.columns}
