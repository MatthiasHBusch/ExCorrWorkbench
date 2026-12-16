"""The data view and the map with the user's own samples (the page "Your data", own.py) among the rows of ExCorr 2.0.

The release (data.Dataset, `app.state.dataset`) stays the release alone: nothing here writes to it, to its file or to
the files of the map. The view is built in memory, only for the pages that ask for it (the switch "show my samples"):

    OwnView(release, samples, labels)   the release rows unchanged and in their order (the first `n_release` rows,
                                        so every mask and row position of the release stays valid), followed by one
                                        row per stored sample in the release's columns and dtypes (categorical
                                        columns get the new categories appended). An own row has sample_id
                                        "own:<own_id>" (release ids never start so), source_block "own", the
                                        boolean column `own` (False for the release rows), default_filter and
                                        value_ok True when a model can learn from it (training.usable: a readable
                                        structure and a finite IE of at most 100 %), compound_key = the first block
                                        of its InChIKey, and empty or missing cells in the columns the store does not
                                        have. Its provenance (import label, file, row of the file, date added, the
                                        import's messages) is kept beside the frame.
    Views                               the cache of one app: the view of the current store, rebuilt when the
                                        release object or the store files change (path, modification time and size
                                        of samples.parquet and batches.json), else reused; a store that cannot be
                                        read (own.StoreUnavailable) gives no view and the message for the page.
    Views.map(md, view)                 the map's part: a space.Space over the view, and positions for the structures
                                        only the user's samples hold (space.place_structures in memory, never stored),
                                        rebuilt when the view or the layout changes.

Counts of the data view keep the release's numbers (values, papers, structures of the release rows chosen) and give
the own rows separately (counts["own"]).
"""
import threading

import numpy as np
import pandas as pd

from . import own, scale, space, training
from .data import Dataset

BLOCK = "own"                  # source_block of an own row
PREFIX = "own:"                # sample_id of an own row: PREFIX + own_id
LABEL = "your samples"         # how the pages name the block


def _cast(values, dtype, n: int) -> pd.Series:
    """values as a column of the release's dtype; missing (training._missing) when they do not convert."""
    s = pd.Series(values, index=range(n))
    try:
        if pd.api.types.is_bool_dtype(dtype):
            return s.astype(object).where(s.notna(), False).map(bool).astype(dtype)
        if pd.api.types.is_numeric_dtype(dtype):
            return pd.to_numeric(s, errors="coerce").astype(dtype)
        return s.astype(object).where(s.notna(), None).astype(dtype)
    except (TypeError, ValueError):
        return training._missing(dtype, n)


class OwnView(Dataset):
    """The release rows followed by the user's samples (see the module text). Queries, facets, sorting and rows work
    as on the release; `own` marks the own rows."""

    def __init__(self, release: Dataset, samples: pd.DataFrame, labels: dict | None = None):
        labels = labels or {}
        rel = release.df
        s = samples.reset_index(drop=True)
        k = len(s)
        ok = training.usable(s) if k else np.zeros(0, bool)
        ik = s["inchikey"].fillna("").astype(str) if "inchikey" in s.columns else pd.Series([""] * k)
        skel = (s["inchikey_skeleton"].fillna("").astype(str) if "inchikey_skeleton" in s.columns
                else ik.str.split("-").str[0])
        given = {c: s[c].to_numpy() for c in s.columns if c in rel.columns}
        given.update({
            "sample_id": (PREFIX + s["own_id"].astype(str)).to_numpy(),
            "source_block": np.full(k, BLOCK, dtype=object),
            "default_filter": ok, "value_ok": ok,
            "compound_key": skel.to_numpy(),
            "IP": scale.ip_of(pd.to_numeric(s["IE"], errors="coerce").to_numpy(float)),
        })
        mine, base = {}, {}
        for c in rel.columns:
            dt = rel[c].dtype
            if isinstance(dt, pd.CategoricalDtype):
                vals = pd.Series(given[c] if c in given else [None] * k, dtype=object)
                new = sorted(set(vals.dropna().astype(str)) - set(map(str, dt.categories)))
                col = rel[c].cat.add_categories(new) if new else rel[c]
                base[c] = col
                mine[c] = pd.Series(pd.Categorical(vals.where(vals.isna(), vals.astype(str)),
                                                   categories=col.cat.categories), index=range(k))
            elif c in given:
                mine[c] = _cast(given[c], dt, k)
            else:
                mine[c] = training._missing(dt, k)
        head = rel.assign(**base) if base else rel
        df = pd.concat([head, pd.DataFrame(mine, index=range(k))[list(rel.columns)]], ignore_index=True)
        for c in rel.columns:                 # a dtype the concatenation widened: back to the release's (or its own)
            want = base[c].dtype if c in base else rel[c].dtype
            if df[c].dtype != want:
                try:
                    df[c] = df[c].astype(want)
                except (TypeError, ValueError):
                    pass
        self.release = release
        self.path, self.sha256 = release.path, release.sha256
        self.df = df
        self.n_release = release.n
        self.own_count = k
        self.own_usable = int(ok.sum())
        self.own = np.zeros(len(df), bool)
        self.own[release.n:] = True
        if "own" not in df.columns:
            df["own"] = self.own
        # provenance of the own rows, by position after the release rows (a dict per row only when one is asked for)
        text = lambda c: s[c].fillna("").astype(str).tolist() if c in s.columns else [""] * k
        self._prov = {c: text(c) for c in ("own_id", "batch", "added_at", "origin", "messages")}
        self._prov["row"] = pd.to_numeric(s["row"], errors="coerce").tolist() if "row" in s.columns else [None] * k
        self._prov["reason"] = training._reasons(s) if k else []
        self._labels = labels
        self.own_labels = [str((labels.get(b) or {}).get("label") or "(no record)") for b in self._prov["batch"]]
        self._prepare()
        self._space = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ the data view
    def _counts(self, m: np.ndarray) -> dict:
        c = super()._counts(m & ~self.own)                  # the release's numbers, as without the own rows
        mo = m & self.own
        keys = self._keys()[mo]
        c["own"] = {"samples": int(mo.sum()), "usable": int((mo & self._in_df).sum()),
                    "structures": int(keys[keys != ""].nunique())}
        return c

    def table_row(self, i: int) -> dict:
        r = super().table_row(i)
        if i >= self.n_release:
            r["own"] = True
            r["own_label"] = self.own_labels[i - self.n_release]
        return r

    def row(self, sample_id: str) -> dict | None:
        if not str(sample_id).startswith(PREFIX):
            return self.release.row(sample_id)
        r = super().row(sample_id)
        if r is not None:
            r["own_sample"] = self.own_info(int(self._row_of[sample_id]) - self.n_release)
        return r

    def own_info(self, j: int) -> dict:
        """Provenance of the j-th own row: import label and file, row of the file, date added, the import's messages,
        and whether a model can learn from it (else the reason)."""
        p = self._prov
        b = p["batch"][j]
        row = p["row"][j]
        return {"own_id": p["own_id"][j], "batch": b, "label": self.own_labels[j],
                "file": str((self._labels.get(b) or {}).get("file") or ""),
                "row": None if row is None or row != row else int(row),
                "added_at": p["added_at"][j], "origin": p["origin"][j],
                "messages": [m for m in p["messages"][j].split(" | ") if m],
                "usable": not p["reason"][j], "reason": p["reason"][j]}

    # ------------------------------------------------------------------ the map
    def space(self) -> space.Space:
        """The map's per-row codes over the view (made at the first map request of this view)."""
        with self._lock:
            if self._space is None:
                self._space = space.Space(self)
            return self._space


def labels() -> dict:
    """batch id -> its entry of batches.json (label, file, ...)."""
    return {b["id"]: b for b in own._read_batches()}


def _stat(p):
    try:
        st = p.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def signature() -> tuple:
    """What tells a change of the store cheaply: path, modification time and size of its two files."""
    return (str(own.samples_path()), _stat(own.samples_path()), _stat(own.batches_path()))


class Views:
    """The view of the current store for one app (see the module text); thread-safe."""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._view = None
        self._error = None
        self._map = None              # (MapData, view, layout, (space, placed, own-only keys))
        self.builds = 0               # how often a view was built (the tests count it)

    def get(self, release: Dataset) -> tuple[OwnView | None, str | None]:
        """(view, None) when the store holds samples; (None, None) when it holds none; (None, message) when it cannot
        be read now (the pages show the release alone and the message)."""
        with self._lock:
            sig = signature()
            key = (id(release), sig)
            if self._key == key and self._view is not None and self._view.release is release:
                return self._view, None
            if self._key == key and self._view is None and self._error is None:
                return None, None
            if sig[1] is None:                                   # no store file: no samples
                self._key, self._view, self._error = key, None, None
                return None, None
            try:
                samples = own.samples()
                lab = labels() if len(samples) else {}
            except own.StoreUnavailable as e:
                self._key, self._view, self._error = None, None, str(e)        # asked again at the next request
                return None, self._error
            self._key, self._error = key, None
            self._view = OwnView(release, samples, lab) if len(samples) else None
            self.builds += 1 if self._view is not None else 0
            self._map = None
            return self._view, None

    def map(self, md, view: OwnView, layout) -> tuple:
        """(space over the view, placed positions of the release plus those of the structures only the user's
        samples hold, set of those InChIKeys). Rebuilt when the map data, the view or the layout changes."""
        with self._lock:
            hit = self._map
            if hit is not None and hit[0] is md and hit[1] is view and hit[2] is layout:
                return hit[3]
        sp = view.space()
        known = set(md.space.keys)                               # every structure of the release
        smiles = sp.structure_smiles(view.own)
        only = smiles[~smiles.index.isin(list(known))]
        extra = space.place_structures(layout, only) if len(only) else None
        parts = [p for p in (md.placed, extra) if p is not None and len(p)]
        placed = pd.concat(parts) if parts else md.placed
        res = (sp, placed, frozenset(only.index))
        with self._lock:
            self._map = (md, view, layout, res)
        return res


def views(app) -> Views:
    v = getattr(app.state, "own_views", None)
    if v is None:
        v = app.state.own_views = Views()
    return v


def own_columns(sp: space.Space, view: OwnView, mask: np.ndarray, keys: list, only: frozenset) -> dict:
    """Per point (InChIKey in `keys`): the number of the user's rows in `mask` behind it, and whether only the user's
    samples hold the structure."""
    sel = np.asarray(mask, bool) & view.own & (sp.key_codes >= 0)
    n = pd.Series(sp.key_codes[sel]).value_counts()
    n.index = sp.keys[n.index.to_numpy()]
    return {"own_rows": [int(x) for x in n.reindex(keys).fillna(0).to_numpy()],
            "own_only": [k in only for k in keys]}
