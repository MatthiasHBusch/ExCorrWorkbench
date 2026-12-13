"""Structure search over the distinct structures of a dataset: by name, by exact SMILES or InChIKey, by substructure
(SMARTS or SMILES) and by similarity (Morgan radius 2, Tanimoto).

A structure is one InChIKey (rows without an InChIKey but with a SMILES are keyed by that SMILES). The parsed
molecules and fingerprints are built once per dataset, on first use (about 1 s for the 4,800 structures of the
release), and kept while the dataset lives.

Each record gives the median IP (inhibition power, -log10(1 - IE/100), the default scale) and the median IE of its
values. Counts and medians come from one of three scopes of rows: `default` (the default filter: valid values of one compound
in solution on bare metal), `valid` (`value_ok`) or `all` (every row; counts of all rows, medians still of the valid
values, since rows outside `value_ok` include duplicates and ordinal scores that are not efficiencies).
"""
import re
import threading
import weakref

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from . import chem, scale
from .data import STRUCT, Dataset, py

RDLogger.DisableLog("rdApp.*")

INCHIKEY = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
SKELETON = re.compile(r"^[A-Z]{14}$")
# syntax that only SMARTS uses (RDKit's SMILES reader accepts some of it, e.g. "~" and "[#7]", and then reads it
# differently): any bond, atomic numbers, logical operators, recursion, wildcards, atom primitives in brackets
SMARTS_ONLY = re.compile(r"[~;&!$*,]|\[#|\[[^\]]*(?:[XDvxr]\d|R\d?(?![a-z]))[^\]]*\]")
RADIUS, NBITS = 2, 2048
KINDS = ("auto", "name", "smiles", "inchikey", "substructure", "similarity")
SCOPES = ("default", "valid", "all")
MAX_TOP = 200


class SearchError(ValueError):
    """The query cannot be used; the message says why, in words for the user."""


def _check_size(text: str, smarts: bool = False) -> None:
    """A structure above the size limit (chem.py) is refused before RDKit works on it."""
    problem = chem.size_problem(text, smarts)
    if problem:
        raise SearchError(problem)


def _parent(mol):
    """Largest fragment by heavy atoms: the counter-ion of a salt should not decide its similarity."""
    if len(Chem.GetMolFrags(mol)) < 2:
        return mol
    try:
        frags = Chem.GetMolFrags(mol, asMols=True)
    except Exception:  # a fragment that does not sanitize on its own: keep the whole structure
        return mol
    return max(frags, key=lambda m: m.GetNumHeavyAtoms())


_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=RADIUS, fpSize=NBITS)


def fingerprint(mol):
    return _FPGEN.GetFingerprint(_parent(mol))


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    """A text column as plain strings, '' where missing or where the build lacks the column."""
    if name not in df.columns:
        return pd.Series([""] * len(df), index=df.index, dtype=object)
    return df[name].fillna("").astype(str)


def _bool(df: pd.DataFrame, name: str, default: bool) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), default)
    return df[name].fillna(False).astype(bool).to_numpy()


def paper_key(df: pd.DataFrame) -> np.ndarray:
    """The paper of each row, as the paper's code defines it (rankm.paper_key): the DOI where it is one (holds a
    '/'), else the reference text, else the source block."""
    doi = _col(df, "DOI").to_numpy(object)
    ref = _col(df, "References").to_numpy(object)
    block = _col(df, "source_block").to_numpy(object)
    is_doi = np.array(["/" in x for x in doi], bool)
    return np.where(is_doi, doi, np.where(ref != "", "ref:" + ref.astype(str), "noref:" + block.astype(str))).astype(object)


class StructureIndex:
    """The distinct structures of one dataset with names, counts, molecules and fingerprints."""

    def __init__(self, ds: Dataset):
        df = ds.df
        smiles = _col(df, STRUCT).to_numpy(object)
        ik = _col(df, "inchikey").to_numpy(object)
        key = np.where(ik != "", ik, np.where(smiles != "", "smiles:" + smiles.astype(str), ""))
        self.row_key = key                                    # structure key per row of the dataset ("" = none)
        has = key != ""
        self._with_key = np.flatnonzero(has)
        self._groups = pd.Series(self._with_key).groupby(key[has]).indices
        ok = _bool(df, "value_ok", True)
        in_df = _bool(df, "default_filter", False)
        t = pd.DataFrame({"key": key, "smiles": smiles, "name": _col(df, "IUPAC").to_numpy(object),
                          "ck": _col(df, "compound_key").to_numpy(object), "base": _col(df, "BaseMaterial").to_numpy(object),
                          "doi": paper_key(df),
                          "ie": pd.to_numeric(df["IE"], errors="coerce").to_numpy(float)})
        t["ip"] = scale.ip_of(t["ie"].to_numpy())
        t = t[has]
        ok, in_df = ok[has], in_df[has]

        # one representative SMILES and name per structure: the most frequent one
        rep = (t.groupby(["key", "smiles"]).size().reset_index(name="n")
               .sort_values(["key", "n", "smiles"], ascending=[True, False, True]).drop_duplicates("key"))
        s = rep[["key", "smiles"]].reset_index(drop=True)
        names = (t[t.name != ""].groupby(["key", "name"]).size().reset_index(name="n")
                 .sort_values(["key", "n", "name"], ascending=[True, False, True]))
        name_lists = names.groupby("key")["name"].agg(list)
        s["names"] = s["key"].map(name_lists).apply(lambda v: v if isinstance(v, list) else [])
        s["name"] = s["names"].apply(lambda v: v[0] if v else "")
        s["compound_key"] = s["key"].map(t.drop_duplicates("key").set_index("key")["ck"]).fillna("")
        s["inchikey"] = s["key"].where(~s["key"].str.startswith("smiles:"), "")
        s["n_all"] = s["key"].map(t.groupby("key").size()).fillna(0).astype(int)
        for scope, m in (("default", in_df), ("valid", ok)):
            sub = t[m]
            g = sub.groupby("key")
            s[f"n_{scope}"] = s["key"].map(g.size()).fillna(0).astype(int)
            s[f"papers_{scope}"] = s["key"].map(g["doi"].nunique()).fillna(0).astype(int)
            s[f"ip_{scope}"] = s["key"].map(g["ip"].median())
            s[f"ie_{scope}"] = s["key"].map(g["ie"].median())
            metals = (sub.groupby(["key", "base"]).size().reset_index(name="n")
                      .sort_values(["key", "n", "base"], ascending=[True, False, True]))
            metals["txt"] = metals["base"] + " " + metals["n"].astype(str)
            s[f"metals_{scope}"] = s["key"].map(metals.groupby("key")["txt"].agg(", ".join)).fillna("")
        self.s = s
        self.pos = {k: i for i, k in enumerate(s["key"])}
        self.names_low = ["\n".join(v).lower() for v in s["names"]]

        self.mols = [Chem.MolFromSmiles(x) if x else None for x in s["smiles"]]
        self.fps = [fingerprint(m) if m is not None else None for m in self.mols]
        self._fp_idx = [i for i, f in enumerate(self.fps) if f is not None]
        self._fp_list = [self.fps[i] for i in self._fp_idx]

    def __len__(self):
        return len(self.s)

    # ------------------------------------------------------------------ records
    def record(self, i: int, scope: str = "default") -> dict:
        """One structure as the agent and the pages get it."""
        r = self.s.iloc[i]
        st = "default" if scope == "default" else "valid"
        out = {"inchikey": r["inchikey"] or None, "name": r["name"], "smiles": r["smiles"],
               "compound_key": r["compound_key"] or None,
               "values": int(r[f"n_{st}"]), "papers": int(r[f"papers_{st}"]), "metals": r[f"metals_{st}"],
               "ip_median": py(r[f"ip_{st}"]), "ie_median": py(r[f"ie_{st}"])}
        if out["ip_median"] is not None:
            out["ip_median"] = round(out["ip_median"], 2)
        if out["ie_median"] is not None:
            out["ie_median"] = round(out["ie_median"], 1)
        if len(r["names"]) > 1:
            out["other_names"] = r["names"][1:4]
        if scope == "all":
            out["rows_all"] = int(r["n_all"])
        return out

    def _in_scope(self, scope: str) -> np.ndarray:
        if scope == "default":
            return self.s["n_default"].to_numpy() > 0
        if scope == "valid":
            return self.s["n_valid"].to_numpy() > 0
        return np.ones(len(self.s), bool)

    def _by_values(self, idx, scope):
        st = "default" if scope == "default" else "valid"
        n = self.s[f"n_{st}"].to_numpy()
        return sorted(idx, key=lambda i: (-n[i], self.s["name"].iat[i], i))

    def same_compound(self, i: int) -> list[int]:
        """Other structures with the compound key of structure i (salts, tautomers, stereo forms of one compound)."""
        ck = self.s["compound_key"].iat[i]
        if not ck:
            return []
        return [j for j in np.flatnonzero(self.s["compound_key"].to_numpy() == ck) if j != i]

    def rows_of(self, i: int) -> np.ndarray:
        """Row numbers of the dataset that hold structure i."""
        return self._with_key[self._groups[self.s["key"].iat[i]]]

    # ------------------------------------------------------------------ searches (lists of (position, score))
    def by_name(self, text: str) -> list[tuple[int, float | None]]:
        q = text.strip().lower()
        if not q:
            raise SearchError("The name is empty.")
        hits = []
        word = re.compile(r"(^|[^a-z])" + re.escape(q) + r"($|[^a-z])")
        for i, names in enumerate(self.names_low):
            if q not in names:
                continue
            lines = names.split("\n")
            rank = 0 if q in lines else 1 if any(x.startswith(q) for x in lines) else 2 if word.search(names) else 3
            hits.append((i, rank))
        return [(i, None) for i, _ in sorted(hits, key=lambda t: (t[1], -self.s["n_valid"].iat[t[0]], t[0]))]

    def by_inchikey(self, key: str) -> list[tuple[int, float | None]]:
        k = key.strip().upper()
        if INCHIKEY.match(k):
            i = self.pos.get(k)
            return [] if i is None else [(i, None)]
        if SKELETON.match(k):
            return [(i, None) for i, x in enumerate(self.s["inchikey"]) if x[:14] == k]
        raise SearchError(f"{key!r} is not an InChIKey (27 characters, AAAAAAAAAAAAAA-BBBBBBBBBB-C) "
                          "nor its first block (14 letters).")

    def by_smiles(self, smiles: str) -> tuple[list, list]:
        """Exact matches (same InChIKey) and related structures (same first InChIKey block: other stereo or
        protonation forms)."""
        _check_size(smiles.strip())
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            raise SearchError(f"RDKit cannot read the SMILES {smiles!r}.")
        key = Chem.MolToInchiKey(mol)
        exact = [(self.pos[key], None)] if key in self.pos else []
        if not key:                                         # InChI fails for a few exotic structures
            can = Chem.MolToSmiles(mol)
            exact = [(i, None) for i, m in enumerate(self.mols) if m is not None and Chem.MolToSmiles(m) == can]
        done = {i for i, _ in exact}
        related = [(i, None) for i, x in enumerate(self.s["inchikey"]) if key and x[:14] == key[:14] and i not in done]
        return exact, related

    def by_substructure(self, query: str, as_smarts: bool | None = None) -> list[tuple[int, float | None]]:
        """as_smarts None: SMARTS if the query uses SMARTS-only syntax, else SMILES if RDKit reads it as one (so
        that a Kekulé ring matches aromatic rings; any hydrogen count matches), else SMARTS."""
        q = query.strip()
        if as_smarts is None and SMARTS_ONLY.search(q):
            as_smarts = True
        patt = None
        if as_smarts is not True:
            _check_size(q)
            patt = Chem.MolFromSmiles(q)
        if patt is None and as_smarts is not False:
            _check_size(q, smarts=True)
            patt = Chem.MolFromSmarts(q)
        if patt is None:
            raise SearchError(f"RDKit reads {query!r} neither as SMILES nor as SMARTS.")
        return [(i, None) for i, m in enumerate(self.mols) if m is not None and m.HasSubstructMatch(patt)]

    def by_similarity(self, smiles: str, threshold: float = 0.5) -> list[tuple[int, float]]:
        _check_size(smiles.strip())
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            raise SearchError(f"RDKit cannot read the SMILES {smiles!r}.")
        sims = DataStructs.BulkTanimotoSimilarity(fingerprint(mol), self._fp_list)
        hits = [(self._fp_idx[j], float(v)) for j, v in enumerate(sims) if v >= threshold]
        return sorted(hits, key=lambda t: (-t[1], t[0]))

    # ------------------------------------------------------------------ one entry point
    def search(self, query: str, kind: str = "auto", scope: str = "default", threshold: float = 0.5, top: int = 20,
               as_smarts: bool | None = None) -> dict:
        if kind not in KINDS:
            raise SearchError(f"kind must be one of {', '.join(KINDS)}.")
        if scope not in SCOPES:
            raise SearchError(f"scope must be one of {', '.join(SCOPES)}.")
        q = (query or "").strip()
        if not q:
            raise SearchError("The query is empty.")
        if kind != "name" and len(q) > chem.MAX_SMILES_CHARS:      # before any parse (see chem.py)
            raise SearchError(f"The query has {len(q):,} characters; a SMILES, SMARTS or InChIKey may have at most "
                              f"{chem.MAX_SMILES_CHARS:,}.")
        top = max(1, min(int(top), MAX_TOP))
        threshold = float(min(max(threshold, 0.0), 1.0))
        notes = []
        related = []
        if kind == "auto":
            # an InChIKey, else a SMILES (no blank, RDKit reads it), else a name; a word that happens to be a SMILES
            # ("BOC") and matches no structure is tried as a name as well
            if INCHIKEY.match(q.upper()) or (SKELETON.match(q) is not None):
                kind = "inchikey"
                hits = self.by_inchikey(q)
                if not hits and SKELETON.match(q) and Chem.MolFromSmiles(q) is not None:
                    kind = "smiles"                 # 14 capitals that match no key: a SMILES such as CCCCCCCCCCCCCC
                    hits, related = self.by_smiles(q)
            elif " " not in q and Chem.MolFromSmiles(q) is not None:
                kind = "smiles"
                hits, related = self.by_smiles(q)
                if not hits and not related and q.isalpha():
                    by_name = self.by_name(q)
                    if by_name:
                        kind, hits = "name", by_name
            else:
                kind = "name"
                hits = self.by_name(q)
            notes.append(f"query read as {kind}")
        elif kind == "name":
            hits = self.by_name(q)
        elif kind == "inchikey":
            hits = self.by_inchikey(q)
        elif kind == "smiles":
            hits, related = self.by_smiles(q)
        elif kind == "substructure":
            hits = self.by_substructure(q, as_smarts)
        else:
            hits = self.by_similarity(q, threshold)

        keep = self._in_scope(scope)
        outside = sum(1 for i, _ in hits if not keep[i])
        hits = [(i, s) for i, s in hits if keep[i]]
        if kind in ("substructure", "inchikey"):
            hits = [(i, None) for i in self._by_values([i for i, _ in hits], scope)]
        res = []
        for i, s in hits[:top]:
            r = self.record(i, scope)
            if s is not None:
                r["similarity"] = round(s, 3)
            res.append(r)
        out = {"query": q, "kind": kind, "scope": scope, "matched": len(hits), "shown": len(res), "results": res}
        if kind == "similarity":
            out["threshold"] = threshold
            out["fingerprint"] = f"Morgan radius {RADIUS}, {NBITS} bits, of the largest fragment; Tanimoto"
        if related:
            rel = [self.record(i, scope) for i, _ in related if keep[i]][:top]
            if rel:
                out["related"] = rel
                notes.append("related: same first InChIKey block (other stereo, isotope or protonation form)")
        if outside:
            notes.append(f"{outside} further matching structures have no rows in scope '{scope}'"
                         + ("; scope 'valid' or 'all' shows them" if scope != "all" else ""))
        if len(hits) > len(res):
            notes.append(f"{len(hits) - len(res)} more matches not shown (raise top, at most {MAX_TOP}, or narrow the query)")
        if kind == "smiles" and not hits and not related:
            notes.append("no structure of the data has this InChIKey; kind 'similarity' finds the nearest ones")
        if notes:
            out["notes"] = notes
        return out


# one index per dataset, built on first use; the lock keeps two first calls from building it twice
_INDEX: "weakref.WeakKeyDictionary[Dataset, StructureIndex]" = weakref.WeakKeyDictionary()
_LOCK = threading.Lock()


def index_for(ds: Dataset) -> StructureIndex:
    with _LOCK:
        idx = _INDEX.get(ds)
        if idx is None:
            idx = _INDEX[ds] = StructureIndex(ds)
        return idx


def search(ds: Dataset, query: str, **kw) -> dict:
    return index_for(ds).search(query, **kw)
