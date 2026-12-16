"""MCP server of the ExCorr Workbench: an agent (Claude Desktop) reads the data, searches structures, compares values
inside papers and reads the documentation; with the web app running, it also acts in the app beside the user (see
what the user sees, steer the open page, add samples, lead a campaign; agent_tools.py), as far as the agent level the
user set in the page header allows (agent.py). stdio transport.

    excorr-workbench-mcp [--data excorr_v2_0.parquet]
    python -m excorr_workbench.mcp_server [--data ...]

The data file comes from --data, else the environment variable EXCORR2_DATA, else the file chosen in the web app
(config.json) if it still exists, else the release downloaded into the data folder (config.data_source, the same
lookup as the web app). It is loaded on first use (and warmed in a background thread at start), so the server answers the
client's handshake at once; without a usable file every data tool says how to set one. Nothing may be printed to
stdout: that is the protocol channel (logs go to stderr).

The tool functions live in `Tools` and return dicts, so that tests call them in-process; `build_server` wraps them
for MCP and renders every answer as JSON text within MAX_CHARS characters, saying what was cut.
"""
import argparse
import copy
import difflib
import json
import logging
import os
import pathlib
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field
from rdkit import Chem

from . import __version__, agent_tools, chem, config, evidence, helpdocs, search
from .data import FACETS, FILTER_KEYS, SORT_KEYS, STRUCT, Dataset, DataError, py

log = logging.getLogger("excorr_workbench.mcp")

MAX_CHARS = 50_000          # one answer; about 12,000 tokens of the agent's context
DOC_CHARS = 20_000          # one call of read_docs
# a tool's advice to raise its count ("raise top, at most 200, or narrow the query"): dropped when the count was
# lowered to fit MAX_CHARS (Tools._fitted), since a higher count would not fit
RAISE = re.compile(r"raise (?:top|max_rows|max_cells|limit)(?:, at most [0-9]+,| \(at most [0-9]+\))? or ")
WEB_URL = "http://127.0.0.1:8750"
KNOWN_BUILDS = {
    "f51ccae9a5cf": "ExCorr 2.0 build of 2 December 2026 (structure column isomeric_SMILES)",
}
FACET_COLS = [k for k, _ in FACETS]
ROW_SORTS = {"IP", "IE", "year", "paper", "sample_id"}
BLOCKS = {
    "excorr_v1": "rows of ExCorr 1, read against their paper where it was available",
    "excorr_added": "values added in that reading (the paper's value for the method a row of ExCorr 1 named)",
    "cordata": "measurements of CORDATA that ExCorr 1 did not hold, read against their paper",
    "mined": "values of the papers of the Gong collection, extracted again from the papers (ids M...), and a pass "
             "over films, coatings and vapour-phase tests (ids K...)",
    "mined_search": "values of 26 sources from a literature search (ids N...)",
}
HOW_TO_SET_DATA = [
    "Normally the installation downloads the release into the data folder (command excorr-workbench --download), "
    "where this server finds it by itself.",
    "Claude Desktop extension: Settings > Extensions > ExCorr Workbench > 'ExCorr 2.0 data file', choose "
    "excorr_v2_0.parquet, then turn the extension off and on.",
    "Or start the web app (command excorr-workbench) and choose the file there (button 'Choose the file...', a file "
    "dialog); it is remembered and this server picks it up at the next tool call.",
    "Or start this server with --data <path to excorr_v2_0.parquet>, or set the environment variable EXCORR2_DATA.",
]
INSTRUCTIONS = """\
ExCorr Workbench gives read access to ExCorr 2.0, a database of inhibition efficiencies (IE, %) of corrosion
inhibitors from the literature. One row is one efficiency of one compound on one metal in one medium under one set of
conditions, measured by one method, with its source (DOI and locator: table, row, column or sentence of the paper).

Values are given as IP, the inhibition power -log10(1 - IE/100) (IP 1 = 90 %, 2 = 99 %, 0 = no effect, negative =
accelerator; IE capped at 99.99 %), the scale the paper models on, and as IE in percent as printed. Prefer IP when
you compare or average: 90 % to 99 % is the same step as 99 % to 99.9 %. Quote IE as well, since papers report it.
Do not filter by value unless the user asks: the data hold all corrosion modulators, accelerators included, and a
lower bound would hide the compounds that make corrosion worse.

Use dataset_overview for the scope, search_compounds to find structures (name, SMILES, InChIKey, substructure,
similarity), get_compound for what is known about one compound, query_measurements for filtered rows, and
compare_in_cells to compare compounds inside one paper under identical conditions, which is more reliable than
comparing values of different papers. get_workspace_state, list_docs and read_docs tell what the workbench can do now.

Give the DOI and locator with every value you quote. The values were read from the papers by language models; a
check by hand of a random sample found no wrong value but cannot exclude rare errors: say so when a conclusion
rests on few values, and point the user to the paper.
The tools above only read the data file. While the web app of the workbench runs, further tools act in it beside the
user: pages (what the user sees), open_page, set_view and show_note (steer the open page), own_* (the user's own
samples), models_status, predict and prepare_models (the models of the page Predict, with their uncertainty metrics),
campaign_* and job_* (active-learning campaigns), and guide (the steps of a campaign, to lead the user through it).
The user sets in the page header what an agent may do: off, look, steer, edit or run. Each of these tools names the
level it needs; a refused call changes nothing and says so: then ask the user, never work around it. Enter a measured
result only with the value the user told you; a prediction is never a measurement."""


class NoData(Exception):
    """No usable data file; the message says why."""


# ---------------------------------------------------------------------- output
def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=py)


def _largest_list(obj, path=""):
    """(path, list) of the list with the longest JSON text inside obj; lists of one item do not count."""
    best = (None, None, 0)
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, list):
        items = enumerate(obj)
        if len(obj) > 1:
            best = (path, obj, len(_dumps(obj)))
    else:
        return best
    for k, v in items:
        if isinstance(v, (dict, list)):
            sub = _largest_list(v, f"{path}[{k}]" if isinstance(k, int) else (f"{path}.{k}" if path else str(k)))
            if sub[2] > best[2]:
                best = sub
    return best


def render(obj, budget: int = MAX_CHARS) -> str:
    """JSON text of a tool answer within `budget` characters: the largest lists are shortened first, and the answer
    then begins with a "cut" note that says what is missing."""
    text = _dumps(obj)
    if len(text) <= budget or not isinstance(obj, dict):
        return text if len(text) <= budget else text[:budget] + f" ... [cut at {budget} characters]"
    obj = copy.deepcopy(obj)
    cuts = {}
    for _ in range(40):
        path, lst, size = _largest_list(obj)
        if lst is None:
            break
        n = len(lst)
        keep = max(1, min(n - 1, int(n * (1 - (len(text) - budget) / size) * 0.97)))
        cuts[path] = (cuts.get(path, (n, n))[0], keep)
        del lst[keep:]
        text = _dumps(obj)
        if len(text) <= budget - 400:
            break
    notes = [f"{p or 'list'}: {k} of {n} items shown" for p, (n, k) in cuts.items()]
    out = {"cut": notes + [f"the answer was cut to stay under {budget:,} characters; narrow the query, lower the "
                           "limit or use offset to see the rest"]}
    out.update(obj)
    text = _dumps(out)
    return text if len(text) <= budget else text[:budget] + f" ... [cut at {budget} characters]"


def _clean_arg(v: str | None) -> str | None:
    """A --data value as hosts pass it: empty, or a placeholder the host did not fill (${user_config...}), is none."""
    if v is None:
        return None
    v = v.strip().strip('"').strip("'").strip()
    return None if not v or v.startswith("${") else v


# ---------------------------------------------------------------------- state
class Workbench:
    """What the tools work on: the data file (loaded on first use; loaded again when the chosen file changes) and the
    address of the web app."""

    def __init__(self, data_arg: str | None = None, dataset: Dataset | None = None, web_url: str = WEB_URL):
        self.data_arg = _clean_arg(data_arg)
        self.web_url = web_url.rstrip("/")
        self._ds = dataset
        self._fixed = dataset is not None              # a dataset handed in (tests) is never replaced
        self._source = "handed in" if dataset is not None else None
        self._failed = None                            # (path, mtime, message) of the last file that failed
        self._lock = threading.RLock()
        self._overview = {}
        # agent (stage 4): the way to the running web app for the tools of agent_tools.py (tests put a client here)
        self.app = agent_tools.HttpApp(self.app_url)

    def app_url(self) -> str:
        """The address of the running web app: the one given; with the default address, the port of the note of a
        running workbench (launcher.read_note) when that answers and the default does not."""
        if self.web_url != WEB_URL.rstrip("/"):
            return self.web_url
        from . import launcher
        port = launcher.read_note().get("port")
        if isinstance(port, int) and f"http://127.0.0.1:{port}" != self.web_url \
                and not probe_web(self.web_url, 0.3)["running"] and probe_web(f"http://127.0.0.1:{port}", 0.3)["running"]:
            return f"http://127.0.0.1:{port}"
        return self.web_url

    def _path(self) -> tuple[pathlib.Path | None, str | None]:
        """The same lookup as the web app (config.data_source), so both use the same file."""
        path, how = config.data_source(self.data_arg)
        if how and how.startswith("command line"):
            how = "command line (--data; in Claude Desktop the extension setting)"
        return path, how

    def dataset(self) -> Dataset:
        with self._lock:
            if self._fixed:
                return self._ds
            path, source = self._path()
            if self._ds is not None and (path is None or _same_file(path, self._ds.path)):
                return self._ds
            if path is None:
                raise NoData("No data file is chosen yet.")
            mtime = _mtime(path)
            if self._failed and self._failed[:2] == (str(path), mtime):
                if self._ds is not None:
                    return self._ds
                raise NoData(self._failed[2])
            t0 = time.perf_counter()
            try:
                ds = Dataset(path)
            except DataError as e:
                self._failed = (str(path), mtime, str(e))
                if self._ds is not None:              # keep answering from the file that worked
                    log.warning("keeping %s: %s", self._ds.path, e)
                    return self._ds
                raise NoData(str(e)) from None
            log.info("loaded %s (%d rows) in %.1f s", ds.path, ds.n, time.perf_counter() - t0)
            self._ds, self._source, self._failed = ds, source, None
            self._overview.clear()
            return ds

    def index(self) -> search.StructureIndex:
        return search.index_for(self.dataset())

    def warm(self) -> None:
        """Load the data, the structure index and the cells before the first question (runs in a thread)."""
        try:
            ds = self.dataset()
            search.index_for(ds)
            evidence.frame(ds)
        except NoData as e:
            log.info("no data yet: %s", e)
        except Exception:  # a warm-up failure must not stop the server; the tools report it when called
            log.exception("warm-up failed")

    def data_state(self) -> dict:
        try:
            ds = self.dataset()
        except NoData as e:
            path, source = self._path()
            return {"loaded": False, "problem": str(e), "path_tried": str(path) if path else None,
                    "path_from": source, "how_to_set": HOW_TO_SET_DATA}
        sha = ds.sha256[:12]
        return {"loaded": True, "file": ds.path.name, "path": str(ds.path), "path_from": self._source,
                "sha256": sha, "build": KNOWN_BUILDS.get(sha, "a build this version does not know; counts in the "
                                                               "documentation may differ"),
                "rows": ds.n, "default_filter_rows": int(ds.meta()["default_filter"])}


def _same_file(a: pathlib.Path, b: pathlib.Path) -> bool:
    try:
        return a.resolve() == b.resolve()
    except OSError:
        return False


def _mtime(p: pathlib.Path):
    try:
        return p.stat().st_mtime
    except OSError:
        return None


def probe_web(url: str, timeout: float = 0.5) -> dict:
    """Does the web app answer? Asks /api/meta directly (no proxy: an institute proxy must not see local requests),
    as every request of this process, with the agent header: an app that refuses it (the user switched the agent off)
    answers, and only that is said."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url + "/api/meta", headers=agent_tools.headers("get_workspace_state"))
    try:
        with opener.open(req, timeout=timeout) as r:
            meta = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        e.close()
        return {"running": True, "url": url + "/", "note": "the app answers, but does not show its state to agents"}
    except Exception:
        return {"running": False, "url": url + "/",
                "how_to_start": "run the command excorr-workbench (it opens the browser); it takes the next free "
                                "port if this one is busy"}
    data = meta.get("data") or {}
    return {"running": True, "url": url + "/", "version": meta.get("version"),
            "data_sha256": (data.get("sha256") or "")[:12] or None, "data_error": meta.get("data_error")}


# ---------------------------------------------------------------------- the tools
def _counts(values: np.ndarray, top: int) -> list:
    vc = pd.Series(values, dtype=object).replace("", "(empty)").value_counts()
    out = [[str(k), int(v)] for k, v in vc.head(top).items()]
    if len(vc) > top:
        out.append([f"({len(vc) - top} more)", int(vc.iloc[top:].sum())])
    return out


class Tools:
    """The tool functions. Each returns a dict; errors in the input raise ValueError (or search.SearchError) with a
    message for the agent; a missing data file raises NoData."""

    def __init__(self, wb: Workbench):
        self.wb = wb
        self.app = agent_tools.AppTools(_WbApp(wb))          # agent (stage 4): the tools in the running app

    # ------------------------------------------------------------------ answers within the cap
    @staticmethod
    def _fitted(fn, key: str, asked, most: int, label: str, rest: str, **kw) -> dict:
        """fn(**{key: n}, **kw) with the largest n <= the number asked for whose answer fits under MAX_CHARS, so that
        the counts, offsets and notes of the answer describe what it holds (render would otherwise cut the list
        after these were computed, and an agent that follows the offset of the note would skip rows). When n was
        lowered, the tool's own advice to raise the count is dropped (a higher count would not fit) and `rest` says
        how to get the others."""
        n = max(1, min(int(asked), most))
        budget = MAX_CHARS - 600                     # room for the note below and render's own margin
        out = fn(**{key: n}, **kw)
        if n == 1 or len(_dumps(out)) <= budget:
            return out
        lo, hi = 1, n - 1
        while lo < hi:                               # largest count that fits
            mid = (lo + hi + 1) // 2
            if len(_dumps(fn(**{key: mid}, **kw))) <= budget:
                lo = mid
            else:
                hi = mid - 1
        out = fn(**{key: lo}, **kw)
        for k in ("notes", "cut"):                   # "raise top / max_rows / max_cells ... or": not at the cap
            v = out.get(k)
            if isinstance(v, str):
                out[k] = RAISE.sub("", v)
            elif isinstance(v, list):
                out[k] = [RAISE.sub("", x) if isinstance(x, str) else x for x in v]
        out.setdefault("notes", []).append(
            f"{label}: {lo} instead of {n}, so that the answer stays under {MAX_CHARS:,} characters (a higher count "
            f"does not fit); the counts above describe these. {rest}")
        return out

    def search_compounds(self, query: str, top: int = 20, **kw) -> dict:
        return self._fitted(self._search_compounds, "top", top, search.MAX_TOP, "top (structures returned)",
                            "For the others, narrow the query or the scope.", query=query, **kw)

    def get_compound(self, query: str, max_rows: int = 20, **kw) -> dict:
        return self._fitted(self._get_compound, "max_rows", max_rows, 100, "max_rows (rows listed)",
                            "For the others, narrow the selection (base_metal, medium_family, method) or page through "
                            "them with query_measurements.", query=query, **kw)

    def query_measurements(self, filters: dict | None = None, limit: int = 50, **kw) -> dict:
        return self._fitted(self._query_measurements, "limit", limit, 500, "limit (rows returned)",
                            "For the others, call again with the offset the note above gives.", filters=filters, **kw)

    def compare_in_cells(self, max_cells: int = 10, **kw) -> dict:
        return self._fitted(self._compare_in_cells, "max_cells", max_cells, 100, "max_cells (cells listed)",
                            "For the others, narrow the selection (a doi, a compound or filters).", **kw)

    # ------------------------------------------------------------------ overview
    def dataset_overview(self) -> dict:
        ds = self.wb.dataset()
        if ds.sha256 in self.wb._overview:
            return self.wb._overview[ds.sha256]
        df = ds.df
        fr = evidence.frame(ds)
        idx = search.index_for(ds)
        in_df = search._bool(df, "default_filter", False)
        ok = search._bool(df, "value_ok", True)
        block = search._col(df, "source_block").to_numpy(object)
        blocks = []
        for b, n in pd.Series(block).value_counts().items():
            m = block == b
            blocks.append([b, int(n), int((m & ok).sum()), int((m & in_df).sum()), BLOCKS.get(b, "")])
        base = search._col(df, "BaseMaterial").to_numpy(object)
        medium = search._col(df, "medium_family").to_numpy(object)
        comp = fr.compound[in_df]
        papers_of = pd.DataFrame({"c": comp, "p": fr.paper[in_df]}).query("c != ''").groupby("c")["p"].nunique()
        years = pd.to_numeric(df["Year"], errors="coerce")[in_df]
        sha = ds.sha256[:12]
        out = {
            "build": {"file": ds.path.name, "sha256": sha,
                      "known_as": KNOWN_BUILDS.get(sha, "a build this version does not know"),
                      "rows": ds.n, "valid_values": int(ok.sum()), "default_filter": int(in_df.sum()),
                      "structure_column": STRUCT},
            "default_filter_contains": {
                "papers_by_doi_or_reference": int(pd.Series(fr.paper[in_df]).nunique()),
                "structures": int((idx.s["n_default"] > 0).sum()),
                "compounds": int(len(papers_of)),
                "years": [py(years.min()), py(years.max())]},
            "default_filter_means": (
                "default_filter = a valid value (value_ok: usable verdict, an efficiency in percent, a parsable "
                "structure, paper not retracted) of ONE compound dissolved in the test medium on a bare metal, "
                "without a second additive. It is the scope all sources share and the default of every tool here. "
                "Other valid values (films formed beforehand, vapour phase, coatings, concrete, coated specimens) are "
                "a different kind of measurement: use filters {'df': 'all'} and look at the flags."),
            "blocks": {"columns": ["source_block", "rows", "valid", "default_filter", "where the rows come from"],
                       "rows": blocks},
            "counts_in_default_filter": {
                "base_metal": _counts(base[in_df], 20),
                "alloy_family": _counts(search._col(df, "alloy_family").to_numpy(object)[in_df], 30),
                "medium_family": _counts(medium[in_df], 15),
                "method": _counts(search._col(df, "Method").to_numpy(object)[in_df], 15)},
            "applications_of_valid_values": _counts(search._col(df, "application").to_numpy(object)[ok], 10),
            "facet_values_note": "Values of source_block, BaseMaterial, alloy_family, medium_family, Method and "
                                 "verdict must be written as listed here in the filters of query_measurements and "
                                 "compare_in_cells (case is forgiven).",
            "caveats": [
                "Values were read from the papers by language models under written protocols; a check by hand of a "
                "random sample of 20 papers found no wrong value, which excludes frequent errors but not rare "
                "ones. Quote DOI and locator so that the user can check the paper.",
                f"{100 * float((papers_of == 1).mean()):.0f} % of the compounds of the default filter were measured "
                "in one paper only, and about half of the variance of the efficiencies lies between papers. Compare "
                "compounds inside one paper under identical conditions (compare_in_cells), not across papers.",
                "IE is the efficiency as the paper reports it; IP = -log10(1 - IE/100) is the same value on the scale "
                "the paper models on (1 = 90 %, 2 = 99 %), computed here with IE capped at 99.99 %. Both depend on the "
                "method and on the blank; several methods of one paper give several values for one compound, which "
                "are not independent measurements.",
                "Negative IE means the compound accelerated corrosion; such values are kept as measured"
                + (f" (lowest {np.nanmin(fr.ie[in_df]):g} %)." if np.isfinite(fr.ie[in_df]).any() else "."),
                "'Room temperature' without a number is stored as 23.3 C and listed in inferred_fields.",
                f"The data lean on iron ({100 * float((base[in_df] == 'Fe').mean()):.0f} % of the default filter) "
                f"and hydrochloric acid ({100 * float((medium[in_df] == 'HCl').mean()):.0f} %); other metals and "
                "media have far fewer values.",
                "Derived columns (compound_key, alloy_family, medium_family, conc_mM) are rule-based readings for "
                "grouping; the printed strings (Alloy, AggressiveComponent, conc_value with conc_unit) decide.",
                "Models predict weakly for new compounds (paper: R2 inside cells 0.16 [0.00, 0.28], 57 % of pairs "
                "in the right order for new papers and new compounds); predictions with their uncertainty are on the "
                "page Predict of the web app and, while it runs, the tool predict."],
            "more": "read_docs('data') explains columns, flags and conventions; read_docs('limits') the limits.",
        }
        self.wb._overview[ds.sha256] = out
        return out

    # ------------------------------------------------------------------ search
    def _search_compounds(self, query: str, kind: str = "auto", scope: str = "default", threshold: float = 0.5,
                         top: int = 20, as_smarts: bool | None = None) -> dict:
        out = search.search(self.wb.dataset(), query, kind=kind, scope=scope, threshold=threshold, top=top,
                            as_smarts=as_smarts)
        out["fields"] = ("values, papers, metals (base metals with counts), ip_median and ie_median are counted in "
                         "the scope "
                         f"'{scope}'" + (" (medians of valid values)" if scope == "all" else ""))
        return out

    def _resolve(self, query: str):
        """(position, how, other positions) of the structure a query names; position None with candidates when the
        query is a part of several names."""
        idx = self.wb.index()
        q = (query or "").strip()
        if not q:
            raise ValueError("Give a compound: an InChIKey, a name or a SMILES.")
        if len(q) > chem.MAX_SMILES_CHARS:              # before any parse (see chem.py)
            raise ValueError(f"The compound has {len(q):,} characters; an InChIKey, name or SMILES may have at most "
                             f"{chem.MAX_SMILES_CHARS:,}.")
        hits, how = [], ""
        if search.INCHIKEY.match(q.upper()) or search.SKELETON.match(q):
            hits, how = [i for i, _ in idx.by_inchikey(q)], "InChIKey"
        if not hits:                    # also 14 capitals that are no InChIKey block of the data but a SMILES
            low = q.lower()
            hits = [i for i, names in enumerate(idx.names_low) if low in names.split("\n")]
            how = "name"
            if not hits and " " not in q and Chem.MolFromSmiles(q) is not None:
                exact, related = idx.by_smiles(q)
                hits, how = [i for i, _ in exact], "SMILES"
                if not hits and related:
                    hits, how = [i for i, _ in related], "SMILES (same first InChIKey block)"
            if not hits:
                part = [i for i, _ in idx.by_name(q)]
                if len(part) == 1:
                    hits, how = part, "part of a name"
                elif part:      # candidates with the most values first: those are the ones worth choosing
                    return None, "part of several names", sorted(part, key=lambda i: (-idx.s["n_valid"].iat[i], i))
        if not hits:
            return None, "", []
        hits = sorted(hits, key=lambda i: (-idx.s["n_valid"].iat[i], i))
        return hits[0], how, hits[1:]

    def _get_compound(self, query: str, base_metal: str | None = None, alloy_family: str | None = None,
                     medium_family: str | None = None, method: str | None = None, scope: str = "default",
                     max_rows: int = 20, sort: str = "IP") -> dict:
        ds = self.wb.dataset()
        idx = self.wb.index()
        if scope not in search.SCOPES:
            raise ValueError(f"scope must be one of {', '.join(search.SCOPES)}.")
        if sort not in ROW_SORTS:
            raise ValueError(f"sort must be one of {', '.join(sorted(ROW_SORTS))}.")
        pos, how, others = self._resolve(query)
        if pos is None:
            if not others:
                return {"query": query, "found": 0,
                        "note": "No structure of the data matches. Try search_compounds with kind 'similarity' "
                                "(a SMILES) or 'substructure', or another name."}
            return {"query": query, "found": len(others), "matched_by": how,
                    "candidates": [idx.record(i, scope) for i in others[:15]],
                    "note": "Several structures match; call get_compound again with the InChIKey of one."}
        fr = evidence.frame(ds)
        rows = idx.rows_of(pos)
        in_df, ok = fr.in_df[rows], fr.ok[rows]
        counts = {"all_rows": int(len(rows)), "valid": int(ok.sum()), "default_filter": int(in_df.sum())}
        sel = rows[in_df] if scope == "default" else rows[ok] if scope == "valid" else rows
        narrowing = {"BaseMaterial": base_metal, "alloy_family": alloy_family, "medium_family": medium_family,
                     "Method": method}
        for col, want in narrowing.items():
            if want:
                vals = fr.txt(col)[sel]
                sel = sel[np.array([v.lower() == want.strip().lower() for v in vals], bool)]
        order = self._row_order(ds, sel, sort)
        n = max(1, min(int(max_rows), 100))
        out = {"compound": idx.record(pos, scope), "matched_by": how,
               "rows": counts | {"in_this_selection": int(len(sel)),
                                 "papers_in_selection": int(pd.Series(fr.paper[sel]).nunique()) if len(sel) else 0},
               "selection": {"scope": scope} | {k: v for k, v in narrowing.items() if v}}
        if others:
            out["other_matches"] = [idx.record(i, scope) for i in others[:5]]
        same = idx.same_compound(pos)
        if same:
            out["same_compound_key"] = {
                "note": "other structures with the same compound_key (salts, other counter-ions, stereo or "
                        "protonation forms); compare_in_cells counts them as this compound",
                "structures": [idx.record(i, scope) for i in sorted(same, key=lambda j: -idx.s["n_valid"].iat[j])[:8]]}
        out["summary_columns"] = evidence.SUMMARY_COLUMNS
        for label, col in (("by_base_metal", "BaseMaterial"), ("by_alloy_family", "alloy_family"),
                           ("by_medium_family", "medium_family"), ("by_method", "Method")):
            out[label] = evidence.summary(ds, sel, col)
        table = evidence.rows_table(ds, order[:n])
        out["rows_shown"] = {"sorted_by": sort, "shown": len(table["rows"]), "of": int(len(sel)), **table}
        notes = ["Values of different papers are not directly comparable; compare_in_cells ranks this compound "
                 "against others measured in the same paper under the same conditions."]
        if len(sel) > n:
            notes.append(f"{len(sel) - n} more rows: raise max_rows (at most 100) or use query_measurements with "
                         f"inchikey {idx.s['inchikey'].iat[pos] or '(none)'}.")
        if scope == "default" and counts["valid"] > counts["default_filter"]:
            notes.append(f"{counts['valid'] - counts['default_filter']} valid values outside the default filter "
                         "(films, coatings, vapour phase, coated specimens ...): scope 'valid' shows them.")
        out["notes"] = notes
        return out

    @staticmethod
    def _row_order(ds: Dataset, sel: np.ndarray, sort: str) -> np.ndarray:
        if len(sel) == 0:
            return sel
        if sort in ("IP", "IE"):
            return ds.order(sel, sort, True)
        if sort == "year":
            return ds.order(sel, "Year", True)
        if sort == "paper":
            fr = evidence.frame(ds)
            t = pd.DataFrame({"p": fr.paper[sel], "s": fr.txt("sample_id")[sel], "i": sel})
            return t.sort_values(["p", "s"]).i.to_numpy()
        return ds.order(sel, "sample_id", False)

    # ------------------------------------------------------------------ rows
    def _filters(self, ds: Dataset, filters: dict | None) -> tuple[dict, list]:
        """The filter spec of the data view, checked, with the default filter on unless 'df' is given; facet values
        are matched without regard to case. Returns (spec, notes)."""
        f = dict(filters or {})
        bad = sorted(set(f) - FILTER_KEYS)
        if bad:
            raise ValueError(f"Unknown filter keys {bad}. Keys: df ('on', 'off', 'all'), facets ({{column: [values]}} "
                             f"with columns {', '.join(FACET_COLS)}), text (part of a name or SMILES), doi (part of "
                             "a DOI), sid (part of a sample_id), year [from, to], ip [from, to], ie [from, to], "
                             "structures [InChIKey, ...].")
        notes = []
        if "df" not in f:
            f["df"] = "on"
            notes.append("the default filter is on; filters {'df': 'all'} include the other rows")
        if f["df"] not in ("on", "off", "all"):
            raise ValueError("df must be 'on' (default filter), 'off' or 'all'.")
        facets = {}
        for col, vals in (f.get("facets") or {}).items():
            if col not in FACET_COLS:
                close = difflib.get_close_matches(col, FACET_COLS, 1)
                raise ValueError(f"Unknown facet column {col!r}" + (f" (did you mean {close[0]!r}?)" if close else "")
                                 + f". Facet columns: {', '.join(FACET_COLS)}.")
            vals = [vals] if isinstance(vals, str) else list(vals or [])
            known = pd.unique(evidence.frame(ds).txt(col))
            by_low = {str(v).lower(): str(v) for v in known}
            fixed = []
            for v in vals:
                v = str(v)
                if v in known:
                    fixed.append(v)
                elif v.lower() in by_low:
                    fixed.append(by_low[v.lower()])
                else:
                    close = difflib.get_close_matches(v, [str(x) for x in known if x], 3, 0.5)
                    raise ValueError(f"{col} has no value {v!r}" + (f"; close: {close}" if close else "")
                                     + ". dataset_overview lists the values.")
            if fixed:
                facets[col] = fixed
        if facets:
            f["facets"] = facets
        else:
            f.pop("facets", None)
        for key in ("year", "ip", "ie"):
            if key in f and not (isinstance(f[key], (list, tuple)) and len(f[key]) == 2):
                raise ValueError(f"{key} must be a pair [from, to]; use null for an open end.")
        return f, notes

    def _query_measurements(self, filters: dict | None = None, inchikey: str | None = None, sort: str = "IP",
                           desc: bool = True, limit: int = 50, offset: int = 0) -> dict:
        ds = self.wb.dataset()
        f, notes = self._filters(ds, filters)
        if sort not in SORT_KEYS:
            raise ValueError(f"sort must be one of {', '.join(sorted(SORT_KEYS))}.")
        m = ds.mask(f)
        if inchikey:
            k = inchikey.strip().upper()
            idx = self.wb.index()
            if search.INCHIKEY.match(k):
                m &= idx.row_key == k
            elif search.SKELETON.match(k):
                m &= np.array([x[:14] == k for x in idx.row_key], bool)
            else:
                raise ValueError("inchikey must be a full InChIKey or its first block (14 letters).")
        sel = np.flatnonzero(m)
        fr = evidence.frame(ds)
        limit = max(1, min(int(limit), 500))
        offset = max(0, int(offset))
        order = ds.order(sel, sort, desc)
        page = order[offset:offset + limit]
        facets = {}
        for col in ("BaseMaterial", "alloy_family", "medium_family", "Method"):
            facets[col] = _counts(fr.txt(col)[sel], 8)
        table = evidence.rows_table(ds, page)
        out = {"filters_applied": f | ({"inchikey": inchikey} if inchikey else {}),
               "counts": {"values": int(len(sel)), "papers": int(pd.Series(fr.paper[sel]).nunique()),
                          "structures": int(len({x for x in self.wb.index().row_key[sel] if x}))},
               "facets_of_selection": facets, "sort": sort + (" descending" if desc else ""),
               "offset": offset, "returned": len(page),
               "more": max(0, int(len(sel)) - offset - len(page)), **table}
        if out["more"]:
            notes.append(f"{out['more']} more rows: call again with offset {offset + len(page)}.")
        if not len(sel):
            notes.append("No rows. Check the facet values against dataset_overview, or widen the filters "
                         "(df 'all' includes values outside the default filter).")
        if notes:
            out["notes"] = notes
        return out

    # ------------------------------------------------------------------ cells
    def _compare_in_cells(self, doi: str | None = None, compound: str | None = None, filters: dict | None = None,
                         min_compounds: int = 2, max_cells: int = 10) -> dict:
        ds = self.wb.dataset()
        if not (doi or compound or filters):
            raise ValueError("Give a doi, a compound or filters (for example {'facets': {'BaseMaterial': ['Mg']}}).")
        f, notes = self._filters(ds, filters)
        mask = ds.mask(f)
        focus = None
        head = {"why": "Inside one paper the blank, the specimens, the laboratory and the way the efficiency was "
                       "computed are the same, so the order of compounds measured under identical conditions is "
                       "more reliable than a comparison of values from different papers (about half of the variance "
                       "of the efficiencies lies between papers).",
                "filters_applied": f}
        if compound:
            pos, how, others = self._resolve(compound)
            if pos is None:
                if not others:
                    raise ValueError(f"No structure matches {compound!r}; search_compounds finds it.")
                idx = self.wb.index()
                return head | {"compound_query": compound, "found": len(others),
                               "candidates": [idx.record(i) for i in others[:15]],
                               "note": "Several structures match; call again with the InChIKey of one."}
            idx = self.wb.index()
            fr = evidence.frame(ds)
            focus = {c for c in fr.compound[idx.rows_of(pos)] if c}
            head["compound"] = idx.record(pos) | {"matched_by": how}
        res = evidence.compare_in_cells(ds, mask, focus=focus, doi=doi, min_compounds=min_compounds,
                                        max_cells=max(1, min(int(max_cells), 100)))
        if not res["cells_found"]:
            notes.append("No cell with at least two compounds: the selection has no compounds compared under "
                         "identical conditions in one paper (or the rows lack a concentration).")
        out = head | res
        if notes:
            out["notes"] = notes
        return out

    # ------------------------------------------------------------------ state and docs
    def _web_state(self) -> tuple[dict, dict | None]:
        """(the web app's state, the agent level) through the agent's way to the app (every request with the agent
        header); at level off only that the app runs and that the user switched the agent off."""
        url = self.wb.app_url()
        level = self.app.level()
        if level is None:                             # not running, or an app without the agent's routes
            return probe_web(url), None
        web = {"running": True, "url": url + "/"}
        if level["level"] == "off":
            web["note"] = "the user switched the agent off: nothing more of the running app is shown to agents"
            return web, level
        meta = self.app.meta()
        if meta:
            data = meta.get("data") or {}
            web.update(version=meta.get("version"), data_sha256=(data.get("sha256") or "")[:12] or None,
                       data_error=meta.get("data_error"))
        return web, level

    def get_workspace_state(self) -> dict:
        web, level = self._web_state()
        data = self.wb.data_state()
        if web["running"] and data.get("loaded") and "data_sha256" in web:
            web["same_data"] = web.get("data_sha256") == data["sha256"]
        running = web["running"]
        now = (level or {}).get("level")
        allowed = [n for n, lv in agent_tools.LEVEL_OF.items()
                   if lv != "any" and now and agent_tools.rank(now) >= agent_tools.rank(lv)]
        return {
            "app": "ExCorr Workbench", "version": __version__,
            "offers": "in the web app: data view, chemical space map, predictions, your own samples, active-learning "
                      "campaigns; the data tools read the data file, search structures, compare inside papers and read "
                      "the docs; the app tools act in the running web app as far as the agent level allows",
            "data": data,
            "web_app": web,
            # agent (stage 4): the level the user set in the page header (off: nothing of the running app)
            "agent": level or {"level": None, "note": "the web app is not running: the app tools need it"},
            "models": "in the web app (page Predict): compact LightGBM, LightGBM on fingerprints, random forest, "
                      "measured analogues, Gaussian process, fitted on every row of the build and stored; each "
                      "prediction with its uncertainty metrics. "
                      + ("The tools models_status, predict and prepare_models reach them." if running else
                         "The tools models_status, predict and prepare_models reach them while the web app runs."),
            "campaigns": ("active-learning campaigns on the page Active learning; the campaign_* tools and guide "
                          "lead through them, as far as the agent level allows" if running else
                          "the web app is not running, so its active-learning campaigns are out of reach (not in "
                          "this version without the web app); start it to use the campaign_* tools"),
            "agent_level": (level or {}).get("level"),
            "tools_now": ["dataset_overview", "search_compounds", "get_compound", "query_measurements",
                          "compare_in_cells", "get_workspace_state", "list_docs", "read_docs", "guide"] + allowed,
            "settings_folder": str(config.config_dir()), "cache_folder": str(config.cache_dir()),
        }

    def list_docs(self) -> dict:
        return {"pages": helpdocs.topics(),
                "how": "read_docs(topic) returns a page; they are also resources excorr://docs/<topic>."}

    def read_docs(self, topic: str, offset: int = 0) -> str:
        try:
            text = helpdocs.page(topic)
        except KeyError as e:
            raise ValueError(e.args[0]) from None
        offset = max(0, int(offset))
        part = text[offset:offset + DOC_CHARS]
        if offset + DOC_CHARS < len(text):
            end = offset + len(part)
            part += f"\n\n[characters {offset}-{end} of {len(text)}; read_docs('{topic}', offset={end}) continues]"
        return part


class _WbApp:
    """The way to the app of a Workbench, looked up at each call (a test replaces wb.app)."""

    def __init__(self, wb: Workbench):
        self.wb = wb

    def call(self, *a, **kw):
        return self.wb.app.call(*a, **kw)


# ---------------------------------------------------------------------- MCP
def build_server(wb: Workbench):
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError
    from mcp.server.mcpserver.prompts.base import UserMessage
    from mcp_types import ToolAnnotations

    tools = Tools(wb)
    srv = MCPServer("excorr-workbench", title="ExCorr Workbench", version=__version__, instructions=INSTRUCTIONS)
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    def run(fn, *args, **kw) -> str:
        try:
            result = fn(*args, **kw)
        except NoData as e:
            return render({"no_data": str(e), "how_to_set_the_data_file": HOW_TO_SET_DATA})
        except (ValueError, KeyError) as e:              # search.SearchError is a ValueError
            raise ToolError(str(e.args[0]) if e.args else str(e)) from None
        return result if isinstance(result, str) else render(result)

    def tool(fn):
        return srv.tool(annotations=ro, structured_output=False)(fn)

    Filters = Annotated[dict[str, Any] | None, Field(description=(
        "Filter spec of the data view (keys as /api/query): df 'on' (default filter, the default here), 'off' or "
        "'all'; facets {column: [values]} with columns source_block, BaseMaterial, alloy_family, medium_family, "
        "Method, verdict (values as dataset_overview lists them); text (part of a compound name or SMILES); doi "
        "(part of a DOI); sid (part of a sample_id); year [from, to]; ip [from, to] (inhibition power, "
        "-log10(1 - IE/100): 1 = 90 %, 2 = 99 %); ie [from, to] (percent); null = open end. Leave ip and ie out "
        "unless the user asks for a range: without them the selection holds all modulators, inhibitors and "
        "accelerators (negative IP). Example: {'facets': {'BaseMaterial': ['Mg'], 'medium_family': ['NaCl']}}."))]

    @tool
    def dataset_overview() -> str:
        """What the loaded ExCorr 2.0 table holds: the build (file, sha256, rows, valid values, rows in the default
        filter), the five source blocks, counts by base metal, alloy family, medium family and method, what the
        default filter means, and the main caveats (values read by language models, checked by hand on a sample only;
        most compounds measured in one paper only; compare inside papers). Call it first when you need the scope or
        the exact facet values for filters. About 5,300 characters."""
        return run(tools.dataset_overview)

    @tool
    def search_compounds(
            query: Annotated[str, Field(description="a name (or part of one), a SMILES, an InChIKey (or its first "
                                                    "14-letter block), a SMARTS pattern")],
            kind: Annotated[str, Field(description="auto (InChIKey, else SMILES, else name), name, smiles (exact "
                                                   "structure), inchikey, substructure, similarity")] = "auto",
            scope: Annotated[str, Field(description="rows the counts come from: default (default filter), valid "
                                                    "(value_ok), all")] = "default",
            threshold: Annotated[float, Field(description="similarity: lowest Tanimoto, 0 to 1")] = 0.5,
            top: Annotated[int, Field(description="most results to return, at most 200")] = 20,
            as_smarts: Annotated[bool | None, Field(description="substructure: true = SMARTS, false = SMILES, "
                                                                "null = decide from the syntax")] = None) -> str:
        """Find structures among the about 4,800 distinct structures (one per InChIKey) of ExCorr 2.0: by name,
        exact SMILES or InChIKey, substructure (SMARTS or SMILES) or similarity to a SMILES (Morgan radius 2, 2048
        bits, of the largest fragment, Tanimoto >= threshold, best first). Returns per structure the InChIKey,
        name, SMILES, compound_key, number of values and papers, base metals tested with counts, and the median IP
        (inhibition power, -log10(1 - IE/100)) and median IE (%) in the chosen scope. Medians mix papers, methods and conditions: they locate a compound, they do not
        rank compounds (use compare_in_cells for that). Exact-SMILES searches also list related forms (same first
        InChIKey block)."""
        return run(tools.search_compounds, query, kind=kind, scope=scope, threshold=threshold, top=top,
                   as_smarts=as_smarts)

    @tool
    def get_compound(
            query: Annotated[str, Field(description="InChIKey, exact name or SMILES of one compound (a part of a "
                                                    "name works when it names one structure)")],
            base_metal: Annotated[str | None, Field(description="only rows on this base metal, e.g. Fe, Cu, Mg")] = None,
            alloy_family: Annotated[str | None, Field(description="only this alloy family, e.g. 'Mg AZ31'")] = None,
            medium_family: Annotated[str | None, Field(description="only this medium family, e.g. NaCl, HCl")] = None,
            method: Annotated[str | None, Field(description="only this method, e.g. impedance, weight loss")] = None,
            scope: Annotated[str, Field(description="default (default filter), valid, all")] = "default",
            max_rows: Annotated[int, Field(description="rows to list, at most 100")] = 20,
            sort: Annotated[str, Field(description="IP or IE (highest first; same order), year (newest first), "
                                                   "paper, sample_id")] = "IP") -> str:
        """What is known about one compound: its identity (InChIKey, names, SMILES, compound_key, other forms with
        the same compound_key), the number of rows, its values summarised by base metal, alloy family, medium
        family and method (count, papers, median and range of IP and of IE in %), and the rows themselves, each
        with sample_id, material, medium, concentration, temperature, time, pH, method, IP, IE, DOI, locator and flags
        (value_from_figure, paper_inconsistent with its reason, inferred fields, repeated values of another paper).
        Values from different papers are not directly comparable; for a ranking against other compounds use
        compare_in_cells. When the query names several structures, returns candidates to choose from."""
        return run(tools.get_compound, query, base_metal=base_metal, alloy_family=alloy_family,
                   medium_family=medium_family, method=method, scope=scope, max_rows=max_rows, sort=sort)

    @tool
    def query_measurements(
            filters: Filters = None,
            inchikey: Annotated[str | None, Field(description="only rows of this structure (InChIKey or its first "
                                                              "block)")] = None,
            sort: Annotated[str, Field(description="column to sort by: IP, IE, Year, DOI, sample_id, BaseMaterial, "
                                                   "Alloy, AggressiveComponent, medium_conc_M, conc_mM, "
                                                   "Temperatue_Celsius, duration_h, pH, Method, IUPAC, "
                                                   "default_filter")] = "IP",
            desc: Annotated[bool, Field(description="descending")] = True,
            limit: Annotated[int, Field(description="rows to return, default 50, at most 500")] = 50,
            offset: Annotated[int, Field(description="rows to skip, for paging")] = 0) -> str:
        """Rows of ExCorr 2.0 selected with the filters of the data view (the default filter is on unless filters
        say df 'all' or 'off'). Returns the counts of the selection (values, papers, structures), its most frequent
        base metals, alloy families, media and methods, and up to `limit` compact rows (columns listed once), each
        with compound, InChIKey, material, medium, concentration, temperature, time, pH, method, IP, IE (%), DOI,
        locator and flags. Rows of different papers differ in blank, specimen and method; do not rank compounds
        across papers from these rows alone. An answer holds at most 50,000 characters: when `limit` rows do not
        fit, fewer are returned (about 140 to 160 with all columns), `returned` says how many, and the note gives the
        offset that continues without a gap."""
        return run(tools.query_measurements, filters, inchikey=inchikey, sort=sort, desc=desc, limit=limit,
                   offset=offset)

    @tool
    def compare_in_cells(
            doi: Annotated[str | None, Field(description="a paper: its DOI (a part works if it is unique)")] = None,
            compound: Annotated[str | None, Field(description="a compound (InChIKey, name or SMILES): the cells "
                                                              "that hold it, in every paper")] = None,
            filters: Filters = None,
            min_compounds: Annotated[int, Field(description="smallest number of compounds in a cell, at least "
                                                            "2")] = 2,
            max_cells: Annotated[int, Field(description="cells to list (largest first), at most 100")] = 10) -> str:
        """Compare compounds where the comparison is fair: inside one paper under identical conditions. Rows are
        grouped into cells as the paper's scorer (score.py) defines them: same paper, alloy, alloy family, medium
        and its strength, method, temperature (to 1 C) and concentration as printed; cells with at least two
        different compounds are kept. For each cell returns the conditions, the source (DOI) and the ranking of its
        compounds by IP, as the paper's scorer does (with the IE values, sample_ids and locator). With a compound, also how often it ranked first or last and
        how many compounds it beat or lost to across its cells. Why inside a paper: the blank, the specimens, the
        laboratory and the way the efficiency was computed are the same there, while about half of the variance of
        efficiencies lies between papers and most compounds were measured in one paper only. Give a doi, a
        compound, filters, or a combination."""
        return run(tools.compare_in_cells, doi=doi, compound=compound, filters=filters, min_compounds=min_compounds,
                   max_cells=max_cells)

    @tool
    def get_workspace_state() -> str:
        """The state of the workbench: the data file (path, where the setting came from, build, rows) or why none is
        loaded and how to set it, the version, whether the web app answers on http://127.0.0.1:8750 (short timeout)
        and with the same data, what the web app offers (data view, map, predictions with uncertainty metrics on the
        page Predict, your own samples, active-learning campaigns), the agent level the user set in the page header
        (off, look, steer, edit, run; off: nothing of the running app) and the tools that work now."""
        return run(tools.get_workspace_state)

    @tool
    def list_docs() -> str:
        """The documentation pages for users and agents (overview, data, limits, workflows, agent) with a one-line
        summary and their length. Read one with read_docs."""
        return run(tools.list_docs)

    @tool
    def read_docs(
            topic: Annotated[str, Field(description="a page from list_docs: overview, data, limits, workflows, "
                                                    "agent")],
            offset: Annotated[int, Field(description="character to start from, for long pages")] = 0) -> str:
        """One documentation page as Markdown (at most 20,000 characters per call; the end says how to continue).
        'data' explains rows, filters, columns, flags and conventions; 'limits' what the data and the models cannot
        tell; 'workflows' how to answer the typical questions; 'agent' the tools."""
        return run(tools.read_docs, topic, offset=offset)

    # resources: every page and the state
    def page_reader(topic):
        def read() -> str:
            return helpdocs.page(topic)
        read.__name__ = f"docs_{topic}"
        return read

    for p in helpdocs.topics():
        srv.resource(f"excorr://docs/{p['topic']}", name=f"docs-{p['topic']}", title=p["title"],
                     description=p["summary"][:200], mime_type="text/markdown")(page_reader(p["topic"]))

    @srv.resource("excorr://state", name="state", title="State of the workbench", mime_type="application/json",
                  description="data file, build, web app, what this version offers and what it does not (as get_workspace_state)")
    def state() -> str:
        return _dumps(tools.get_workspace_state())

    @srv.prompt(title="What should I do next?")
    def next_step(goal: str = "") -> list:
        """Suggest what the user can do next, from the state of the workbench and its documentation."""
        return [UserMessage(next_step_text(tools, goal))]

    # agent (stage 4): the tools in the running web app, and a prompt that leads through a campaign
    agent_tools.register(srv, tools.app, ToolAnnotations, render)

    @srv.prompt(title="Lead me through an active-learning campaign")
    def campaign_walkthrough(goal: str = "") -> list:
        """Lead the user step by step through a campaign of the page Active learning, with the app tools."""
        return [UserMessage(campaign_walkthrough_text(tools, goal))]

    return srv


def next_step_text(tools: Tools, goal: str = "") -> str:
    """The text of the prompt next_step: the state, the how-tos and the limits, and what to answer. The pages are
    shortened if the whole would pass MAX_CHARS; the instructions at both ends always stay."""
    head = ("You help a chemist use the ExCorr Workbench. Suggest what they can do next.\n\n"
            f"The user's goal: {goal.strip()[:500] or 'not stated; ask for it if the state does not suggest one'}.\n\n"
            "Current state of the workbench (JSON):\n" + _dumps(tools.get_workspace_state()))
    tail = ("Answer with one to three concrete next steps that work in this version (name the tool or the page of "
            "the web app and the input), say which wishes this version cannot serve, and ask what they want to "
            "do. If no data file is loaded, the first step is to set it. Give DOI and locator for every value you "
            "quote.")
    pages = [("What the workbench answers, as short how-tos (docs page 'workflows')", helpdocs.page("workflows")),
             ("Limits to keep in mind (docs page 'limits')", helpdocs.page("limits"))]
    room = max(2000, MAX_CHARS - len(head) - len(tail) - 200) // len(pages)
    body = "\n\n".join(f"{title}:\n{text if len(text) <= room else text[:room] + ' [...]'}" for title, text in pages)
    return f"{head}\n\n{body}\n\n{tail}"


def campaign_walkthrough_text(tools: Tools, goal: str = "") -> str:
    """The text of the prompt campaign_walkthrough: the guide's steps, the level the user set, what to do."""
    g = agent_tools.GUIDES["campaign"]
    st = tools.get_workspace_state()
    return ("You lead a chemist through an active-learning campaign of the ExCorr Workbench, one step at a time.\n\n"
            f"The user's goal: {goal.strip()[:500] or 'not stated; ask for it'}.\n\n"
            f"The web app runs: {st['web_app']['running']}; the agent level the user set: "
            f"{st.get('agent_level') or 'unknown (the web app is not running)'}.\n\n"
            f"{g['title']}:\n" + "\n".join(g["steps"]) + "\n\n" + "\n".join(g["notes"]) + "\n\n"
            "Before each step say what it does and which level it needs; do one step, report what the tool answered, "
            "and ask before the next. If a step is refused, tell the user which level it needs and that only they can "
            "change it in the page header. Show the user each result in the page (open_page, set_view) when the level "
            "allows.")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="excorr-workbench-mcp",
                                 description="MCP server (stdio) of the ExCorr Workbench for Claude Desktop and other "
                                             "agents; the app tools act in the running web app as far as the "
                                             "agent level allows.")
    ap.add_argument("--data", help="the release table excorr_v2_0.parquet (else EXCORR2_DATA, else the file chosen "
                                   "in the web app if it still exists, else the release downloaded into the data "
                                   "folder)")
    ap.add_argument("--web-url", default=WEB_URL, help=f"address of the web app to look for (default {WEB_URL})")
    ap.add_argument("--version", action="version", version=f"excorr-workbench-mcp {__version__}")
    args = ap.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    # started from the Windows installation: hold its mutex, so that an installation or removal waits for this
    # server to end instead of replacing the files it runs from (launcher.hold_installation_mutex)
    from . import launcher
    if launcher.hold_installation_mutex():
        log.info("running from the installation in %s", launcher.installation_folder())
    wb = Workbench(args.data, web_url=args.web_url)
    log.info("ExCorr Workbench MCP server %s, data %s", __version__, wb._path()[0] or "not chosen yet")
    # warm up a moment later, so that loading the data does not slow the client's handshake (both need the GIL);
    # a tool called before the warm-up ends waits for it
    timer = threading.Timer(1.0, wb.warm)
    timer.daemon = True
    timer.start()
    build_server(wb).run("stdio")


if __name__ == "__main__":
    main()
