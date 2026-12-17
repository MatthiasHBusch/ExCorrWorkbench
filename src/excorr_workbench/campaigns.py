"""Active-learning campaigns (the page "Active learning"): a pool of candidate structures under one set of target
conditions, ranked by a model of the workbench, proposed in batches, measured by the user and fed back into the
training of the ranking model. Every function takes and returns plain Python objects (JSON-like), so that the routes
(routes_campaigns.py) and later the agent tools can call them alike; each answer says what happened.

A campaign
    name, goal ("inhibitor": find high IP, the default; "accelerator": find low IP), target conditions (the fields of a
    row of the page Predict without the structure: material, medium, conc, conc_unit, temperature_C, duration_h, pH,
    method; read by modeling.predict.build_queries as there), a pool of candidates, settings (strategy, k, batch
    size, ranking model, weight of the campaign's results, whether candidates measured already are left out, the map)
    and its history: rounds with proposals, and results.

Storage (folder root() = <data folder>/campaigns, never next to the release table)
    <id>/campaign.json      the campaign (FORMAT below); written atomically (temporary file renamed) after every
                            change; the state before the last change is kept as campaign.prev.json
    <id>/pool.parquet       one row per candidate: key (InChIKey, else "smiles:<canonical SMILES>"), smiles, name,
                            cas, inchikey, skeleton, order; the measured-already flag (measured_IP, measured_n,
                            measured_where) and the last ranking (predicted_IP, predicted_sd, score, rank, ranked_round)
    <id>/map.parquet        positions of the campaign's structures on the map (space.Layout.place), kept so that a
                            structure is placed once
    <id>/campaign.damaged-<time>.json, pool.damaged-<time>.parquet   a file that does not parse, kept as a copy and
                            reported (list_campaigns, get); never replaced silently
    .trash/<id>-<time>/     a deleted campaign (delete() moves the folder; nothing is deleted for good)
    checks/<id>.json        a stored uncertainty check with its settings
The list of campaigns is the folder listing.

campaign.json (FORMAT 1)
    {"format": 1, "id", "name", "goal", "created_at", "updated_at", "target": {field: text},
     "settings": {"strategy", "k", "batch_size", "model", "weight", "skip_measured", "map": {...}},
     "pool": {"source": "table" | "excorr" | "subset" | null, "filters", "file", "sheet", "built_at", "size",
              "left_out": [{"row", "smiles", "reason"}], "left_out_count", "measured_from"},
     "rounds": [{"round", "created_at", "strategy", "k", "model", "batch_size", "goal", "training", "placeholders_open",
                 "placeholder_method", "pool_ranked", "eligible", "seconds", "skipped": {"result",
                 "open_proposal", "same_structure", "similar"}, "similarity",
                 "dropped": [{"key", "smiles", "name", "reason"}], "proposed"}],
     "proposals": [{"id", "round", "rank", "key", "smiles", "name", "cas", "skeleton", "predicted_IP", "predicted_sd",
                    "predicted_sd_new", "predicted_lo", "predicted_hi", "prediction_from", "rank_IP", "rank_sd", "score",
                    "strategy", "state": "open" | "measured" | "not_measured", "placeholder": bool, "result"}],
        predicted_*: the prediction stored with the proposal and compared with its measured value later: from the
        ranking model fitted on MEASURED data only (no placeholder of its batch, none of open proposals;
        prediction_from "measured"); predicted_sd is the model's SD (GP latent SD, member SD of the paper's model:
        without the measurement scatter), predicted_sd_new the SD expected for a new measurement (with it) and
        predicted_lo / _hi its 90 % interval. rank_IP, rank_sd, score: what the ranking used at the pick, after the
        placeholders. Proposals stored before prediction_from existed took predicted_* after the placeholders.
     "results": [{"id", "key", "smiles", "name", "cas", "proposal", "round", "strategy", "score", "predicted_IP",
                  "predicted_sd", "IE", "IP", "entered_as", "value_given", "measured_at", "changed_at", "transferred"}],
     "next_result": int}
    A proposal's prediction is a prediction (predicted_IP, predicted_sd), never a measured IE or IP.

PLACEHOLDERS ARE NEVER DATA. An open proposal (placeholder: true) and a pick of a batch being built enter the
training of the RANKING model with their predicted value, inside rank() only, so that one batch does not hold n
near-identical structures; they are never written to the own-samples store, never part of an export of
measurements and never part of the training set of the page Predict. transfer() and export() refuse them by an
explicit check (_measurements).

Training of a campaign's ranking model: the current training set of Predict (training.settings(): ExCorr 2.0 and, if
switched on, the user's samples) plus the campaign's measured results, each counting `weight` times a row of
ExCorr 2.0 (training.py, train_weight per row). Results moved into the user's samples (transfer) are counted through
those samples and not again here, as long as the samples are used and the sample is still in the store. Nothing here
changes what the page Predict uses.

Ranking (RANKERS): a predicted IP (mean) and an uncertainty (SD in IP) per candidate.
    gp       the Gaussian process (models.TanimotoGP): mean and latent SD. A placeholder is added by fitting the GP
             again with its hyperparameters fixed (one point on each grid of its public settings: no search) on the
             training rows plus the placeholders, and predicting again the candidates whose local set it can enter
             (its kernel value with the candidate, at most s2 x Tanimoto, above the candidate's smallest kernel value
             among the rows the GP conditions on); the others keep their values.
    compact  the paper's model: mean, and SD over its bootstrap members (member_sd). Placeholders: the member SD of a
             candidate is scaled by how much the GP's latent SD of that candidate falls when the placeholders are
             added (latent SD with / without them); the paper's model itself is not fitted again.
Strategies (score(); larger is better; g = +1 for inhibitors, -1 for accelerators):
    exploration    sd
    exploitation   g * mean
    balanced       g * mean + k * sd
Uncertainty check (run_check): the rows of a filtered subset of ExCorr 2.0 held out by paper group in k folds, each
fold predicted by a ranking model fitted on all other training rows of ExCorr 2.0 (not the user's samples).
"""
import copy
import datetime
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict

import numpy as np
import pandas as pd

from . import config, scale

FORMAT = 1
GOALS = {"inhibitor": "find inhibitors (high IP)", "accelerator": "find accelerators (low IP)"}
STRATEGIES = {
    "exploration": "largest uncertainty first: measures where the model knows least",
    "exploitation": "best predicted value first: measures what the model expects to work best",
    "balanced": "predicted value plus k times the uncertainty: good and uncertain candidates first",
}
MODEL_LABELS = {"gp": "Gaussian process (mean and latent SD)",
                "compact": "the paper's model, compact LightGBM (mean and SD over its bootstrap members)"}
TARGET_FIELDS = ["material", "medium", "conc", "conc_unit", "temperature_C", "duration_h", "pH", "method"]
MAP_LAYERS = ("excorr", "tested", "batch", "pool")
DEFAULT_SETTINGS = {"strategy": "balanced", "k": 1.0, "batch_size": 5, "model": "gp", "weight": 3.0,
                    "skip_measured": True, "similarity": 0.7,
                    "map": {"layers": {"excorr": True, "tested": True, "batch": True, "pool": False},
                            "layout": "umap", "zoom": "all"}}
K_RANGE = (0.0, 3.0)
BATCH_RANGE = (1, 50)
WEIGHT_RANGE = (1.0, 50.0)
POOL_MAX = 20_000
CHECK_MAX_ROWS = 5_000
CHECK_K = 5
CHECK_B = 1000
CHECK_MIN_PAPERS_CI = 10       # fewer papers: no bootstrap interval over papers (too few distinct resamples)
NAME_MAX, TEXT_MAX = 120, 200
LEFT_OUT_LIST = 50
ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")
CHUNK = 200                    # candidates per step of a prediction (progress and cancel between steps)
# expected seconds on the development PC (16 logical CPUs), measured on ExCorr 2.0 (56,767 training rows): a fit of
# every row, and one prediction of a row (the GP: mean, latent SD and its local set, two passes)
FIT_S = {"gp": 12.0, "compact": 190.0}
CHECK_FIT_S = {"gp": 25.0, "compact": 190.0}   # per fold of the uncertainty check (measured: 146 s for 5 GP folds)
PREDICT_S = {"gp": 0.018, "compact": 0.002}
GP_FIXED_FIT_S = 3.0
Z90 = 1.6448536269514722       # half-width of a normal 90 % interval in SDs: SD for a new measurement from a stored
                               # interval = (hi - lo) / (2 Z90)
_LOCK = threading.RLock()


class CampaignError(ValueError):
    """A request that cannot be done; the message says why, in words for the user."""


class Damaged(CampaignError):
    """campaign.json does not parse: it was kept as a copy; restore() goes back to the state before the last change."""


class Busy(RuntimeError):
    """Another job runs."""


class Cancelled(Exception):
    """A job was cancelled."""


# =============================================================================================== small helpers
def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _stamp() -> str:
    return datetime.datetime.now().strftime("%Y%m%d-%H%M%S")


def _new_id() -> str:
    return f"{_stamp()}-{uuid.uuid4().hex[:6]}"


def _text(v, limit=TEXT_MAX) -> str:
    s = "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip()
    if any(ord(ch) < 32 for ch in s):
        s = re.sub(r"[\x00-\x1f]", " ", s)
    return s[:limit]


def _num(v):
    """A number as typed ("0,5" too); None when empty; CampaignError when it is none."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, bool):
        raise CampaignError(f"not a number: {v!r}")
    try:
        x = float(str(v).strip().replace(",", ".").replace("−", "-"))
    except ValueError:
        raise CampaignError(f"not a number: {v!r}") from None
    if not math.isfinite(x):
        raise CampaignError(f"not a finite number: {v!r}")
    return x


def _f(v):
    """A float for JSON: None for NaN or None."""
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def clean(obj):
    from .prediction import clean as _clean
    return _clean(obj)


# =============================================================================================== the data
_ROWS: dict = {}


class Data:
    """What a campaign reads of the data: the release table (data.Dataset: df, mask, sha256, path; read only) and its
    training rows (modeling.rows.load, loaded once per build and kept; d may be given, e.g. the prediction service's
    rows)."""

    def __init__(self, ds, d=None):
        self.ds = ds
        self._d = d

    @property
    def d(self) -> pd.DataFrame:
        if self._d is None:
            key = getattr(self.ds, "sha256", None)
            hit = _ROWS.get("rows")
            if hit is not None and hit[0] == key:
                self._d = hit[1]
            else:
                from .modeling import rows
                self._d = rows.load(self.ds.path)
                _ROWS["rows"] = (key, self._d)
        return self._d

    @property
    def build(self) -> str:
        return self.d.attrs.get("build", "unknown")


# =============================================================================================== storage
def root() -> pathlib.Path:
    return config.data_dir() / "campaigns"


def checks_dir() -> pathlib.Path:
    return root() / "checks"


def models_dir() -> pathlib.Path:
    """The ranking models of campaign training sets (own store, so that pruning never touches Predict's files)."""
    return config.cache_dir() / "campaigns" / "models"


def folder(cid: str) -> pathlib.Path:
    if not isinstance(cid, str) or not ID_RE.match(cid):
        raise KeyError(cid)
    return root() / cid


def _retry(fn, what: str):
    last = None
    for k in range(5):
        try:
            return fn()
        except FileNotFoundError:
            raise
        except OSError as e:
            last = e
            time.sleep(0.1 * (k + 1))
    raise CampaignError(f"{what} cannot be written at the moment (open in another program?): nothing was changed "
                        f"({type(last).__name__}).")


def _atomic(p: pathlib.Path, write, make: bool = True) -> None:
    """Write through a temporary file renamed over p. make False: the folder must exist (a campaign's folder is made
    by create() only, so that a job of a deleted campaign cannot bring it back)."""
    if make:
        p.parent.mkdir(parents=True, exist_ok=True)
    elif not p.parent.is_dir():
        raise KeyError(p.parent.name)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        write(tmp)
        _retry(lambda: os.replace(tmp, p), p.name)
    finally:
        tmp.unlink(missing_ok=True)


def _keep_copy(p: pathlib.Path) -> str:
    """A copy of a damaged file beside it (<stem>.damaged-<time><suffix>), unless an identical copy is there."""
    raw = p.read_bytes()
    for old in p.parent.glob(f"{p.stem}.damaged-*{p.suffix}"):
        try:
            if old.read_bytes() == raw:
                return old.name
        except OSError:
            continue
    dest = p.with_name(f"{p.stem}.damaged-{_stamp()}-{uuid.uuid4().hex[:4]}{p.suffix}")
    shutil.copy2(p, dest)
    return dest.name


def _parse(raw: bytes):
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(obj, dict) or obj.get("format") != FORMAT or not isinstance(obj.get("id"), str):
        return None
    return obj


_STATES = ("open", "measured", "not_measured")


def _problem(obj, cid: str) -> str:
    """Why a parsed campaign.json cannot be used ("" if it can): its id must be its folder's name, and its parts must
    have the types this module writes (a file edited by hand or by another program may not)."""
    if not isinstance(obj, dict) or obj.get("format") != FORMAT:
        return "not a campaign file of this format"
    if obj.get("id") != cid:
        return f"the file names the campaign {str(obj.get('id'))[:40]!r}, but lies in the folder {cid}"
    if not isinstance(obj.get("name", ""), str) or len(obj.get("name", "")) > NAME_MAX:
        return "the name is not a short text"
    if obj.get("goal", "inhibitor") not in GOALS:
        return "unknown goal"
    for k, typ in (("target", dict), ("settings", dict), ("pool", dict), ("rounds", list), ("proposals", list),
                   ("results", list)):
        if k in obj and not isinstance(obj[k], typ):
            return f"{k} is not {'an object' if typ is dict else 'a list'}"
    if "log" in obj and not (isinstance(obj["log"], list) and all(isinstance(e, dict) for e in obj["log"])):
        return "the history (log) is not a list of records"
    if any(not isinstance(v, str) for v in obj.get("target", {}).values()) or \
            set(obj.get("target", {})) - set(TARGET_FIELDS):
        return "the target conditions are not texts of the known fields"
    try:
        check_settings({k: v for k, v in obj.get("settings", {}).items() if k in DEFAULT_SETTINGS})
    except CampaignError as e:
        return f"settings: {e}"
    pool = obj.get("pool", {})
    if not isinstance(pool.get("size", 0) or 0, int) or not isinstance(pool.get("left_out", []), list):
        return "the pool's record has wrong types"
    num = (int, float, type(None))

    def isnum(v):
        return isinstance(v, num) and not isinstance(v, bool)

    def isint(v, none=False):
        return (none and v is None) or (isinstance(v, int) and not isinstance(v, bool))

    def istext(v):
        return v is None or isinstance(v, str)
    for r in obj.get("rounds", []):
        if not isinstance(r, dict) or not isint(r.get("round")):
            return "a round is not a record with a round number"
    for p in obj.get("proposals", []):
        if not isinstance(p, dict) or not all(isinstance(p.get(k), str) for k in ("id", "key", "smiles")) or \
                not isint(p.get("round")) or not isint(p.get("rank"), none=True) or p.get("state") not in _STATES or \
                not all(isnum(p.get(k)) for k in ("predicted_IP", "predicted_sd", "predicted_lo", "predicted_hi",
                                                  "predicted_sd_new", "rank_IP", "rank_sd", "score")) or \
                not istext(p.get("result")) or not all(istext(p.get(k)) for k in ("name", "cas", "skeleton")) or \
                not isinstance(p.get("placeholder", False), bool) or \
                (p.get("state") == "measured" and not isinstance(p.get("result"), str)):
            return "a proposal is not a record of this format"
    for r in obj.get("results", []):
        if not isinstance(r, dict) or not all(isinstance(r.get(k), str) for k in ("id", "key", "smiles")) or \
                not isnum(r.get("IE")) or not isnum(r.get("IP")) or not isint(r.get("round"), none=True) or \
                not istext(r.get("proposal")) or not all(istext(r.get(k)) for k in ("name", "cas", "measured_at")) or \
                not all(isnum(r.get(k)) for k in ("predicted_IP", "predicted_sd", "score")) or \
                (r.get("transferred") is not None and not isinstance(r.get("transferred"), dict)) or \
                (r.get("history") is not None and not isinstance(r.get("history"), list)):
            return "a result is not a record of this format"
    pids = [p["id"] for p in obj.get("proposals", [])]
    rids = [r["id"] for r in obj.get("results", [])]
    if len(set(pids)) != len(pids):
        return "two proposals have the same id"
    if len(set(rids)) != len(rids):
        return "two results have the same id"
    if not isint(obj.get("next_result", 1)):
        return "next_result is not a number"
    nums = [int(x[1:]) for x in rids if re.fullmatch(r"r\d{1,9}", x)]
    if nums and obj.get("next_result", len(rids) + 1) <= max(nums):
        return "next_result would give a result the id of an existing one"
    return ""


def _read(cid: str) -> dict:
    """The campaign of this folder. A file that does not parse, names another campaign or has parts of the wrong type
    is kept as a copy and reported (Damaged); it is never written over (_write goes to the folder read)."""
    p = folder(cid) / "campaign.json"
    if not p.is_file():
        raise KeyError(cid)
    raw = _retry(p.read_bytes, p.name)
    obj = _parse(raw)
    why = "it does not parse" if obj is None else _problem(obj, cid)
    if why:
        kept = _keep_copy(p)
        prev = folder(cid) / "campaign.prev.json"
        can = _prev_ok(prev, cid)
        raise Damaged(f"The file of the campaign {cid} cannot be used ({why}); it was kept as {kept}. "
                      + ("Restore the state before the last change, or delete the campaign." if can else
                         "There is no earlier state to restore; delete the campaign or repair the file."))
    return _normalise(obj)


def _prev_ok(prev: pathlib.Path, cid: str) -> bool:
    try:
        o = _parse(prev.read_bytes()) if prev.is_file() else None
    except OSError:
        return False
    return o is not None and not _problem(o, cid)


def _normalise(c: dict) -> dict:
    """Missing keys filled in (a file of an older version of this format)."""
    s = copy.deepcopy(DEFAULT_SETTINGS)
    got = c.get("settings") if isinstance(c.get("settings"), dict) else {}
    for k, v in got.items():
        if k == "map" and isinstance(v, dict):
            s["map"].update({kk: vv for kk, vv in v.items() if kk != "layers"})
            if isinstance(v.get("layers"), dict):
                s["map"]["layers"].update({kk: bool(vv) for kk, vv in v["layers"].items() if kk in MAP_LAYERS})
        elif k in s:
            s[k] = v
    c["settings"] = s
    c.setdefault("target", {})
    c.setdefault("pool", {"source": None, "size": 0, "left_out": [], "left_out_count": 0})
    for k in ("rounds", "proposals", "results"):
        c.setdefault(k, [])
    c.setdefault("next_result", len(c["results"]) + 1)
    c.setdefault("goal", "inhibitor")
    return c


def _write(c: dict, cid: str | None = None) -> dict:
    """Write campaign.json atomically into the folder cid (default: the campaign's id; _update passes the folder it
    read); the file before is kept as campaign.prev.json."""
    cid = cid or c["id"]
    c["id"] = cid
    p = folder(cid) / "campaign.json"
    c["updated_at"] = _now()
    text = json.dumps(clean(c), indent=1, ensure_ascii=False)
    with _LOCK:
        if p.is_file():
            raw = _retry(p.read_bytes, p.name)
            o = _parse(raw)
            if o is None or _problem(o, cid):
                _keep_copy(p)
            else:
                _atomic(p.with_name("campaign.prev.json"), lambda t: t.write_bytes(raw), make=False)
        _atomic(p, lambda t: t.write_text(text, encoding="utf-8"), make=False)
    return c


def _update(cid: str, fn) -> dict:
    """Read, change (fn(c) may return something to keep), write; under the lock. Returns the campaign."""
    with _LOCK:
        c = _read(cid)
        fn(c)
        return _write(c, cid)


LOG_MAX = 500                  # entries of a campaign's history kept (the newest)


def _who(by) -> str:
    """Who made a change: "agent" when an agent asked for it through the app (the routes pass by="agent" for a
    request with the agent header), else "user"."""
    return "agent" if by == "agent" else "user"


def _log(c: dict, by, what: str) -> None:
    """An entry of the campaign's history (`log`), written in the same write as the change it describes."""
    entries = c.setdefault("log", [])
    entries.append({"at": _now(), "by": _who(by), "what": _text(what, 400)})
    del entries[:-LOG_MAX]


def _v(r: dict) -> str:
    return f"{r.get('value_given') or r.get('IE')} {'%' if r.get('entered_as', 'IE') == 'IE' else 'IP'}".strip()


def _pool_path(cid) -> pathlib.Path:
    return folder(cid) / "pool.parquet"


POOL_COLS = ["key", "smiles", "name", "cas", "inchikey", "skeleton", "order", "measured_IP", "measured_n",
             "measured_where", "predicted_IP", "predicted_sd", "score", "rank", "ranked_round"]


def _empty_pool() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=float if c in ("measured_IP", "predicted_IP", "predicted_sd", "score")
                                      else "Int64" if c in ("order", "measured_n", "rank", "ranked_round") else object)
                         for c in POOL_COLS})


def read_pool(cid: str) -> pd.DataFrame:
    """The pool; empty when there is none. A file that does not parse is kept as a copy (reported in the pool's
    `damaged`) and reads as empty."""
    p = _pool_path(cid)
    if not p.is_file():
        return _empty_pool()
    try:
        df = pd.read_parquet(p)
    except Exception:                                     # noqa: BLE001 - pyarrow raises several types
        _keep_copy(p)                                     # campaign.json is not written: view() reports it
        return _empty_pool()
    for col in POOL_COLS:
        if col not in df.columns:
            df[col] = _empty_pool()[col]
    return df


def _write_pool(cid: str, df: pd.DataFrame) -> None:
    out = df[POOL_COLS].copy()
    for col in ("key", "smiles", "name", "cas", "inchikey", "skeleton", "measured_where"):
        out[col] = out[col].astype(object).where(out[col].notna(), "").astype(str)
    for col in ("measured_IP", "predicted_IP", "predicted_sd", "score"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
    for col in ("order", "measured_n", "rank", "ranked_round"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
    _atomic(_pool_path(cid), lambda t: out.to_parquet(t, index=False), make=False)


# =============================================================================================== settings, target
def check_settings(s: dict, base: dict | None = None) -> dict:
    """Settings checked and merged into base (default: DEFAULT_SETTINGS); CampaignError with the reason."""
    out = copy.deepcopy(base or DEFAULT_SETTINGS)
    if s is None:
        return out
    if not isinstance(s, dict):
        raise CampaignError("The settings must be an object.")
    for key, v in s.items():
        if key == "strategy":
            if v not in STRATEGIES:
                raise CampaignError(f"The strategy must be one of {', '.join(STRATEGIES)}.")
            out[key] = v
        elif key == "k":
            x = _num(v)
            if x is None or not K_RANGE[0] <= x <= K_RANGE[1]:
                raise CampaignError(f"k must be a number from {K_RANGE[0]:g} to {K_RANGE[1]:g}.")
            out[key] = x
        elif key == "batch_size":
            x = _num(v)
            if x is None or not float(x).is_integer() or not BATCH_RANGE[0] <= x <= BATCH_RANGE[1]:
                raise CampaignError(f"The batch size must be a whole number from {BATCH_RANGE[0]} to {BATCH_RANGE[1]}.")
            out[key] = int(x)
        elif key == "model":
            if v not in RANKERS:
                raise CampaignError(f"The ranking model must be one of {', '.join(RANKERS)}.")
            out[key] = v
        elif key == "weight":
            x = _num(v)
            if x is None or not WEIGHT_RANGE[0] <= x <= WEIGHT_RANGE[1]:
                raise CampaignError(f"The weight of the campaign's results must lie between {WEIGHT_RANGE[0]:g} and "
                                    f"{WEIGHT_RANGE[1]:g} (one result counting as that many rows of ExCorr 2.0).")
            out[key] = x
        elif key == "similarity":
            try:
                x = _num(v)
            except CampaignError:
                x = None
            if x is None or not 0.0 <= x <= 1.0:
                raise CampaignError("The similarity limit of exploitation must be a number from 0 to 1 (1: no limit).")
            out[key] = x
        elif key == "skip_measured":
            if not isinstance(v, bool):
                raise CampaignError("skip_measured must be true or false.")
            out[key] = v
        elif key == "map":
            if not isinstance(v, dict):
                raise CampaignError("map must be an object.")
            for mk, mv in v.items():
                if mk == "layers":
                    if not isinstance(mv, dict) or any(k2 not in MAP_LAYERS or not isinstance(b, bool)
                                                       for k2, b in mv.items()):
                        raise CampaignError(f"map.layers must map {', '.join(MAP_LAYERS)} to true or false.")
                    out["map"]["layers"].update(mv)
                elif mk == "layout":
                    if mv not in ("umap", "pca"):
                        raise CampaignError("map.layout must be umap or pca.")
                    out["map"]["layout"] = mv
                elif mk == "zoom":
                    if mv not in ("all", "campaign"):
                        raise CampaignError("map.zoom must be all or campaign.")
                    out["map"]["zoom"] = mv
                else:
                    raise CampaignError(f"Unknown map setting {mk!r}.")
        else:
            raise CampaignError(f"Unknown setting {key!r}; the settings are {', '.join(DEFAULT_SETTINGS)}.")
    return out


def check_target(t) -> dict:
    if t is None:
        return {}
    if not isinstance(t, dict):
        raise CampaignError("The target conditions must be an object.")
    bad = sorted(set(t) - set(TARGET_FIELDS))
    if bad:
        raise CampaignError(f"Unknown target field{'s' if len(bad) > 1 else ''} {', '.join(map(repr, bad))}; the "
                            f"fields are {', '.join(TARGET_FIELDS)}.")
    return {k: _text(t.get(k)) for k in TARGET_FIELDS if _text(t.get(k))}


def target_item(c: dict, smiles: str = "") -> dict:
    """The target conditions as an item of predict.build_queries (with a structure, if given)."""
    it = {k: v for k, v in (c.get("target") or {}).items() if k in TARGET_FIELDS and v}
    if smiles:
        it["smiles"] = smiles
    return it


def read_target(c: dict, d: pd.DataFrame | None = None) -> dict:
    """What predict.check reads from the target conditions (the "read as" line of the page), without a structure."""
    from . import materials
    from .modeling import predict
    res = predict.check([target_item(c)], d, materials.lookup())
    rec = res["records"][0] if res["records"] else {}
    rec["messages"] = [m for m in rec.get("messages", []) if not m.startswith("no SMILES")]
    return clean(rec)


# =============================================================================================== create, list, delete
def create(name: str, goal: str = "inhibitor", target=None, settings=None, by: str | None = None) -> dict:
    name = _text(name, NAME_MAX)
    if not name:
        raise CampaignError("Give the campaign a name.")
    if goal not in GOALS:
        raise CampaignError(f"The goal must be one of {', '.join(GOALS)}.")
    c = _normalise({"format": FORMAT, "id": _new_id(), "name": name, "goal": goal, "created_at": _now(),
                    "target": check_target(target), "settings": check_settings(settings),
                    "created_by": _who(by)})
    _log(c, by, f"created the campaign {name}")
    with _LOCK:
        folder(c["id"]).mkdir(parents=True, exist_ok=False)
        _write(c)
    return view(c)


def list_campaigns() -> dict:
    """{"folder", "campaigns": [summary, newest change first], "damaged": [{"id", "error", "restorable"}]}."""
    out, bad = [], []
    r = root()
    for p in sorted(r.iterdir()) if r.is_dir() else []:
        if not p.is_dir() or not ID_RE.match(p.name):
            continue
        try:
            c = _read(p.name)
            out.append(summary(c))
        except KeyError:
            continue
        except Exception as e:                            # noqa: BLE001 - one bad campaign never hides the others
            bad.append({"id": p.name, "error": str(e) if isinstance(e, Damaged) else
                        f"The campaign {p.name} cannot be read ({type(e).__name__}: {e}).",
                        "restorable": _prev_ok(p / "campaign.prev.json", p.name)})
    out.sort(key=lambda s: s.get("updated_at") or "", reverse=True)
    return {"folder": str(r), "campaigns": out, "damaged": bad, "trash": str(r / ".trash")}


def summary(c: dict) -> dict:
    res = c["results"]
    return {"id": c["id"], "name": c["name"], "goal": c["goal"], "created_at": c.get("created_at"),
            "updated_at": c.get("updated_at"), "rounds": len(c["rounds"]), "results": len(res),
            "open": sum(1 for p in c["proposals"] if p.get("state") == "open"),
            "pool": int((c.get("pool") or {}).get("size") or 0), "best": _best(c, res)}


def delete(cid: str) -> dict:
    """Move the campaign's folder to <campaigns>/.trash/<id>-<time>/ (nothing is deleted for good)."""
    src = folder(cid)
    if not src.is_dir():
        raise KeyError(cid)
    dest = root() / ".trash" / f"{cid}-{_stamp()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for j in list(_JOBS.values()):                        # its jobs stop at their next step and store nothing
        if j.campaign == cid and j.state == "running":
            j.cancel.set()
    with _LOCK:
        _retry(lambda: os.replace(src, dest), "The campaign's folder")
    _QCACHE.clear()
    return {"moved_to": str(dest), "message": f"The campaign was moved to {dest}; delete that folder yourself to "
                                              "remove it for good."}


def restore(cid: str) -> dict:
    """Go back to the state before the last change (campaign.prev.json); the damaged file is kept as a copy. Refused
    while a ranking of the campaign runs (Busy)."""
    _not_while_ranking(cid, "the campaign's state (restore)")
    p = folder(cid) / "campaign.json"
    prev = p.with_name("campaign.prev.json")
    if not _prev_ok(prev, cid):
        raise CampaignError("There is no earlier state of this campaign to restore.")
    with _LOCK:
        if p.is_file():
            o = _parse(p.read_bytes())
            if o is None or _problem(o, cid):
                _keep_copy(p)
        raw = prev.read_bytes()
        _atomic(p, lambda t: t.write_bytes(raw), make=False)
    return view(_read(cid))


def get(cid: str) -> dict:
    return view(_read(cid))


def update(cid: str, name=None, goal=None, target=None, settings=None, data: Data | None = None,
           by: str | None = None) -> dict:
    """Change name, goal, target conditions or settings (None: keep). A change of the target conditions marks the
    measured-already flags of the pool again (with data; else at the next ranking). While a ranking of the campaign
    runs, the goal, the target conditions and the settings the ranking reads are refused (Busy)."""
    changed_target = []
    if (goal is not None or target is not None or (settings is not None and set(settings or {}) & set(RANKING_SETTINGS))) \
            and running_job(cid) is not None:
        # a value sent again unchanged is no change: refused only what would change what the ranking reads
        c0 = _read(cid)
        s_new = check_settings(settings, c0["settings"]) if settings is not None else c0["settings"]
        if (goal is not None and goal != c0["goal"]) or (target is not None and check_target(target) != c0["target"]) \
                or any(s_new.get(k) != c0["settings"].get(k) for k in RANKING_SETTINGS):
            _not_while_ranking(cid, "the goal, the target conditions or the settings of the ranking")

    def fn(c):
        if name is not None:
            n = _text(name, NAME_MAX)
            if not n:
                raise CampaignError("Give the campaign a name.")
            c["name"] = n
        if goal is not None:
            if goal not in GOALS:
                raise CampaignError(f"The goal must be one of {', '.join(GOALS)}.")
            c["goal"] = goal
        if target is not None:
            t = check_target(target)
            if t != c["target"]:
                c["target"] = t
                changed_target.append(True)
        if settings is not None:
            c["settings"] = check_settings(settings, c["settings"])
        parts = [k for k, v in (("name", name), ("goal", goal), ("target conditions", target),
                                ("settings " + ", ".join(sorted(settings or {})), settings)) if v is not None]
        if parts:
            _log(c, by, "changed " + "; ".join(parts))
    c = _update(cid, fn)
    if changed_target and data is not None and c["pool"].get("size"):
        refresh_measured(cid, data)
        c = _read(cid)
    return view(c)


RANKING_SETTINGS = ("strategy", "k", "batch_size", "model", "weight", "skip_measured", "similarity")


def running_job(cid: str):
    """The running job of this campaign, or None."""
    return next((j for j in _JOBS.values() if j.campaign == cid and j.state == "running"), None)


def _not_while_ranking(cid: str, what: str) -> None:
    j = running_job(cid)
    if j is not None:
        raise Busy(f"A ranking of this campaign runs: {what} cannot be changed until it ends or is cancelled.")


def _fingerprint(c: dict) -> str:
    """What a ranking depends on besides the results: goal, target conditions, pool, the ranking's settings. A job
    stores its round only when it is the same at the end as at the start."""
    s = {k: c["settings"].get(k) for k in RANKING_SETTINGS}
    p = c.get("pool") or {}
    return hashlib.sha256(json.dumps([c.get("goal"), c.get("target"), s, p.get("built_at"), p.get("size"),
                                      p.get("source"), p.get("filters")], sort_keys=True, default=str)
                          .encode()).hexdigest()


def pool_problem(cid: str, c: dict) -> str:
    """Why the pool cannot be read now ("" if it can, or there is none); never writes campaign.json."""
    p = _pool_path(cid)
    if p.is_file():
        try:
            import pyarrow.parquet as pq
            pq.read_metadata(p)
            return ""
        except Exception:                                 # noqa: BLE001
            pass
    elif not (c.get("pool") or {}).get("size"):
        return ""
    kept = sorted(x.name for x in p.parent.glob("pool.damaged-*.parquet"))
    return ("The pool file could not be read" + (f" and was kept as {kept[-1]}" if kept else "") +
            "; build the pool again.")


# =============================================================================================== the pool
def _mol(smiles: str) -> dict:
    from . import chem
    from .modeling import predict
    if not smiles:
        return {"ok": False, "reason": "no structure"}
    prob = chem.size_problem(smiles)
    if prob:
        return {"ok": False, "reason": prob}
    info = predict.mol_info(smiles)
    if not info["canonical_SMILES"]:
        return {"ok": False, "reason": "structure not readable"}
    key = info["inchikey"] or "smiles:" + info["canonical_SMILES"]
    return {"ok": True, "key": key, "canonical": info["canonical_SMILES"], "inchikey": info["inchikey"],
            "skeleton": info["inchikey_skeleton"]}


def _pool_frame(recs: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(recs, columns=["key", "smiles", "name", "cas", "inchikey", "skeleton"])
    df = df.drop_duplicates("key", keep="first").reset_index(drop=True)
    df["order"] = np.arange(len(df))
    for col in POOL_COLS:
        if col not in df.columns:
            df[col] = _empty_pool()[col]
    return df


def pool_from_excorr(data: Data, filters: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Candidates: the distinct structures of the training rows of ExCorr 2.0 (filters None), or of the rows of the
    release table that a filter of the data view selects (data.Dataset.mask; filters {} selects every row)."""
    if filters is None:
        src = data.d
        info = {"source": "excorr", "filters": None}
    else:
        m = data.ds.mask(filters)
        src = data.ds.df[m]
        info = {"source": "subset", "filters": filters}
    smi = src["isomeric_SMILES"].astype(object).where(src["isomeric_SMILES"].notna(), "").astype(str)
    names = src["IUPAC"].astype(object).where(src["IUPAC"].notna(), "").astype(str) if "IUPAC" in src.columns else \
        pd.Series("", index=src.index)
    t = pd.DataFrame({"smiles": smi.to_numpy(), "name": names.to_numpy()})
    t = t[t.smiles != ""]
    # the most common name of each structure
    named = t[t.name != ""].groupby(["smiles", "name"]).size().reset_index(name="n") \
        .sort_values(["smiles", "n"], ascending=[True, False]).drop_duplicates("smiles").set_index("smiles")["name"]
    uniq = list(dict.fromkeys(t.smiles.tolist()))
    if len(uniq) > POOL_MAX:
        raise CampaignError(f"The selection holds {len(uniq):,} structures; a pool holds at most {POOL_MAX:,}. "
                            "Narrow the filter.")
    if not uniq:
        raise CampaignError("The selection holds no structure.")
    ik = src["inchikey"].astype(str) if "inchikey" in src.columns else None
    known = dict(zip(smi.to_numpy(), ik.to_numpy())) if ik is not None else {}
    sk = src["inchikey_skeleton"].astype(str) if "inchikey_skeleton" in src.columns else None
    skel = dict(zip(smi.to_numpy(), sk.to_numpy())) if sk is not None else {}
    recs, left = [], []
    for s in uniq:
        k = known.get(s, "")
        if k and k not in ("nan", "None") and skel.get(s, "") not in ("", "nan", "None"):
            recs.append({"key": k, "smiles": s, "name": named.get(s, ""), "cas": "", "inchikey": k,
                         "skeleton": skel[s]})
            continue
        m = _mol(s)
        if not m["ok"]:
            left.append({"row": None, "smiles": s, "reason": m["reason"]})
            continue
        recs.append({"key": m["key"], "smiles": s, "name": named.get(s, ""), "cas": "", "inchikey": m["inchikey"],
                     "skeleton": m["skeleton"]})
    return _pool_frame(recs), {**info, "left_out": left}


def pool_mapping_targets() -> list[dict]:
    return [{"key": "isomeric_SMILES", "label": "SMILES", "required": True},
            {"key": "IUPAC", "label": "name", "required": False},
            {"key": "CAS", "label": "CAS", "required": False}]


def propose_mapping(table, release=None, value=False) -> dict:
    """The columns of a table for a pool (structure, name, CAS) or for results (and the value), from own.propose."""
    from . import own
    prop = own.propose(table, release)["mapping"]
    keep = ["isomeric_SMILES", "IUPAC", "CAS"] + (["IE"] if value else [])
    return {k: prop[k] for k in keep if k in prop}


def _table_column(table, mapping: dict, key: str):
    j = mapping.get(key)
    if j is None or j == "":
        return None
    try:
        j = int(j)
    except (TypeError, ValueError):
        raise CampaignError(f"The column for {key} is not a column position.") from None
    if not 0 <= j < len(table.columns):
        raise CampaignError(f"The file has no column {j + 1}.")
    return table.frame[j].astype(str).tolist()


def pool_from_table(table, mapping: dict) -> tuple[pd.DataFrame, dict]:
    """Candidates from a table read by own.read_table: the structure column (required), optionally name and CAS.
    Unreadable structures are listed and left out."""
    smi = _table_column(table, mapping, "isomeric_SMILES")
    if smi is None:
        raise CampaignError("Assign the column with the structures (SMILES).")
    names = _table_column(table, mapping, "IUPAC") or [""] * len(smi)
    cas = _table_column(table, mapping, "CAS") or [""] * len(smi)
    recs, left = [], []
    for line, s, n, k in zip(table.lines, smi, names, cas):
        s = s.strip()
        if not s:
            continue
        m = _mol(s)
        if not m["ok"]:
            left.append({"row": line, "smiles": s[:200], "reason": m["reason"]})
            continue
        recs.append({"key": m["key"], "smiles": s, "name": _text(n), "cas": _text(k, 40), "inchikey": m["inchikey"],
                     "skeleton": m["skeleton"]})
    df = _pool_frame(recs)
    if len(df) > POOL_MAX:
        raise CampaignError(f"The table holds {len(df):,} structures; a pool holds at most {POOL_MAX:,}.")
    if not len(df):
        raise CampaignError("No readable structure in the table.")
    return df, {"source": "table", "filters": None, "file": table.file, "sheet": table.sheet, "left_out": left}


def set_pool(cid: str, data: Data, source: str, filters: dict | None = None, table=None, mapping=None,
             by: str | None = None) -> dict:
    """Build the pool from one of three sources (table, excorr, subset), mark which candidates are measured already
    under the target conditions, and store it (replacing the pool before; the history keeps its structures). Refused
    while a ranking of the campaign runs (Busy)."""
    _not_while_ranking(cid, "the pool")
    c = _read(cid)
    if source == "table":
        if table is None:
            raise CampaignError("Load a table first.")
        df, info = pool_from_table(table, mapping or {})
    elif source == "excorr":
        df, info = pool_from_excorr(data, None)
    elif source == "subset":
        from .data import FilterError
        try:
            df, info = pool_from_excorr(data, filters or {})
        except FilterError as e:
            raise CampaignError(f"Filter: {e}.") from None
    else:
        raise CampaignError("The source of the pool must be table, excorr or subset.")
    df = _flags(c, df, data)
    _write_pool(cid, df)
    left = info.pop("left_out")

    def fn(c):
        c["pool"] = {**info, "built_at": _now(), "size": int(len(df)), "left_out": left[:LEFT_OUT_LIST],
                     "left_out_count": len(left), "measured_from": _now()}
        _log(c, by, f"set the pool: {len(df):,} structures ({source})")
    c = _update(cid, fn)
    n_meas = int(df["measured_IP"].notna().sum())
    return {"campaign": view(c), "message": f"The pool holds {len(df):,} structure{'s' if len(df) != 1 else ''}"
            f"{f'; {len(left):,} left out (structure not readable)' if left else ''}; {n_meas:,} measured already "
            "under the target conditions."}


def pool_page(cid: str, offset: int = 0, limit: int = 50, sort: str = "rank") -> dict:
    df = read_pool(cid)
    c = _read(cid)
    df = _with_state(c, df)
    if sort == "rank" and df["rank"].notna().any():
        df = df.sort_values(["rank", "order"], na_position="last", kind="stable")
    elif sort == "measured":
        df = df.sort_values(["measured_IP", "order"], ascending=[c["goal"] == "accelerator", True],
                            na_position="last", kind="stable")
    else:
        df = df.sort_values("order", kind="stable")
    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    part = df.iloc[offset:offset + limit]
    cols = ["key", "smiles", "name", "cas", "measured_IP", "measured_n", "measured_where", "predicted_IP",
            "predicted_sd", "score", "rank", "ranked_round", "state"]
    rows = [{k: _plain(r[k]) for k in cols} for r in part.to_dict("records")]
    return clean({"total": int(len(df)), "offset": offset, "limit": limit, "rows": rows,
                  "measured": int(df["measured_IP"].notna().sum())})


def _plain(v):
    if v is None or v is pd.NA:
        return None
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _with_state(c: dict, df: pd.DataFrame) -> pd.DataFrame:
    """The pool with the column state: "measured" (a result), "proposed" (an open proposal), "not measured" (marked
    so), "" (none)."""
    st = {}
    for p in c["proposals"]:
        if p["state"] == "open":
            st[p["key"]] = "proposed"
        elif p["state"] == "not_measured":
            st.setdefault(p["key"], "not measured")
    for r in c["results"]:
        st[r["key"]] = "measured"
    df = df.copy()
    df["state"] = [st.get(k, "") for k in df["key"].astype(str)]
    return df


# ---------------------------------------------------------------------------------------- query rows and flags
_QCACHE: OrderedDict = OrderedDict()


def queries(c: dict, df: pd.DataFrame, d: pd.DataFrame, progress=None) -> pd.DataFrame:
    """The query rows (predict.build_queries) of the candidates under the target conditions, one per pool row; kept
    in memory for the last few (campaign, target, pool, build)."""
    from . import materials
    from .modeling import predict
    key = (c["id"], json.dumps(c["target"], sort_keys=True), hashlib.sha256("\n".join(df["key"]).encode()).hexdigest(),
           d.attrs.get("build"), json.dumps(materials.lookup(), sort_keys=True, default=str))
    hit = _QCACHE.get(key)
    if hit is not None:
        _QCACHE.move_to_end(key)
        return hit
    parts = []
    mats = materials.lookup()
    items = [target_item(c, s) for s in df["smiles"]]
    for a in range(0, max(len(items), 1), 500):
        if progress:
            progress(a / max(len(items), 1), f"reading the candidates under the target conditions ({a:,} of "
                                             f"{len(items):,})")
        if items[a:a + 500]:
            parts.append(predict.build_queries(items[a:a + 500], d, mats)[0])
    q = pd.concat(parts, ignore_index=True) if parts else predict.build_queries([], d)[0]
    q.attrs.pop("material_kind", None)
    q.attrs["build"] = d.attrs.get("build", "unknown")
    _QCACHE[key] = q
    while len(_QCACHE) > 3:
        _QCACHE.popitem(last=False)
    return q


def _measured_index(data: Data) -> tuple[dict, dict]:
    """dup key -> IE values in ExCorr 2.0 (the release table) and in the user's samples."""
    from . import own
    rel = {k: [v for _, v in items] for k, items in own.release_index(data.ds.df).items()}
    mine: dict = {}
    s = own.samples()
    if len(s):
        for k, v in zip(own.dup_keys(s), pd.to_numeric(s["IE"], errors="coerce").to_numpy(float)):
            if k:
                mine.setdefault(k, []).append(float(v))
    return rel, mine


def _flags(c: dict, df: pd.DataFrame, data: Data, q: pd.DataFrame | None = None) -> pd.DataFrame:
    """measured_IP (mean IP of the values found), measured_n and measured_where ("ExCorr 2.0", "your samples" or
    both) of each candidate: rows of ExCorr 2.0 or of the user's samples with the same duplicate key as the candidate
    under the target conditions (own.dup_keys: compound, metal, medium and molarity, concentration, temperature, time,
    method; the value is not compared)."""
    from . import own
    df = df.copy()
    if not len(df):
        return df
    q = queries(c, df, data.d) if q is None else q
    keys = own.dup_keys(q)
    rel, mine = _measured_index(data)
    ip, n, where = [], [], []
    for k in keys:
        a, b = (rel.get(k, []) if k else []), (mine.get(k, []) if k else [])
        vals = [x for x in a + b if np.isfinite(x)]
        ip.append(float(np.mean(scale.ip_of(np.array(vals)))) if vals else np.nan)
        n.append(len(a) + len(b) if (a or b) else pd.NA)
        where.append(" and ".join(w for w, x in (("ExCorr 2.0", a), ("your samples", b)) if x))
    df["measured_IP"] = ip
    df["measured_n"] = pd.array(n, dtype="Int64")
    df["measured_where"] = where
    return df


def refresh_measured(cid: str, data: Data) -> dict:
    """Mark again which candidates are measured already (the pool's flags). Refused while a ranking runs (Busy)."""
    _not_while_ranking(cid, "the pool's measured-already flags")
    c = _read(cid)
    df = _flags(c, read_pool(cid), data)
    _write_pool(cid, df)
    _update(cid, lambda c: c["pool"].update(measured_from=_now()))
    return {"measured": int(df["measured_IP"].notna().sum())}


# =============================================================================================== results
# the lowest IE a result may have: below the lowest of the training rows of ExCorr 2.0 (-4,834 %, build f51ccae9a5cf),
# rounded down; IP_MIN = ip_of(IE_MIN), about -2.0
IE_MIN = -10_000.0
IP_MIN = float(scale.ip_of(IE_MIN))
_AMBIGUOUS = re.compile(r"^[-+]?[1-9]\d{0,2},\d{3}$")


def parse_value(value) -> float:
    """One typed number: "92.5", "92,5", "-3", "1e-2"; a comma followed by exactly three digits ("1,000") is
    ambiguous and refused with a question; booleans, lists, NaN and infinities are refused (CampaignError)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise CampaignError(f"Not a number: {str(value)[:40]!r}.")
    if isinstance(value, str):
        t = value.strip().replace("\u2212", "-").replace(" ", "")
        if t.endswith("%"):
            t = t[:-1]
        if _AMBIGUOUS.match(t):
            raise CampaignError(f"{value.strip()!r} is ambiguous: is it {t.replace(',', '.')} or "
                                f"{t.replace(',', '')}? Type the value with a decimal point.")
        if re.fullmatch(r"[-+]?\d+,\d+", t):
            t = t.replace(",", ".")
        value = t
    x = _num(value)
    if x is None:
        raise CampaignError("Give the measured value.")
    return x


def _value(value, scale_: str) -> tuple[float, float]:
    """(IE, IP) of a value given as IE in percent or as IP: finite, IE at most 100 % and at least IE_MIN (-10,000 %,
    IP about -2.0; the lowest IE of the training rows of ExCorr 2.0 is -4,834 %)."""
    if scale_ not in ("IE", "IP"):
        raise CampaignError("The scale of the value must be IE or IP.")
    x = value if isinstance(value, float) and math.isfinite(value) else parse_value(value)
    if scale_ == "IE":
        if x > 100:
            raise CampaignError(f"IE {x:g} % is above 100 %: no inhibition efficiency. Check the value or its scale.")
        if x < IE_MIN:
            raise CampaignError(f"IE {x:g} % is below {IE_MIN:,.0f} %, the lowest value accepted (the lowest of the "
                                "training rows of ExCorr 2.0 is -4,834 %). Check the value or its scale.")
        return float(x), float(scale.ip_of(x))
    if x > scale.IP_CAP + 1e-9:
        raise CampaignError(f"IP {x:g} is above {scale.IP_CAP:g} (IE 99.99 %), the largest IP the data use.")
    if x < IP_MIN - 1e-9:
        raise CampaignError(f"IP {x:g} is below {IP_MIN:.2f} (IE {IE_MIN:,.0f} %), the lowest value accepted (the "
                            "lowest of the training rows of ExCorr 2.0 is IE -4,834 %, IP -1.69).")
    return float(scale.ie_of(x)), float(x)


def is_measured(r) -> bool:
    """A measured result: a record that is not a placeholder, with a finite IE within the accepted range and a
    finite IP. The one rule for training, transfer, export, the chart, the best value and the map."""
    if not isinstance(r, dict) or r.get("placeholder"):
        return False
    ie, ip = r.get("IE"), r.get("IP")
    if isinstance(ie, bool) or isinstance(ip, bool) or not isinstance(ie, (int, float)) or \
            not isinstance(ip, (int, float)):
        return False
    return math.isfinite(ie) and math.isfinite(ip) and IE_MIN <= ie <= 100


def _find_proposal(c, pid):
    for p in c["proposals"]:
        if p["id"] == pid:
            return p
    raise CampaignError(f"No proposal {pid!r} in this campaign.")


def _find_result(c, rid):
    for r in c["results"]:
        if r["id"] == rid:
            return r
    raise CampaignError(f"No result {rid!r} in this campaign.")


def add_result(cid: str, value, scale_: str = "IE", proposal: str | None = None, smiles: str | None = None,
               name: str | None = None, cas: str | None = None, by: str | None = None) -> dict:
    """Enter the measured value of a proposal (proposal id) or of any structure (smiles: from the pool or new; an
    open proposal of the same structure is taken as measured). Saved at once."""
    ie, ip = _value(value, scale_)
    out = {}

    def fn(c):
        p = None
        if proposal:
            p = _find_proposal(c, proposal)
            if p["state"] == "measured":
                raise CampaignError(f"The proposal {p['id']} has a result already; correct that result instead.")
            key, smi, nm, cs = p["key"], p["smiles"], p.get("name", ""), p.get("cas", "")
        else:
            m = _mol(_text(smiles, 2000))
            if not m["ok"]:
                raise CampaignError(f"The structure cannot be used: {m['reason']}.")
            key, smi = m["key"], _text(smiles, 2000)
            nm, cs = _text(name), _text(cas, 40)
            pool = read_pool(cid)
            hit = pool[pool["key"] == key]
            if len(hit):
                nm = nm or str(hit["name"].iloc[0])
                cs = cs or str(hit["cas"].iloc[0])
            p = next((x for x in reversed(c["proposals"]) if x["key"] == key and x["state"] == "open"), None)
        rid = f"r{c['next_result']}"
        c["next_result"] += 1
        r = {"id": rid, "key": key, "smiles": smi, "name": nm or "", "cas": cs or "",
             "proposal": p["id"] if p else None, "round": p["round"] if p else len(c["rounds"]),
             "strategy": p.get("strategy") if p else None, "score": p.get("score") if p else None,
             "predicted_IP": p.get("predicted_IP") if p else None, "predicted_sd": p.get("predicted_sd") if p else None,
             "IE": ie, "IP": ip, "entered_as": scale_, "value_given": _text(value, 40), "measured_at": _now(),
             "changed_at": None, "transferred": None, "by": _who(by)}
        if p is not None:
            p.update(state="measured", placeholder=False, result=rid)
        c["results"].append(r)
        _log(c, by, f"entered result {rid}: {_v(r)} for {nm or smi}" + (f" (proposal {p['id']})" if p else ""))
        out["result"] = r
    c = _update(cid, fn)
    return {"result": out["result"], "campaign": view(c), "message": "Result saved."}


def edit_result(cid: str, rid: str, value, scale_: str = "IE", by: str | None = None) -> dict:
    """Correct a result; the value before, who changed it and when stay in the result's `history`."""
    ie, ip = _value(value, scale_)
    note = {}

    def fn(c):
        r = _find_result(c, rid)
        if r.get("transferred") and r["transferred"].get("own_id"):
            note["t"] = (" It was added to your data before; the copy there keeps the old value (remove that batch on "
                         "the page Your data and add the results again).")
        old = {k: r.get(k) for k in ("IE", "IP", "entered_as", "value_given")}
        old_text = _v(r)
        r.update(IE=ie, IP=ip, entered_as=scale_, value_given=_text(value, 40), changed_at=_now(), changed_by=_who(by))
        r.setdefault("history", []).append({"at": r["changed_at"], "by": _who(by), "old": old,
                                            "new": {k: r.get(k) for k in ("IE", "IP", "entered_as", "value_given")}})
        _log(c, by, f"corrected result {rid}: {old_text} to {_v(r)}")
    c = _update(cid, fn)
    return {"campaign": view(c), "message": "Result corrected." + note.get("t", "")}


def remove_result(cid: str, rid: str, by: str | None = None) -> dict:
    """Remove a result; its proposal (if any) is open again (a placeholder until measured or marked)."""
    def fn(c):
        r = _find_result(c, rid)
        c["results"] = [x for x in c["results"] if x["id"] != rid]
        if r.get("proposal"):
            for p in c["proposals"]:
                if p["id"] == r["proposal"]:
                    p.update(state="open", placeholder=True, result=None)
        _log(c, by, f"removed result {rid} ({_v(r)})")
    c = _update(cid, fn)
    return {"campaign": view(c), "message": "Result removed."}


def mark_not_measured(cid: str, pid: str, undo: bool = False, by: str | None = None) -> dict:
    """A proposal that will not be measured leaves the placeholders (undo: open again). It is not proposed again
    while so marked."""
    def fn(c):
        p = _find_proposal(c, pid)
        if p["state"] == "measured":
            raise CampaignError(f"The proposal {pid} has a result; remove the result first.")
        if undo:
            p.update(state="open", placeholder=True)
            p.pop("marked_by", None)
        else:
            p.update(state="not_measured", placeholder=False, marked_by=_who(by))
        _log(c, by, f"{'opened' if undo else 'marked'} proposal {pid} {'again' if undo else 'as not measured'}")
    c = _update(cid, fn)
    return {"campaign": view(c), "message": "Marked as open again." if undo else "Marked as not measured."}


def results_from_table(cid: str, table, mapping: dict, scale_: str = "IE", by: str | None = None) -> dict:
    """Results from a table (own.read_table): structure and value columns (mapping keys isomeric_SMILES, IE (the value
    column, read in the scale given), IUPAC, CAS). Each usable row is entered as add_result does; rows that cannot be
    used are listed."""
    from . import own
    smi = _table_column(table, mapping, "isomeric_SMILES")
    val = _table_column(table, mapping, "IE")
    if smi is None or val is None:
        raise CampaignError("Assign the structure column and the value column.")
    names = _table_column(table, mapping, "IUPAC") or [""] * len(smi)
    cas = _table_column(table, mapping, "CAS") or [""] * len(smi)
    # the import's rule for commas (own._read_commas: "1,000" read as the other values of the column read)
    cols, hints, _ = own._read_commas({"IE": pd.Series(val, dtype=object)}, table.lines)
    read = cols["IE"].tolist()
    added, refused = 0, []
    for line, s, v0, v, n, k in zip(table.lines, smi, val, read, names, cas):
        if not s.strip() and not v0.strip():
            continue
        x = own._num(v) if v0.strip() else None
        try:
            if x is None:
                raise CampaignError("no value" if not v0.strip() else f"not a number: {v0!r}")
            add_result(cid, x, scale_, smiles=s.strip(), name=n, cas=k, by=by)
            added += 1
        except CampaignError as e:
            refused.append({"row": line, "reason": str(e)})
    msg = f"{added} result{'s' if added != 1 else ''} saved" + (f"; {len(refused)} row{'s' if len(refused) != 1 else ''}"
                                                                 " not used" if refused else "") + "." + \
        ("".join(" " + h.replace("IE (%)", "value") for h in hints))
    return {"added": added, "refused": refused[:LEFT_OUT_LIST], "refused_count": len(refused), "message": msg,
            "hints": hints, "campaign": get(cid)}


# ---------------------------------------------------------------------------------------- measurements out
def _measurements(c: dict, ids=None) -> list[dict]:
    """The measured results to transfer or export: never a placeholder, never an open proposal. ids: result ids
    (default: every result); an id of a proposal or of anything carrying placeholder: true is refused (explicit
    check, CampaignError)."""
    by_id = {r["id"]: r for r in c["results"]}
    props = {p["id"]: p for p in c["proposals"]}
    pick = list(by_id) if ids is None else list(ids)
    out = []
    for i in pick:
        if i in props and i not in by_id:
            p = props[i]
            raise CampaignError(f"{i} is a proposal{' (a placeholder: its value is a prediction)' if p.get('placeholder') else ''}, "
                                "not a measured result: it is never added to your data or exported as a measurement.")
        r = by_id.get(i)
        if r is None:
            raise CampaignError(f"No result {i!r} in this campaign.")
        out.append(r)
    for r in out:
        if not is_measured(r):
            raise CampaignError(f"{r.get('id')} is a placeholder or has no measured value: it is never added to your "
                                "data or exported as a measurement.")
    return out


def _transfer_table(c: dict, rs: list[dict], d: pd.DataFrame | None):
    """The results as a table of own.py (columns of ExCorr 2.0) with the target conditions; lines = 1..n."""
    from . import materials, own
    from .modeling import predict
    voc = predict.vocabulary(d) if d is not None else None
    it, _, _ = predict.resolve_material(target_item(c), voc, materials.lookup())
    cols = {"isomeric_SMILES": [r["smiles"] for r in rs], "IUPAC": [r.get("name", "") for r in rs],
            "CAS": [r.get("cas", "") for r in rs], "IE": [repr(float(r["IE"])) for r in rs]}
    fixed = {"BaseMaterial": it.get("metal", ""), "Alloy": it.get("alloy", ""),
             "material_composition": it.get("material_composition", ""), "AggressiveComponent": it.get("medium", ""),
             "conc_value": it.get("conc", ""), "conc_unit": it.get("conc_unit", ""),
             "Temperatue_Celsius": it.get("temperature_C", ""), "duration_h": it.get("duration_h", ""),
             "pH": it.get("pH", ""), "Method": it.get("method", ""),
             "other_condition": f"active-learning campaign {c['name']}"}
    for k, v in fixed.items():
        if str(v).strip():
            cols[k] = [str(v)] * len(rs)
    names = list(cols)
    frame = pd.DataFrame({j: [str(x) for x in cols[k]] for j, k in enumerate(names)}, dtype=object)
    table = own.Table(names, frame, list(range(1, len(rs) + 1)), file=f"campaign {c['name']}")
    mapping = {k: j for j, k in enumerate(names)}
    return table, mapping


def own_ids() -> set:
    """The own_id of every sample in the user's store now (own.StoreUnavailable when it cannot be read)."""
    from . import own
    s = own.samples()
    return set(s["own_id"].astype(str)) if len(s) else set()


def in_your_data(r: dict, ids: set) -> bool:
    """A result counts as in the user's data while the store holds the sample it was copied to (or duplicates)."""
    oid = (r.get("transferred") or {}).get("own_id")
    return bool(oid) and oid in ids


def _to_transfer(c: dict, ids=None, store: set | None = None) -> list[dict]:
    """The measured results not in the user's data now (a result whose import was removed there is offered again; a
    duplicate of a row of ExCorr 2.0 is offered again too, and own.add skips it as a duplicate unless asked not to)."""
    store = own_ids() if store is None else store
    return [r for r in _measurements(c, ids) if not in_your_data(r, store)]


def transfer_check(cid: str, data: Data) -> dict:
    """What "add the measured results to my data" would add (own.check: duplicates, repeats, messages), without
    writing."""
    from . import own
    c = _read(cid)
    rs = _to_transfer(c)
    if not rs:
        return {"rows": 0, "results": [], "message": "No measured result that is not in your data already."}
    table, mapping = _transfer_table(c, rs, data.d)
    res = own.check(table, mapping, data.ds.df, release_key=getattr(data.ds, "sha256", None))
    return clean({**res, "results": [r["id"] for r in rs]})


def _agent_hand(r: dict) -> tuple[bool, bool]:
    """(entered, corrected): whether an agent entered the result's value, and whether an agent corrected it (the last
    change or any change in its history)."""
    entered = r.get("by") == "agent"
    corrected = r.get("changed_by") == "agent" or any(isinstance(h, dict) and h.get("by") == "agent"
                                                      for h in (r.get("history") or []))
    return entered, corrected


def _agent_note(r: dict) -> str:
    """The note a transferred value carries when an agent entered or corrected it ("" when neither)."""
    entered, corrected = _agent_hand(r)
    if entered and corrected:
        return "value entered and corrected by an agent"
    if entered:
        return "value entered by an agent"
    return "value corrected by an agent" if corrected else ""


def transfer(cid: str, data: Data, ids=None, skip_duplicates: bool = True, by: str | None = None) -> dict:
    """Copy the measured results (never placeholders, never open proposals) into the own-samples store as one import
    (label = campaign name, origin "campaign:<id>") through own.add with its duplicate check. The results added, and
    those that duplicate one of your samples, are marked (transferred.own_id) and from then on counted through your
    samples, not again in the campaign's training. A duplicate of a row of ExCorr 2.0 stays in the campaign."""
    from . import own
    c = _read(cid)
    rs = _to_transfer(c, ids)
    if not rs:
        raise CampaignError("No measured result to add: every result is in your data already, or there is none.")
    table, mapping = _transfer_table(c, rs, data.d)
    prep = own.Prepared(table, mapping, data.ds.df)
    with own._LOCK:
        dups = own._duplicates(prep, data.ds.df, own.samples())
        # a value an agent entered or corrected keeps saying so in the store (the sample's messages, the import's
        # record)
        notes = {i + 1: n for i, r in enumerate(rs) if (n := _agent_note(r))}
        res = own.add(table, mapping, data.ds.df, skip_duplicates=skip_duplicates, label=c["name"],
                      origin=f"campaign:{cid}", release_key=getattr(data.ds, "sha256", None), by=by,
                      row_notes=notes)
    bid = (res.get("batch") or {}).get("id")
    added = set(res.get("added_rows") or [])
    marks = {}
    now = _now()
    for i, r in enumerate(rs):
        line = i + 1
        if line in added:
            marks[r["id"]] = {"own_id": f"{bid}:{line}", "batch": bid, "at": now}
            continue
        d = dups.get(i)
        if d and d[0] == "duplicate":
            kind, m = d[1], d[2]
            if kind == "own":
                marks[r["id"]] = {"own_id": m["own_id"], "batch": m["batch"], "at": now, "duplicate": "your samples"}
            elif kind == "file":
                j = m["row"] - 1
                if rs[j]["id"] in marks and line - 1 != j:
                    marks[r["id"]] = {**marks[rs[j]["id"]], "duplicate": f"result {rs[j]['id']}"}
            else:
                marks[r["id"]] = {"own_id": None, "at": now, "duplicate": f"ExCorr 2.0 {m['sample_id']}"}

    def fn(c2):
        for r in c2["results"]:
            if r["id"] in marks:
                r["transferred"] = marks[r["id"]]
        _log(c2, by, f"added {res.get('added', 0)} results to your data" + (f" (import {bid})" if bid else ""))
    c = _update(cid, fn)
    return clean({**res, "marked": marks, "campaign": view(c)})


EXPORT_COLS = ["campaign", "result", "round", "proposal", "smiles", "name", "cas", "IE", "IP", "entered_as",
               "entered_by", "changed_by", "measured_at", "strategy", "score_at_proposal", "predicted_IP_at_proposal",
               "predicted_sd_at_proposal", "in_your_data"] + [f"target_{k}" for k in TARGET_FIELDS]


def _by_cols(r: dict) -> dict:
    """For the exports: "agent" in entered_by when an agent entered the result's value, in changed_by when an agent
    changed it at any time (the last change or one in its history, as the mark of a transferred value: _agent_hand);
    else "" (the user; never changed)."""
    entered, corrected = _agent_hand(r)
    return {"entered_by": "agent" if entered else "", "changed_by": "agent" if corrected else ""}


def export(cid: str, path, ids=None) -> pathlib.Path:
    """The measured results (never placeholders) as .csv or .xlsx, to exactly this path; text cells a spreadsheet would
    run as a formula get a leading '."""
    from .prediction import _no_formula
    c = _read(cid)
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise CampaignError("Give the full path of the file (choose it in the dialog).")
    if p.suffix.lower() not in (".csv", ".xlsx"):
        raise CampaignError("The export is written as .csv or .xlsx: nothing was written.")
    rs = _measurements(c, ids)
    if not rs:
        raise CampaignError("There are no measured results to export yet.")
    rows = []
    for r in rs:
        row = {"campaign": c["name"], "result": r["id"], "round": r.get("round"), "proposal": r.get("proposal"),
               "smiles": r["smiles"], "name": r.get("name"), "cas": r.get("cas"), "IE": r["IE"], "IP": r["IP"],
               "entered_as": r.get("entered_as"), **_by_cols(r), "measured_at": r.get("measured_at"),
               "strategy": r.get("strategy"),
               "score_at_proposal": r.get("score"), "predicted_IP_at_proposal": r.get("predicted_IP"),
               "predicted_sd_at_proposal": r.get("predicted_sd"),
               "in_your_data": (r.get("transferred") or {}).get("own_id") or ""}
        for k in TARGET_FIELDS:
            row[f"target_{k}"] = c["target"].get(k, "")
        rows.append(row)
    df = pd.DataFrame(rows, columns=EXPORT_COLS)
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].map(_no_formula)
    if p.suffix.lower() == ".xlsx":
        df.to_excel(p, index=False)
    else:
        df.to_csv(p, index=False, encoding="utf-8-sig")
    return p


# =============================================================================================== training
def _sample_rows(c: dict, recs: list[dict], d: pd.DataFrame, batch: str, weight: float) -> pd.DataFrame:
    """Rows in the format of own.samples() (what training.own_rows reads) for (key, smiles, IE) records under the
    target conditions, each with train_weight = weight."""
    from . import materials, own
    from .modeling import predict
    if not recs:
        return own.empty()
    q, msgs = predict.build_queries([target_item(c, r["smiles"]) for r in recs], d, materials.lookup())
    q.attrs.pop("material_kind", None)
    ie = np.array([float(r["IE"]) for r in recs])
    out = pd.DataFrame({"own_id": [f"{batch}:{r['id']}" for r in recs], "batch": batch,
                        "row": np.arange(1, len(recs) + 1), "added_at": "", "origin": batch,
                        "messages": [" | ".join(m) for m in msgs]})
    out = pd.concat([out, q.reset_index(drop=True)], axis=1)
    out["IE"] = ie
    out["IP"] = scale.ip_of(ie)
    out = own.conform(out)
    out["train_weight"] = float(weight)
    return out


def counted_results(c: dict, use_own: bool, own_ids: set) -> list[dict]:
    """The campaign's results that enter its training: all, except those in the user's samples (transferred, still in
    the store) while the samples are used."""
    out = []
    for r in c["results"]:
        if not is_measured(r):
            continue
        if use_own and in_your_data(r, own_ids):
            continue
        out.append(r)
    return out


class Training:
    """The training of a campaign's ranking model: samples (own and campaign rows, own.samples() format), labels, the
    training set (training.TrainingSet) and how to add placeholders."""

    def __init__(self, c: dict, data: Data):
        from . import own, training
        self.c, self.data = c, data
        self.spec = training.settings()
        self.weight = float(c["settings"]["weight"])
        mine = own.samples() if self.spec["use_own"] else own.empty()
        self.own_ids = set(mine["own_id"].astype(str)) if len(mine) else set()
        self.labels = {b["id"]: b.get("label") or b["id"] for b in own.batches()} if len(mine) else {}
        self.batch = f"campaign-{c['id']}"
        self.labels[self.batch] = f"campaign {c['name']}"
        self.labels["placeholder"] = "placeholder"
        self.results = counted_results(c, self.spec["use_own"], self.own_ids)
        camp = _sample_rows(c, self.results, data.d, self.batch, self.weight)
        self.samples = pd.concat([mine, camp], ignore_index=True) if len(mine) else camp
        self.ts = self._build(self.samples)

    def _build(self, samples):
        from . import training
        return training.build(self.data.d, {"use_own": True, "own_factor": self.spec["own_factor"]}, samples=samples,
                              labels=self.labels)

    def with_placeholders(self, ph: list[dict]):
        """The training set plus placeholder rows ({"id", "smiles", "IE"}): in memory only."""
        rows = _sample_rows(self.c, ph, self.data.d, "placeholder", self.weight)
        return self._build(pd.concat([self.samples, rows], ignore_index=True) if len(self.samples) else rows)

    def describe(self) -> dict:
        own_n = self.ts.own_rows - len(self.results)
        parts = ["ExCorr 2.0"]
        if own_n > 0:
            parts.append(f"{own_n:,} of your samples (each counts {self.spec['own_factor']:g} times)")
        if self.results:
            parts.append(f"{len(self.results)} result{'s' if len(self.results) != 1 else ''} of this campaign (each "
                         f"counts {self.weight:g} times)")
        return {"id": self.ts.id, "rows": int(len(self.ts.frame)), "own_samples": max(own_n, 0),
                "campaign_results": len(self.results), "label": " and ".join(parts)}

    def model(self, name: str):
        """A model of this training set: the stored file where there is one (Predict's store for ExCorr 2.0 alone or
        Predict's own set; the campaigns' store otherwise), else a fit that is stored."""
        from .modeling import predict
        ts = self.ts
        if ts.weights is None:
            return predict.get(name, ts.frame)[0]
        if not self.results and predict.model_file(name, ts.id, None, predict.models_dir()).exists():
            return predict.get(name, ts.frame, weights=ts.weights, set_id=ts.id)[0]
        return predict.get(name, ts.frame, folder=models_dir(), weights=ts.weights, set_id=ts.id)[0]


# =============================================================================================== ranking
def score(mean, sd, strategy: str, k: float = 1.0, goal: str = "inhibitor") -> np.ndarray:
    """The score of each candidate (larger is better): exploration sd; exploitation g*mean; balanced g*mean + k*sd
    (g = +1 for inhibitors, -1 for accelerators). NaN where mean or sd is missing."""
    g = 1.0 if goal == "inhibitor" else -1.0
    mean, sd = np.asarray(mean, float), np.asarray(sd, float)
    if strategy == "exploration":
        return sd.copy()
    if strategy == "exploitation":
        return g * mean
    if strategy == "balanced":
        return g * mean + float(k) * sd
    raise CampaignError(f"unknown strategy {strategy!r}")


def _block(key: str) -> str:
    """The stereo-free identity of a candidate: the first block of its InChIKey (stereoisomers share it), else its
    key (a structure without an InChIKey)."""
    key = str(key or "")
    return key if key.startswith("smiles:") or "-" not in key else key.split("-")[0]


def same_structure(skeleton, key) -> str:
    """The key of the "same structure" rule of a batch: the parent structure, i.e. the first InChIKey block of the
    largest fragment (the pool's `skeleton`, the release's inchikey_skeleton: counter-ions, the charge state and the
    configuration do not enter, so a sodium salt, its acid and their stereoisomers share it; the key the paper's
    splits use to keep a salt with its parent), else the first block of the candidate's own InChIKey (_block)."""
    s = "" if skeleton is None or (isinstance(skeleton, float) and not math.isfinite(skeleton)) else str(skeleton)
    return s if s and s not in ("nan", "None", "<NA>") else _block(key)


def _skeleton_of(smiles: str) -> str:
    try:
        from .modeling import predict
        return predict.mol_info(smiles)["inchikey_skeleton"] or ""
    except Exception:                                      # noqa: BLE001 - an unreadable structure: no skeleton
        return ""


def _structure_of(rec: dict, by_key: dict | None = None) -> str:
    """same_structure of a proposal or result: stored with it (`skeleton`), else the pool's (by_key: key -> rule key),
    else computed from its SMILES."""
    if rec.get("skeleton"):
        return same_structure(rec["skeleton"], rec.get("key"))
    if by_key and rec.get("key") in by_key:
        return by_key[rec["key"]]
    return same_structure(_skeleton_of(rec.get("smiles") or ""), rec.get("key"))


def build_batch(mean, sd, ranker, n: int, strategy: str, k: float, goal: str, eligible, progress=None,
                blocks=None, blocked=None, fps=None, similarity: float = 1.0, stats: dict | None = None) -> list[dict]:
    """Pick n candidates one at a time: after each pick the ranker takes the candidate as a placeholder with its
    predicted value (ranker.place) and returns the new mean and SD of all candidates; the next pick is taken from
    those. eligible: mask of candidates that may be picked. Ties: the lower position first.
    Diversity, in every strategy: a candidate whose block (blocks: same_structure, the parent structure) equals that of
    a pick of this batch or one of `blocked` (the open proposals) is skipped. For exploitation, whose score ignores the
    uncertainty that the placeholders lower, a candidate whose Tanimoto (fps: the fingerprints of the ranking) to a
    pick of this batch is above `similarity` is skipped as well (1: no such limit).
    stats (a dict, filled in): how many eligible candidates each rule skipped: "open_proposal" (the same structure as
    an open proposal), "same_structure" (as a pick of this batch), "similar" (exploitation's limit)."""
    mean, sd = np.asarray(mean, float).copy(), np.asarray(sd, float).copy()
    ok = np.asarray(eligible, bool).copy()
    st = {"open_proposal": 0, "same_structure": 0, "similar": 0}
    if blocks is not None:
        blocks = np.asarray(blocks, dtype=object)
        if blocked:
            hit = np.isin(blocks, list(blocked))
            st["open_proposal"] = int((ok & hit).sum())
            ok &= ~hit
    picks = []
    for j in range(n):
        s = score(mean, sd, strategy, k, goal)
        cand = np.flatnonzero(ok & np.isfinite(s))
        if not len(cand):
            break
        i = int(cand[np.lexsort((cand, -s[cand]))[0]])
        lo_hi = ranker.interval(i) if hasattr(ranker, "interval") else (None, None)
        picks.append({"index": i, "predicted_IP": float(mean[i]), "predicted_sd": float(sd[i]), "score": float(s[i]),
                      "predicted_lo": _f(lo_hi[0]), "predicted_hi": _f(lo_hi[1])})
        ok[i] = False
        if blocks is not None:
            same = ok & (blocks == blocks[i])
            st["same_structure"] += int(same.sum())
            ok &= ~same
        if strategy == "exploitation" and fps is not None and similarity < 1.0:
            from .modeling import features as feat
            near = ok & (feat.tanimoto(fps[i:i + 1], fps)[0].astype(float) > similarity)
            st["similar"] += int(near.sum())
            ok &= ~near
        if stats is not None:
            stats.update(st)
        if progress:
            progress(j / n, f"pick {j + 1} of {n}")
        if j + 1 < n and ok.any():
            mean, sd = ranker.place(i, float(mean[i]))
            mean, sd = np.asarray(mean, float).copy(), np.asarray(sd, float).copy()
    if stats is not None:
        stats.update(st)
    return picks


def _chunked(fn, q, progress, lo, hi, text):
    """fn(q part) -> tuple of arrays, over chunks of CHUNK rows, with progress from lo to hi."""
    parts = []
    n = len(q)
    for a in range(0, n, CHUNK):
        if progress:
            progress(lo + (hi - lo) * a / max(n, 1), f"{text} ({a:,} of {n:,})")
        parts.append(fn(q.iloc[a:a + CHUNK]))
    return tuple(np.concatenate([p[j] for p in parts]) for j in range(len(parts[0]))) if parts else ()


class _GPState:
    """A GP of the training set with placeholders, for one pool of query rows: latent SD per candidate, the mean,
    and the smallest kernel value of each candidate's local set (to know whom a new placeholder can reach)."""

    def __init__(self, training: Training, base, q: pd.DataFrame, ph: list[dict], progress=None, lo=0.0, hi=1.0):
        from .modeling import features as feat
        from .modeling import models
        self.t, self.base, self.q = training, base, q.reset_index(drop=True)
        fitted = base.params.get("fitted") or {}
        self.kw = {**{k: v for k, v in base.params.items() if k != "fitted"},
                   "lengthscale_grid": (fitted["lengthscale"],), "noise_grid": (fitted["noise_ratio"],)}
        self.ph = list(ph)
        self.gp = self._fit() if self.ph else base
        self.mean, self.latent, self.kth, self.noise = _chunked(self._predict, self.q, progress, lo, hi,
                                                                "predicting the candidates")
        self.fp = feat.morgan(list(feat.structure_key(self.q).astype(str)), n_bits=models.TanimotoGP.N_BITS,
                              counts=False)
        self._models = models

    def _fit(self):
        from .modeling import models
        ts = self.t.with_placeholders(self.ph)
        return models.make("gp", **self.kw).fit(ts.frame, ts.frame["y"], sample_weight=ts.weights)

    def _predict(self, part):
        mean, latent, noise = self.gp.predict_parts(part)
        _, k = self.gp.local(part)
        return mean, latent, k[:, -1], noise

    def interval(self, i: int):
        """The GP's 90 % interval for a new measurement of candidate i now (latent variance + noise, normal)."""
        sd = math.sqrt(float(self.latent[i]) ** 2 + float(self.noise[i]) ** 2)
        z = self.gp.z
        return float(self.mean[i]) - z * sd, float(self.mean[i]) + z * sd

    def place(self, i: int, value: float):
        """Add candidate i as a placeholder with this predicted IP; predict again the candidates it can reach."""
        from .modeling import features as feat
        self.ph.append({"id": f"pick{len(self.ph)}", "smiles": str(self.q["input_smiles"].iloc[i]),
                        "IE": float(scale.ie_of(value))})
        self.gp = self._fit()
        s2 = float(self.gp.params["fitted"]["signal_var"])
        T = feat.tanimoto(self.fp[i:i + 1], self.fp)[0].astype(float)
        reach = np.flatnonzero((s2 * T >= self.kth * (1 - 1e-6)) | (np.arange(len(T)) == i))
        if len(reach):
            m, lat, k, nz = self._predict(self.q.iloc[reach])
            self.mean[reach], self.latent[reach], self.kth[reach], self.noise[reach] = m, lat, k, nz
        self.reached = len(reach)
        return self.mean, self.latent


class GPRanker:
    name = "gp"
    method = ("Gaussian process: each pick is added with its predicted value as a placeholder and the GP is fitted "
              "again with its hyperparameters kept; the candidates near it get a smaller uncertainty")

    def __init__(self, training: Training, ph: list[dict], progress=None):
        self.t, self.ph, self.progress = training, ph, progress

    def start(self, q):
        base = self.t.model("gp")
        self.state = _GPState(self.t, base, q, self.ph, self.progress, 0.3, 0.8)
        return self.state.mean, self.state.latent

    def place(self, i, value):
        return self.state.place(i, value)

    def interval(self, i):
        return self.state.interval(i)

    def measured(self, idx):
        """The prediction stored with the picks idx: the GP fitted on measured data only (the training set without
        any placeholder, neither of this batch nor of open proposals): mean, latent SD (the model's SD), the SD for a
        new measurement (latent and noise variance) and the 90 % interval for a new measurement."""
        base = self.state.base
        part = self.state.q.iloc[list(idx)]
        mean, lat, noise = (np.asarray(x, float) for x in base.predict_parts(part))
        new = np.sqrt(lat ** 2 + noise ** 2)
        return {"mean": mean, "sd": lat, "sd_new": new, "lo": mean - base.z * new, "hi": mean + base.z * new}


class CompactRanker:
    name = "compact"
    method = ("the paper's model ranks; for the placeholders the Gaussian process is used: each pick is added to the "
              "GP with its predicted value, and the member SD of a candidate is scaled by how much the GP's "
              "uncertainty of that candidate falls")

    def __init__(self, training: Training, ph: list[dict], progress=None):
        self.t, self.ph, self.progress = training, ph, progress

    def start(self, q):
        if self.progress:
            self.progress(0.2, "the paper's model (fitted once per training set, about a minute)")
        m = self.m = self.t.model("compact")

        def both(p):
            mean, lo, hi = m.predict(p)
            return mean, m.member_sd(p), lo, hi
        self.mean, self.msd, self.lo, self.hi = _chunked(both, q, self.progress, 0.25, 0.4,
                                                         "predicting with the paper's model")
        gp = self.t.model("gp")
        if self.ph:
            self.lat0 = _chunked(lambda p: (gp.predict_parts(p)[1],), q, self.progress, 0.4, 0.55,
                                 "uncertainty of the Gaussian process")[0]
        self.state = _GPState(self.t, gp, q, self.ph, self.progress, 0.55, 0.8)
        if not self.ph:
            self.lat0 = self.state.latent.copy()
        return self.mean, self._sd()

    def _sd(self):
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(self.lat0 > 0, self.state.latent / self.lat0, 1.0)
        return self.msd * np.clip(ratio, 0.0, 1.0)

    def place(self, i, value):
        self.state.place(i, value)
        return self.mean, self._sd()

    def interval(self, i):
        """The paper's model's 90 % interval for a new measurement (out-of-bag residuals; placeholders do not change it)."""
        return float(self.lo[i]), float(self.hi[i])

    def measured(self, idx):
        """The prediction stored with the picks idx: the paper's model fitted on measured data only (it never sees a
        placeholder): mean, member SD (the model's SD, not scaled by the placeholders), its 90 % interval for a new
        measurement and the SD for a new measurement taken from that interval ((hi - lo) / (2 z))."""
        idx = list(idx)
        lo, hi = np.asarray(self.lo, float)[idx], np.asarray(self.hi, float)[idx]
        z = float(getattr(self.m, "z", Z90))
        return {"mean": np.asarray(self.mean, float)[idx], "sd": np.asarray(self.msd, float)[idx],
                "sd_new": (hi - lo) / (2 * z), "lo": lo, "hi": hi}


RANKERS = {"gp": GPRanker, "compact": CompactRanker}


def expected_seconds(c: dict, n_pool: int | None = None) -> int:
    """Rough seconds of a ranking on the development PC: the model (if not stored), the pool's prediction, the
    picks."""
    s = c["settings"]
    n = int(n_pool if n_pool is not None else (c.get("pool") or {}).get("size") or 0)
    model = s["model"]
    t = 10 + n * 0.004 + FIT_S.get("gp", 12) + n * PREDICT_S["gp"]
    if model == "compact":
        t += FIT_S["compact"] + n * PREDICT_S["compact"]
    t += (s["batch_size"] - 1) * (GP_FIXED_FIT_S + 2)
    return int(round(t))


def rank(cid: str, data: Data, progress=None, by: str | None = None) -> dict:
    """Rank the pool and propose a batch (a new round): see the module docstring. Stores the round, its proposals and
    the ranking of the pool when done; nothing is stored when it fails or is cancelled. When the pool table cannot be
    written after the round was stored, the round stays and the message says so."""
    t0 = time.perf_counter()
    prog = progress or (lambda f, t: None)
    c = _read(cid)
    fp0 = _fingerprint(c)
    s = c["settings"]
    pool = read_pool(cid)
    if not len(pool):
        raise CampaignError("The pool is empty: build it first.")
    if not target_item(c):
        raise CampaignError("Give the target conditions first.")
    prog(0.0, "the training set of the campaign")
    tr = Training(c, data)
    prog(0.05, "reading the candidates under the target conditions")
    q = queries(c, pool, data.d, lambda f, t: prog(0.05 + 0.1 * f, t))
    pool = _flags(c, pool, data, q)
    open_p = [p for p in c["proposals"] if p.get("state") == "open" and p.get("placeholder")]
    ph = [{"id": p["id"], "smiles": p["smiles"], "IE": float(scale.ie_of(p["predicted_IP"]))} for p in open_p
          if _f(p.get("predicted_IP")) is not None]
    ranker = RANKERS[s["model"]](tr, ph, prog)
    prog(0.15, f"fitting or reading the ranking model ({MODEL_LABELS.get(s['model'], s['model'])})")
    mean, sd = ranker.start(q)
    mean0, sd0 = np.array(mean, float), np.array(sd, float)           # the rankers update their arrays in place
    blocks = np.array([same_structure(sk, k) for sk, k in zip(pool["skeleton"], pool["key"])], dtype=object)
    by_key = dict(zip(pool["key"].astype(str), blocks))
    # a structure with a result is not proposed again, nor is another form of its parent structure (a salt, its
    # acid, a stereoisomer: the batch rule's same_structure); proposals marked not measured: the exact structure
    taken = {r["key"] for r in c["results"]} | {p["key"] for p in c["proposals"] if p["state"] in ("open", "not_measured")}
    ok = q["smiles_ok"].to_numpy(bool) & ~pool["key"].isin(taken).to_numpy()
    measured_blocks = {_structure_of(r, by_key) for r in c["results"]}
    hit = np.isin(blocks, list(measured_blocks)) if measured_blocks else np.zeros(len(pool), bool)
    skipped: dict = {"result": int((ok & hit).sum())}
    ok &= ~hit
    if s["skip_measured"]:
        ok &= pool["measured_IP"].isna().to_numpy()
    sc0 = score(mean0, sd0, s["strategy"], s["k"], c["goal"])
    blocked = {_structure_of(p, by_key) for p in c["proposals"] if p.get("state") == "open"}
    fps = None
    sim = float(s.get("similarity", 1.0))
    if s["strategy"] == "exploitation" and sim < 1.0:
        from .modeling import features as feat
        from .modeling import models as models_mod
        fps = feat.morgan(list(feat.structure_key(q.reset_index(drop=True)).astype(str)),
                          n_bits=models_mod.TanimotoGP.N_BITS, counts=False)
    picks = build_batch(mean0, sd0, ranker, s["batch_size"], s["strategy"], s["k"], c["goal"], ok,
                        lambda f, t: prog(0.8 + 0.19 * f, t), blocks=blocks, blocked=blocked, fps=fps,
                        similarity=sim, stats=skipped)
    if not picks:
        raise CampaignError("No candidate can be proposed: every candidate is measured already, proposed or left out"
                            + (f" ({skip_text(skipped, sim)})" if any(skipped.values()) else "") + ".")
    prog(0.99, "saving")
    # what is stored as the prediction of a pick: the model fitted on measured data only (no placeholder of this batch
    # or of open proposals); the values the ranking used after the placeholders are kept as rank_IP, rank_sd, score
    t_m = time.perf_counter()
    idx = [pk["index"] for pk in picks]
    if hasattr(ranker, "measured"):
        pm = ranker.measured(idx)
    else:                                                 # a ranker without placeholders of its own (tests)
        lo = np.array([np.nan if pk["predicted_lo"] is None else pk["predicted_lo"] for pk in picks], float)
        hi = np.array([np.nan if pk["predicted_hi"] is None else pk["predicted_hi"] for pk in picks], float)
        pm = {"mean": mean0[idx], "sd": sd0[idx], "lo": lo, "hi": hi, "sd_new": (hi - lo) / (2 * Z90)}
    measured_s = time.perf_counter() - t_m
    order = np.lexsort((np.arange(len(sc0)), -np.nan_to_num(sc0, nan=-np.inf)))
    rnk = np.empty(len(sc0), float)
    rnk[order] = np.arange(1, len(sc0) + 1)
    rnk[~np.isfinite(sc0)] = np.nan
    secs = round(time.perf_counter() - t0, 1)
    out = {}

    def fn(c2):
        if _fingerprint(c2) != fp0:
            raise CampaignError("The campaign changed while it was ranked (goal, target conditions, pool or settings): "
                                "this batch was discarded. Propose a batch again.")
        # results entered and proposals made while the job ran: a pick of such a parent structure is dropped
        have = {_structure_of(x, by_key) for x in c2["results"]}
        open_now = {_structure_of(p, by_key) for p in c2["proposals"] if p.get("state") == "open"}
        r = len(c2["rounds"]) + 1
        props, dropped = [], []
        for j, pk in enumerate(picks):
            row = pool.iloc[pk["index"]]
            why = ("a result was entered for it (the same parent structure) while the batch was built"
                   if blocks[pk["index"]] in have else
                   "it was proposed (the same structure) while the batch was built"
                   if blocks[pk["index"]] in open_now else "")
            if why:
                dropped.append({"key": row["key"], "smiles": row["smiles"], "name": row["name"], "reason": why})
                continue
            n_ = len(props) + 1
            props.append({"id": f"p{r}-{n_}", "round": r, "rank": n_, "key": row["key"], "smiles": row["smiles"],
                          "name": row["name"], "cas": row["cas"], "skeleton": str(blocks[pk["index"]]),
                          "predicted_IP": _f(pm["mean"][j]), "predicted_sd": _f(pm["sd"][j]),
                          "predicted_sd_new": _f(pm["sd_new"][j]), "predicted_lo": _f(pm["lo"][j]),
                          "predicted_hi": _f(pm["hi"][j]), "prediction_from": "measured",
                          "rank_IP": pk["predicted_IP"], "rank_sd": pk["predicted_sd"], "score": pk["score"],
                          "strategy": s["strategy"], "state": "open", "placeholder": True, "result": None})
        if not props:
            raise CampaignError("Every pick of this batch was entered as a result or proposed while the batch was "
                                "built: nothing was stored. Propose a batch again.")
        c2["proposals"].extend(props)
        c2["rounds"].append({"round": r, "created_at": _now(), "strategy": s["strategy"], "k": s["k"],
                             "model": s["model"], "batch_size": s["batch_size"], "goal": c2["goal"],
                             "training": tr.describe(), "placeholders_open": len(ph),
                             "placeholder_method": ranker.method, "pool_ranked": int(len(pool)),
                             "eligible": int(ok.sum()), "seconds": secs, "target": dict(c2["target"]),
                             "skipped": dict(skipped), "similarity": sim if s["strategy"] == "exploitation" else None,
                             "dropped": dropped, "proposed": len(props), "by": _who(by)})
        _log(c2, by, f"proposed round {r}: {len(props)} proposals")
        out["round"] = r
        out["proposals"] = props
        out["dropped"] = dropped
    with _LOCK:
        pool2 = pool.copy()
        pool2["predicted_IP"], pool2["predicted_sd"], pool2["score"] = mean0, sd0, sc0
        pool2["rank"] = pd.array([None if not np.isfinite(x) else int(x) for x in rnk], dtype="Int64")
        c_now = _update(cid, fn)
        # the round and its proposals are stored now (campaign.json); the pool's ranking columns are only the order
        # of the pool table, so a failure here does not undo the round: the table keeps the earlier ranking
        pool2["ranked_round"] = out["round"]
        try:
            _write_pool(cid, pool2)
            pool_note = ""
        except (CampaignError, OSError):
            pool_note = (" The round is stored; the ranking columns of the pool table could not be updated (the "
                         "file is open in another program?) and still show the earlier ranking.")
    n, asked = len(out["proposals"]), s["batch_size"]
    msg = f"Round {out['round']}: {n} proposal{'s' if n != 1 else ''}"
    if n < asked:
        msg += f" of {asked} asked"
    msg += f" from {int(ok.sum()):,} eligible candidates ({secs:g} s)."
    if len(picks) < asked:
        msg += (f" The batch is shorter than asked: {skip_text(skipped, sim)}." if any(skipped.values()) else
                " The batch is shorter than asked: no further candidate was eligible.")
    elif any(skipped.values()):
        t_ = skip_text(skipped, sim)
        msg += f" {t_[:1].upper()}{t_[1:]}."
    if out["dropped"]:
        d_ = len(out["dropped"])
        msg += (f" {d_} pick{'s were' if d_ != 1 else ' was'} dropped because a result was entered for it or it was "
                "proposed while the batch was built.")
    msg += pool_note
    return {"round": out["round"], "proposals": out["proposals"], "seconds": secs, "campaign": view(c_now),
            "measured_prediction_s": round(measured_s, 3), "dropped": out["dropped"], "skipped": dict(skipped),
            "message": msg}


def skip_text(st: dict, sim: float = 1.0) -> str:
    """How many candidates each rule of a batch skipped, in words."""
    parts = []
    if st.get("result"):
        n = st["result"]
        parts.append(f"{n} candidate{'s' if n != 1 else ''} with the same parent structure as a result (salt forms and "
                     "stereoisomers)")
    if st.get("open_proposal"):
        n = st["open_proposal"]
        parts.append(f"{n} candidate{'s' if n != 1 else ''} with the same parent structure as an open proposal")
    if st.get("same_structure"):
        n = st["same_structure"]
        parts.append(f"{n} with the same parent structure as a pick of this batch (salt forms and stereoisomers)")
    if st.get("similar"):
        n = st["similar"]
        parts.append(f"{n} more similar than {sim:.2f} (Tanimoto) to a pick of this batch")
    return ("skipped " if parts else "") + "; ".join(parts)


# =============================================================================================== the view
def _best(c: dict, results: list[dict]):
    vals = [r for r in results if is_measured(r)]
    if not vals:
        return None
    f = max if c.get("goal", "inhibitor") == "inhibitor" else min
    b = f(vals, key=lambda r: r["IP"])
    return {"IP": b["IP"], "IE": b["IE"], "result": b["id"], "name": b.get("name") or "", "round": b.get("round")}


def view(c: dict) -> dict:
    """The campaign with what the page shows besides it: the folder, the open placeholders, per round its proposals
    and the best value so far, the points of the chart (measured against predicted IP)."""
    rounds = []
    by_round: dict = {}
    for p in c["proposals"]:
        by_round.setdefault(p["round"], []).append(p)
    res = {r["id"]: r for r in c["results"]}
    for rd in c["rounds"]:
        r = rd["round"]
        upto = [x for x in c["results"] if (x.get("round") or 0) <= r]
        rounds.append({**rd, "proposals": [{**p, "measured_IP": res[p["result"]]["IP"] if p.get("result") in res else None,
                                            "measured_IE": res[p["result"]]["IE"] if p.get("result") in res else None}
                                           for p in by_round.get(r, [])],
                       "best_so_far": _best(c, upto)})
    points = [{"result": r["id"], "round": r.get("round"), "name": r.get("name") or r["smiles"], "smiles": r["smiles"],
               "predicted_IP": r["predicted_IP"], "predicted_sd": r.get("predicted_sd"), "IP": r["IP"], "IE": r["IE"]}
              for r in c["results"] if is_measured(r) and _f(r.get("predicted_IP")) is not None]
    try:
        store = own_ids()
        to_transfer = sum(1 for r in c["results"] if is_measured(r) and not in_your_data(r, store))
    except OSError:                                       # own.StoreUnavailable: not known now
        store, to_transfer = set(), None
    out = dict(c)
    out["pool"] = dict(c.get("pool") or {})
    problem = pool_problem(c["id"], c)
    if problem:
        out["pool"]["damaged"] = problem
    out["results"] = [{**r, "in_your_data": in_your_data(r, store), "measured": is_measured(r)}
                      for r in c.get("results", [])]
    out.update(folder=str(folder(c["id"])), history=rounds, chart=points, best=_best(c, c["results"]),
               placeholders=sum(1 for p in c["proposals"] if p.get("placeholder") and p.get("state") == "open"),
               unproposed_results=sum(1 for r in c["results"] if not r.get("proposal")),
               to_transfer=to_transfer, expected_seconds=expected_seconds(c), evaluation=evaluation(c),
               ranking=running_job(c["id"]) is not None)
    return clean(out)


# =============================================================================================== evaluation
EVAL_MIN_SPEARMAN = 4          # measured proposals a round needs for a rank correlation
EVAL_TREND = (3, 3)            # rounds, measured values each: below, no sentence about the course over rounds


def _stats(rows: list[dict]) -> dict:
    """Statistics of measured proposals (each with predicted_IP and the measured IP; their predictions were stored
    at proposal time). n = 1: the difference only."""
    n = len(rows)
    out = {"n": n, "mean_predicted": None, "mean_measured": None, "bias": None, "mae": None, "rmse": None,
           "in_interval": None, "with_interval": 0, "spearman": None, "mean_sd": None, "difference": None,
           "with_sd_new": 0, "without_sd_new": 0, "mae_sd_new": None, "mean_sd_new": None,
           "with_placeholders": sum(1 for r in rows if r.get("prediction_from") == "with placeholders")}
    if not n:
        return out
    pred = np.array([r["predicted_IP"] for r in rows], float)
    meas = np.array([r["IP"] for r in rows], float)
    diff = meas - pred
    out.update(mean_predicted=float(pred.mean()), mean_measured=float(meas.mean()), bias=float(diff.mean()))
    sds = [r["predicted_sd"] for r in rows if _f(r.get("predicted_sd")) is not None]
    out["mean_sd"] = float(np.mean(sds)) if sds else None              # the model's SD (no measurement scatter)
    # the comparison of the error with the SD expected for a new measurement: rows with that SD only
    cmp_ = [r for r in rows if _f(r.get("predicted_sd_new")) is not None]
    out.update(with_sd_new=len(cmp_), without_sd_new=n - len(cmp_))
    if cmp_:
        out["mae_sd_new"] = float(np.mean([abs(r["IP"] - r["predicted_IP"]) for r in cmp_]))
        out["mean_sd_new"] = float(np.mean([r["predicted_sd_new"] for r in cmp_]))
    iv = [r for r in rows if _f(r.get("predicted_lo")) is not None and _f(r.get("predicted_hi")) is not None]
    out["with_interval"] = len(iv)
    out["in_interval"] = sum(1 for r in iv if r["predicted_lo"] <= r["IP"] <= r["predicted_hi"]) if iv else None
    if n == 1:
        out["difference"] = float(diff[0])
        return out
    out.update(mae=float(np.abs(diff).mean()), rmse=float(np.sqrt((diff ** 2).mean())))
    if n >= EVAL_MIN_SPEARMAN:
        r = _spearman(pred, meas)
        out["spearman"] = r if np.isfinite(r) else None
    return out


def _measured_after(r: dict, rnd: int, rounds: list[dict]):
    """The last round proposed after round rnd and before the result r was entered (None: entered before the next
    round): the proposal is still shown, and evaluated, in its own round with the prediction stored then."""
    def at(x):
        try:
            return datetime.datetime.fromisoformat(str(x))
        except (TypeError, ValueError):
            return None
    t = at(r.get("measured_at"))
    if t is None:
        return None
    later = []
    for rd in rounds:
        ct = at(rd.get("created_at"))
        if isinstance(rd.get("round"), int) and rd["round"] > rnd and ct is not None:
            try:
                if ct <= t:
                    later.append(rd["round"])
            except TypeError:                              # one stamp with, one without a time zone
                continue
    return max(later) if later else None


def evaluation(c: dict) -> dict:
    """How the predictions stored at proposal time compare with the values measured afterwards: per round and over all
    rounds (proposed, measured, open, not measured; mean predicted and measured IP, bias = mean of measured minus
    predicted, mean absolute error, RMSE, the measured values inside the stored 90 % interval (proposals without one
    are not counted there), the rank correlation from EVAL_MIN_SPEARMAN measured values on, the mean predicted SD, the
    best measured value of the round and so far, by the goal), one row per measured proposal, the results not
    proposed (no prediction: counted, never in the statistics) and plain sentences. Never a prediction of a model
    trained on the measured value: only what was stored with the proposal."""
    res = {r["id"]: r for r in c.get("results", []) if is_measured(r)}
    better = max if c.get("goal", "inhibitor") == "inhibitor" else min
    rounds_meta = {r["round"]: r for r in c.get("rounds", [])}
    samples, by_round = [], {}
    for p in c.get("proposals", []):
        rd = by_round.setdefault(p["round"], {"proposed": 0, "open": 0, "not_measured": 0, "rows": []})
        rd["proposed"] += 1
        if p.get("state") == "open":
            rd["open"] += 1
        elif p.get("state") == "not_measured":
            rd["not_measured"] += 1
        r = res.get(p.get("result")) if p.get("state") == "measured" else None
        if r is None or _f(p.get("predicted_IP")) is None:
            continue
        meta = rounds_meta.get(p["round"], {})
        lo, hi = _f(p.get("predicted_lo")), _f(p.get("predicted_hi"))
        sd_new = _f(p.get("predicted_sd_new"))
        if sd_new is None and lo is not None and hi is not None and hi >= lo:
            sd_new = (hi - lo) / (2 * Z90)                 # a proposal stored before predicted_sd_new existed
        if p.get("prediction_from") == "measured":
            basis = "measured data only"
        elif (p.get("rank") or 1) > 1 or (meta.get("placeholders_open") or 0) > 0:
            basis = "with placeholders"                   # stored before this rule: taken after placeholders
        else:
            basis = "measured data only"                  # the first pick with no open proposal: no placeholder
        after = _measured_after(r, p["round"], c.get("rounds", []))
        row = {"round": p["round"], "rank": p.get("rank"), "proposal": p["id"], "result": r["id"], "key": p["key"],
               "name": p.get("name") or "", "smiles": p["smiles"], "strategy": p.get("strategy") or meta.get("strategy"),
               "model": meta.get("model"), "predicted_IP": float(p["predicted_IP"]),
               "predicted_sd": _f(p.get("predicted_sd")), "predicted_sd_new": sd_new, "predicted_lo": lo,
               "predicted_hi": hi, "prediction_from": basis, "rank_IP": _f(p.get("rank_IP")),
               "rank_sd": _f(p.get("rank_sd")), "IE": float(r["IE"]), "IP": float(r["IP"]),
               "difference": float(r["IP"]) - float(p["predicted_IP"]), "measured_after_round": after,
               **_by_cols(r)}
        samples.append(row)
        rd["rows"].append(row)
    samples.sort(key=lambda x: (x["round"], x["rank"] or 0))
    rounds, so_far = [], None
    for k in sorted(set(by_round) | set(rounds_meta)):
        rd = by_round.get(k, {"proposed": 0, "open": 0, "not_measured": 0, "rows": []})
        meta = rounds_meta.get(k, {})
        rows = sorted(rd["rows"], key=lambda x: x["rank"] or 0)
        best = better(rows, key=lambda x: x["IP"]) if rows else None
        if best is not None and (so_far is None or better(so_far["IP"], best["IP"]) == best["IP"]):
            so_far = best
        pick = lambda b: None if b is None else {"IP": b["IP"], "IE": b["IE"], "name": b["name"] or b["smiles"],
                                                 "result": b["result"], "round": b["round"]}
        rounds.append({"round": k, "strategy": meta.get("strategy"), "model": meta.get("model"),
                       "proposed": rd["proposed"], "measured": len(rows), "open": rd["open"],
                       "not_measured": rd["not_measured"], **_stats(rows), "best": pick(best),
                       "best_so_far": pick(so_far)})
    total = {"proposed": sum(r["proposed"] for r in rounds), "measured": len(samples),
             "open": sum(r["open"] for r in rounds), "not_measured": sum(r["not_measured"] for r in rounds),
             **_stats(samples), "best": rounds[-1]["best_so_far"] if rounds else None}
    free = [r for r in c.get("results", []) if is_measured(r) and not r.get("proposal")]
    out = {"rounds": rounds, "all": total, "samples": samples,
           "not_proposed": {"count": len(free), "results": [{"result": r["id"], "name": r.get("name") or r["smiles"]}
                                                            for r in free]},
           "goal": c.get("goal", "inhibitor")}
    out["sentences"] = evaluation_sentences(out)
    return out


def evaluation_sentences(ev: dict) -> list[str]:
    a, rounds = ev["all"], ev["rounds"]
    if not a["measured"]:
        return ["No proposal has a measured value yet: there is nothing to compare."]
    nr = len(rounds)
    first = (f"Over {nr} round{'s' if nr != 1 else ''}, {a['measured']} of {a['proposed']} "
             f"proposal{'s' if a['proposed'] != 1 else ''} {'were' if a['measured'] != 1 else 'was'} measured; ")
    b, many = a["bias"], a["measured"] > 1
    if abs(b) < 0.005:
        first += (f"the measured value{'s were on average' if many else ' was'} equal to the prediction"
                  f"{'s' if many else ''} (difference below 0.005 IP)")
    else:
        first += (f"the measured value{'s were on average' if many else ' was'} {abs(b):.2f} IP "
                  f"{'above' if b > 0 else 'below'} the prediction{'s' if many else ''}")
    if a["mae"] is not None:
        first += f" (mean absolute error {a['mae']:.2f} IP)"
    if a["with_interval"]:
        first += (f"; {a['in_interval']} of {a['with_interval']} lay inside the predicted 90 % interval")
    out = [first + "."]
    if a["with_sd_new"] and a["mae_sd_new"] is not None and a["with_sd_new"] > 1:
        k = a["with_sd_new"]
        t = (f"For {'these' if k == a['measured'] else f'the {k}'} proposals"
             f"{'' if k == a['measured'] else ' with a stored interval'}, the mean absolute error was "
             f"{a['mae_sd_new']:.2f} IP and the expected SD of a measurement (model uncertainty plus measurement "
             f"scatter) {a['mean_sd_new']:.2f} IP on average")
        if a["without_sd_new"]:
            m = a["without_sd_new"]
            t += (f"; {m} proposal{'s' if m != 1 else ''} without a stored interval "
                  f"{'are' if m != 1 else 'is'} left out of this comparison")
        out.append(t + ".")
    if a.get("with_placeholders"):
        m = a["with_placeholders"]
        out.append(f"{m} of the measured proposals {'were' if m != 1 else 'was'} stored before predictions were "
                   "taken from measured data only: their prediction was stored with placeholders (of the same batch or "
                   "of open proposals) and is marked so in the table.")
    full = [r for r in rounds if r["measured"] >= EVAL_TREND[1] and r["mae"] is not None]
    if len(full) >= EVAL_TREND[0]:
        out.append("The mean absolute error was " + ", ".join(f"{r['mae']:.2f}" for r in full) + " IP in rounds " +
                   ", ".join(str(r["round"]) for r in full) + " (rounds with at least "
                   f"{EVAL_TREND[1]} measured values).")
    if ev["not_proposed"]["count"]:
        n = ev["not_proposed"]["count"]
        out.append(f"{n} result{'s' if n != 1 else ''} for structures that were not proposed "
                   f"{'have' if n != 1 else 'has'} no prediction and {'are' if n != 1 else 'is'} not part of these "
                   "numbers.")
    return out


# predicted_sd: the model's SD (latent / member SD, without the measurement scatter); predicted_sd_new: the SD expected
# for a new measurement (model uncertainty plus measurement scatter); rank_IP, rank_sd: what the ranking used after
# the placeholders (not a prediction to compare with)
EVAL_COLS = ["round", "rank", "proposal", "result", "name", "smiles", "strategy", "model", "predicted_IP",
             "predicted_sd", "predicted_sd_new", "predicted_lo", "predicted_hi", "prediction_from", "IE", "IP",
             "difference", "measured_after_round", "rank_IP", "rank_sd", "entered_by", "changed_by"]
EVAL_ROUND_COLS = ["round", "strategy", "model", "proposed", "measured", "open", "not_measured", "mean_predicted",
                   "mean_measured", "bias", "mae", "rmse", "in_interval", "with_interval", "spearman", "mean_sd",
                   "with_sd_new", "mae_sd_new", "mean_sd_new", "with_placeholders", "difference", "best_IP",
                   "best_so_far_IP"]


def export_evaluation(cid: str, path) -> list[pathlib.Path]:
    """The evaluation: one row per MEASURED proposal (prediction columns named predicted_*); .xlsx holds the per-round
    table as a second sheet, .csv the rows only (one file: the file chosen, nothing else). Returns the files written."""
    from .prediction import _no_formula
    c = _read(cid)
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise CampaignError("Give the full path of the file (choose it in the dialog).")
    if p.suffix.lower() not in (".csv", ".xlsx"):
        raise CampaignError("The export is written as .csv or .xlsx: nothing was written.")
    ev = evaluation(c)
    if not ev["samples"]:
        raise CampaignError("No proposal has a measured value yet: there is nothing to export.")
    for r in ev["samples"]:                               # the placeholder rule: only measured proposals
        if _f(r.get("IP")) is None:
            raise CampaignError("A row without a measured value: nothing was written.")
    rows = pd.DataFrame(ev["samples"], columns=EVAL_COLS)
    rr = []
    for r in ev["rounds"] + [{**ev["all"], "round": "all"}]:
        rr.append({**{k: r.get(k) for k in EVAL_ROUND_COLS}, "best_IP": (r.get("best") or {}).get("IP"),
                   "best_so_far_IP": (r.get("best_so_far") or r.get("best") or {}).get("IP")})
    rounds = pd.DataFrame(rr, columns=EVAL_ROUND_COLS)
    for df in (rows, rounds):
        for col in df.columns:
            if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
                df[col] = df[col].map(_no_formula)
    if p.suffix.lower() == ".xlsx":
        with pd.ExcelWriter(p) as xw:
            rows.to_excel(xw, sheet_name="proposals", index=False)
            rounds.to_excel(xw, sheet_name="rounds", index=False)
        return [p]
    rows.to_csv(p, index=False, encoding="utf-8-sig")
    return [p]


# =============================================================================================== uncertainty check
def check_rows(data: Data, filters: dict) -> tuple[np.ndarray, dict]:
    """Mask of the training rows in the filtered subset (by sample_id), and counts."""
    from .data import FilterError
    try:
        m = data.ds.mask(filters or {})
    except FilterError as e:
        raise CampaignError(f"Filter: {e}.") from None
    ids = set(data.ds.df["sample_id"].astype(str)[m])
    d = data.d
    rows = d["sample_id"].astype(str).isin(ids).to_numpy()
    papers = int(d["paper_group"][rows].nunique())
    return rows, {"rows": int(rows.sum()), "papers": papers, "selected_in_table": int(m.sum())}


def check_estimate(data: Data, filters: dict, model: str = "gp") -> dict:
    if model not in CHECK_MODELS:
        raise CampaignError(f"The model must be one of {', '.join(CHECK_MODELS)}.")
    rows, n = check_rows(data, filters)
    k = min(CHECK_K, n["papers"])
    secs = int(round(k * CHECK_FIT_S.get(model, 25) + n["rows"] * PREDICT_S.get(model, 0.01) + 5))
    problem = ""
    if n["rows"] == 0:
        problem = "The selection holds no training row of ExCorr 2.0."
    elif n["rows"] > CHECK_MAX_ROWS:
        problem = f"The selection holds {n['rows']:,} training rows; the check takes at most {CHECK_MAX_ROWS:,}. Narrow the filter."
    elif n["papers"] < 2:
        problem = "The check needs at least two papers: the rows are held out by paper."
    return {**n, "folds": k, "expected_seconds": secs, "model": model, "problem": problem}


class _CheckGP:
    def __init__(self, frame):
        from .modeling import models
        self.m = models.make("gp").fit(frame, frame["y"])

    def predict(self, X):
        mean, latent, noise = self.m.predict_parts(X)
        sd = np.sqrt(latent ** 2 + noise ** 2)
        return mean, mean - self.m.z * sd, mean + self.m.z * sd, latent


class _CheckCompact:
    def __init__(self, frame):
        from .modeling import models
        self.m = models.make("compact").fit(frame, frame["y"])

    def predict(self, X):
        mean, lo, hi = self.m.predict(X)
        return mean, lo, hi, self.m.member_sd(X)


CHECK_MODELS = {"gp": _CheckGP, "compact": _CheckCompact}


def _spearman(a, b) -> float:
    from scipy.stats import spearmanr
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b)[0])


def run_check(data: Data, filters: dict, model: str = "gp", k: int = CHECK_K, B: int = CHECK_B, seed: int = 0,
              progress=None, store: bool = True) -> dict:
    """The uncertainty check (see the module docstring): rows, papers, coverage of the 90 % interval, mean absolute
    error by quintile of the uncertainty, the rank correlation of uncertainty and absolute error with a bootstrap
    interval over papers, two sentences. Stored in checks/<id>.json with its settings."""
    from .modeling import evaluate
    prog = progress or (lambda f, t: None)
    est = check_estimate(data, filters, model)
    if est["problem"]:
        raise CampaignError(est["problem"])
    t0 = time.perf_counter()
    d = data.d
    rows, n = check_rows(data, filters)
    k = min(int(k), n["papers"])
    folds = evaluate.make_folds(d, rows=rows, scheme="kfold", k=k, seed=seed)
    y = d["y"].to_numpy(float)
    mean, lo, hi, unc = (np.full(len(d), np.nan) for _ in range(4))
    from .modeling import features as feat
    skey = feat.structure_key(d).astype(str).to_numpy()
    seen_in_training = np.zeros(len(d), bool)            # the structure is in the fold's training rows (other papers)
    todo = sorted(set(folds[rows]))
    for i, j in enumerate(todo):
        prog(i / len(todo) * 0.9, f"fold {i + 1} of {len(todo)}: fitting on the other rows")
        te = rows & (folds == j)
        tr = folds != j
        seen_in_training[te] = np.isin(skey[te], np.unique(skey[tr]))
        m = CHECK_MODELS[model](d[tr].reset_index(drop=True))
        prog((i + 0.7) / len(todo) * 0.9, f"fold {i + 1} of {len(todo)}: predicting {int(te.sum()):,} rows")
        mean[te], lo[te], hi[te], unc[te] = m.predict(d[te].reset_index(drop=True))
    prog(0.92, "scores")
    sel = rows & np.isfinite(mean) & np.isfinite(unc)
    yy, mm, uu = y[sel], mean[sel], unc[sel]
    err = np.abs(yy - mm)
    cover = float(np.mean((yy >= lo[sel]) & (yy <= hi[sel])))
    rk = pd.Series(uu).rank(method="first").to_numpy()
    qn = np.minimum((rk - 1) * 5 // len(uu), 4).astype(int)
    quint = []
    for qi in range(5):
        m = qn == qi
        quint.append({"quintile": qi + 1, "rows": int(m.sum()), "unc_lo": float(uu[m].min()) if m.any() else None,
                      "unc_hi": float(uu[m].max()) if m.any() else None,
                      "unc_mean": float(uu[m].mean()) if m.any() else None,
                      "mae": float(err[m].mean()) if m.any() else None})
    rho = _spearman(uu, err)
    papers = d["paper_group"].astype(str).to_numpy()[sel]
    names, inv = np.unique(papers, return_inverse=True)
    groups = [np.flatnonzero(inv == g) for g in range(len(names))]
    rng = np.random.default_rng(seed)
    boots = []
    for b in range(B if len(groups) >= CHECK_MIN_PAPERS_CI else 0):
        if b % 100 == 0:
            prog(0.92 + 0.07 * b / B, "bootstrap over papers")
        pick = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        r = _spearman(uu[pick], err[pick])
        if np.isfinite(r):
            boots.append(r)
    lo_r, hi_r = (float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))) if len(boots) >= 20 else (None, None)
    res = {"format": FORMAT, "id": _new_id(), "created_at": _now(),
           "settings": {"filters": filters, "model": model, "k": k, "seed": seed, "B": B,
                        "training": "ExCorr 2.0 alone (training rows outside the held-out fold; your samples are not "
                                    "used)"},
           "rows": int(sel.sum()), "papers": int(len(names)), "folds": len(todo), "coverage90": cover,
           "mae": float(err.mean()), "quintiles": quint,
           "spearman": {"rho": rho, "lo": lo_r, "hi": hi_r, "draws": len(boots),
                        "no_interval": "" if lo_r is not None else
                        (f"no interval: {len(names)} papers are too few for a bootstrap over papers (at least "
                         f"{CHECK_MIN_PAPERS_CI})" if len(names) < CHECK_MIN_PAPERS_CI else
                         "no interval: too few usable resamples")},
           "structure_in_training": int(seen_in_training[sel].sum()),
           "uncertainty": "latent SD of the Gaussian process" if model == "gp" else "SD over the bootstrap members",
           "seconds": round(time.perf_counter() - t0, 1)}
    res["sentences"] = check_sentences(res)
    if store:
        p = checks_dir() / f"{res['id']}.json"
        _atomic(p, lambda t: t.write_text(json.dumps(clean(res), indent=1, ensure_ascii=False), encoding="utf-8"))
    prog(1.0, "done")
    return clean(res)


def check_sentences(res: dict) -> list[str]:
    s = res["spearman"]
    rho, lo, hi = s["rho"], s["lo"], s["hi"]
    q = res["quintiles"]
    if rho is None or not np.isfinite(rho if rho is not None else np.nan):
        first = ("The rank correlation of uncertainty and error could not be estimated on these rows (too few rows or "
                 "no spread).")
    elif lo is None:
        first = (f"On these rows the rank correlation of uncertainty and absolute error was {rho:.2f}; with "
                 f"{res.get('papers')} papers no interval over papers is given, so this check cannot tell whether the "
                 "uncertainty orders the errors in general.")
    elif lo > 0:
        first = (f"On these rows, a larger predicted uncertainty went with larger errors (rank correlation {rho:.2f}, "
                 f"95 % interval {lo:.2f} to {hi:.2f}): exploration by uncertainty points to compounds the model knows "
                 "less about here.")
    elif hi < 0:
        first = (f"On these rows, a larger predicted uncertainty went with smaller errors (rank correlation {rho:.2f}, "
                 f"95 % interval {lo:.2f} to {hi:.2f}): the uncertainty is no guide to the error here, and "
                 "exploration by uncertainty is not supported by this check.")
    else:
        first = (f"On these rows, the predicted uncertainty did not order the errors clearly (rank correlation "
                 f"{rho:.2f}, 95 % interval {lo:.2f} to {hi:.2f} includes 0): here exploration by uncertainty is not "
                 "shown to point to the compounds with the larger errors.")
    second = (f"The mean absolute error was {q[0]['mae']:.2f} IP in the fifth of the rows with the smallest "
              f"uncertainty and {q[-1]['mae']:.2f} IP in the fifth with the largest; the 90 % interval held "
              f"{100 * res['coverage90']:.0f} % of the measured values.") if q and q[0]["mae"] is not None and \
        q[-1]["mae"] is not None else ""
    third = ""
    if res.get("structure_in_training") is not None and res.get("rows"):
        third = (f"{res['structure_in_training']:,} of the {res['rows']:,} held-out rows had their structure in the "
                 "training rows from other papers, so the check is easier than for compounds never measured.")
    return [x for x in (first, second, third) if x]


def list_checks() -> list[dict]:
    out = []
    d = checks_dir()
    for p in sorted(d.glob("*.json"), reverse=True) if d.is_dir() else []:
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            out.append({"id": p.stem, "error": "cannot be read"})
            continue
        out.append({k: obj.get(k) for k in ("id", "created_at", "settings", "rows", "papers", "coverage90",
                                            "spearman", "seconds")})
    return out


def get_check(check_id: str) -> dict:
    if not ID_RE.match(str(check_id)):
        raise KeyError(check_id)
    p = checks_dir() / f"{check_id}.json"
    if not p.is_file():
        raise KeyError(check_id)
    return json.loads(p.read_text(encoding="utf-8"))


# =============================================================================================== jobs
class Job:
    def __init__(self, kind: str, campaign: str | None, expected: int | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.kind, self.campaign, self.expected = kind, campaign, expected
        self.state, self.progress, self.text = "running", 0.0, "starting"
        self.started, self.ended = time.monotonic(), None
        self.error = self.result = None
        self.cancel = threading.Event()
        self.thread = None

    def info(self) -> dict:
        now = self.ended or time.monotonic()
        return clean({"id": self.id, "kind": self.kind, "campaign": self.campaign, "state": self.state,
                      "progress": round(self.progress, 3), "text": self.text, "seconds": round(now - self.started, 1),
                      "expected_seconds": self.expected, "error": self.error, "result": self.result})


_JOBS: OrderedDict = OrderedDict()
_JOB_LOCK = threading.Lock()


def start_job(kind: str, fn, campaign: str | None = None, expected: int | None = None) -> dict:
    """Run fn(progress) in a background thread (one job at a time). progress(fraction, text) raises Cancelled after
    cancel_job(). The job's result is what fn returns; a failure is the job's error (nothing else changes)."""
    with _JOB_LOCK:
        busy = [j for j in _JOBS.values() if j.state == "running"]
        if busy:
            raise Busy(f"Another job runs ({busy[0].kind}"
                       f"{' of another campaign' if busy[0].campaign and busy[0].campaign != campaign else ''}); "
                       "wait for it or cancel it.")
        job = Job(kind, campaign, expected)
        _JOBS[job.id] = job
        while len(_JOBS) > 20:
            _JOBS.popitem(last=False)

    def progress(frac, text):
        if job.cancel.is_set():
            raise Cancelled()
        job.progress = max(job.progress, min(float(frac), 1.0))
        job.text = text

    def run():
        try:
            job.result = fn(progress)
            job.state = "done"
            job.progress, job.text = 1.0, "done"
        except Cancelled:
            job.state, job.text = "cancelled", "cancelled: nothing was stored"
        except KeyError:
            job.state = "failed"
            job.error = ("The campaign was deleted or moved while the job ran: nothing was stored." if campaign else
                         "Something the job needed is gone: nothing was stored.")
        except Exception as e:                                  # noqa: BLE001 - shown on the page
            job.state = "failed"
            job.error = str(e) if isinstance(e, CampaignError) else f"{type(e).__name__}: {e}"
        finally:
            job.ended = time.monotonic()
    job.thread = threading.Thread(target=run, name=f"excorr-campaign-{kind}", daemon=True)
    job.thread.start()
    return job.info()


def job_info(jid: str) -> dict:
    j = _JOBS.get(jid)
    if j is None:
        raise KeyError(jid)
    return j.info()


def jobs(campaign: str | None = None) -> list[dict]:
    return [j.info() for j in _JOBS.values() if campaign is None or j.campaign == campaign]


def cancel_job(jid: str) -> dict:
    j = _JOBS.get(jid)
    if j is None:
        raise KeyError(jid)
    j.cancel.set()
    return j.info()


def start_rank(cid: str, data: Data, by: str | None = None) -> dict:
    c = _read(cid)
    if not (c.get("pool") or {}).get("size"):
        raise CampaignError("The pool is empty: build it first.")
    if not target_item(c):
        raise CampaignError("Give the target conditions first.")

    def fn(progress):
        r = rank(cid, data, progress, by=by)
        return {"round": r["round"], "message": r["message"], "seconds": r["seconds"]}
    return start_job("rank", fn, cid, expected_seconds(c))


def start_check(data: Data, filters: dict, model: str = "gp") -> dict:
    est = check_estimate(data, filters, model)
    if est["problem"]:
        raise CampaignError(est["problem"])

    def fn(progress):
        r = run_check(data, filters, model, progress=progress)
        return {"check": r["id"], "message": f"Uncertainty check on {r['rows']:,} rows of {r['papers']} papers done."}
    return start_job("check", fn, None, est["expected_seconds"])


# =============================================================================================== the map
MAP_PLACE = 250                # new placements per map call (about 20 ms each on ExCorr 2.0): a call stays short


def map_layers(cid: str, layout, placed: pd.DataFrame | None = None, which: str = "umap", limit: int = MAP_PLACE,
               have: str | None = None) -> dict:
    """The map of a campaign: positions (space.Layout of the build: its own coordinates, else the build's placements
    `placed`, else map.parquet, where structures placed here with Layout.place are kept; at most `limit` new
    placements per call, `pending` says how many are left) of the release structures (background) and of the
    campaign's layers: tested (a measured result), batch (every open proposal, of any round), pool (candidates not yet
    proposed or measured). Each point carries its layers; drawn_in() gives the layer it is drawn in for the visible
    layers. The background and the pool points change only with the pool or the layout: they are sent when `have` is
    not their version (static_version), else left out (static false; `used` lists the keys no longer in the pool, and
    `placed_now` the positions of pool points placed in this call)."""
    c = _read(cid)
    pool = read_pool(cid)
    xc, yc = f"{which}_x", f"{which}_y"
    frame = layout.frame
    bg = frame[[xc, yc]].dropna()
    if placed is not None and len(placed) and xc in placed.columns:
        bg = pd.concat([bg, placed[[xc, yc]].dropna()])
    bg = bg[~bg.index.duplicated()]
    bg_keys = set(bg.index.astype(str))
    tested = {r["key"]: r for r in c["results"] if is_measured(r)}
    batch = {p["key"]: p for p in c["proposals"] if p.get("state") == "open"}
    used = set(tested) | {p["key"] for p in c["proposals"]} | {r["key"] for r in c["results"]}
    pool_all = pool["key"].astype(str).tolist()
    pool_set = set(pool_all) - used
    smiles = dict(zip(pool_all, pool["smiles"].astype(str)))
    for r in c["results"]:
        smiles.setdefault(r["key"], r["smiles"])
    for p in c["proposals"]:
        smiles.setdefault(p["key"], p["smiles"])
    camp = list(dict.fromkeys(list(batch) + list(tested)))
    pos, pending, now = _positions(cid, list(dict.fromkeys(camp + pool_all)), smiles, layout, placed, limit)
    version = hashlib.sha256(json.dumps([str(layout.meta.get("build")), which, (c.get("pool") or {}).get("built_at"),
                                         len(pool_all), len(bg)], default=str).encode()).hexdigest()[:16]
    static = have != version
    names = dict(zip(pool_all, pool["name"].astype(str)))
    px, py = pos[xc].to_dict(), pos[yc].to_dict()

    def xy(k):
        x, y = px.get(k), py.get(k)
        return (None, None) if x is None or y is None or not np.isfinite(x) or not np.isfinite(y) else \
            (round(float(x), 4), round(float(y), 4))
    pts = []
    for k in camp:
        layers = [L for L, member in (("batch", k in batch), ("tested", k in tested), ("pool", k in pool_set),
                                      ("excorr", k in bg_keys)) if member]
        x, y = xy(k)
        rec = {"key": k, "layers": layers, "x": x, "y": y, "smiles": smiles.get(k, ""),
               "name": names.get(k) or (tested[k].get("name") if k in tested else batch[k].get("name")) or ""}
        if k in tested:
            r = tested[k]
            rec.update(IP=r["IP"], IE=r["IE"], round=r.get("round"), result=r["id"])
        if k in batch:
            p = batch[k]
            rec.update(predicted_IP=p.get("predicted_IP"), predicted_sd=p.get("predicted_sd"), rank=p.get("rank"),
                       proposal=p["id"], round=p["round"])
        pts.append(rec)
    if static:
        for k in pool_all:
            if k in used:
                continue
            x, y = xy(k)
            pts.append({"key": k, "layers": ["pool", "excorr"] if k in bg_keys else ["pool"], "x": x, "y": y,
                        "smiles": smiles.get(k, ""), "name": names.get(k, "")})
    counts = {"tested": len(tested), "batch": len(batch), "pool": len(pool_set), "excorr": len(bg)}
    out = {"layout": which, "static_version": version, "static": static, "points": pts, "counts": counts,
           "pending": pending, "used": sorted(used), "unplaced": sum(1 for p in pts if p["x"] is None),
           "bounds": layout.bounds(placed).get(which), "settings": c["settings"]["map"]}
    if not static:
        out["placed_now"] = [{"key": k, "x": xy(k)[0], "y": xy(k)[1]} for k in now if k in pool_set]
    if static:
        out["background"] = {"keys": list(bg.index.astype(str)), "x": [round(float(v), 4) for v in bg[xc]],
                             "y": [round(float(v), 4) for v in bg[yc]]}
    return clean(out)


ORDER = ("batch", "tested", "pool", "excorr")


def drawn_in(layers: list[str], visible: dict) -> str | None:
    """The layer a point is drawn in: the topmost visible one of its layers (batch > tested > pool > excorr)."""
    for L in ORDER:
        if L in layers and visible.get(L, False):
            return L
    return None


def _positions(cid, keys, smiles, layout, placed, limit) -> tuple[pd.DataFrame, int, list]:
    """(positions, pending, placed now): a frame indexed by key with umap_x, umap_y, pca_x, pca_y (NaN where none): from the
    layout's own coordinates, where one is missing from the build's placements (placed), else from map.parquet; keys
    found in none of them are placed now (at most limit) and kept; pending: how many are left for later calls."""
    cols = ["umap_x", "umap_y", "pca_x", "pca_y"]
    frame = layout.frame
    p = folder(cid) / "map.parquet"
    kept = pd.DataFrame(columns=["key", "build"] + cols)
    if p.is_file():
        try:
            kept = pd.read_parquet(p)
        except Exception:                                  # noqa: BLE001 - computed again
            kept = kept.iloc[0:0]
    build = str(layout.meta.get("build"))
    kept = kept[kept["build"].astype(str) == build]
    idx = pd.Index(list(dict.fromkeys(keys)), dtype=object)

    def part(f):
        if f is None or not len(f):
            return pd.DataFrame(np.nan, index=idx, columns=cols)
        f = f[~f.index.duplicated()]
        return f.reindex(idx)[[c for c in cols]].astype(float)
    pos = part(frame[[c for c in cols if c in frame.columns]] if all(c in frame.columns for c in cols) else None)
    if placed is not None and len(placed) and all(c in placed.columns for c in cols):
        pos = pos.fillna(part(placed[cols]))
    kp = kept.set_index("key")[cols] if len(kept) else None
    pos = pos.fillna(part(kp))
    known = idx.isin(frame.index) | (idx.isin(placed.index) if placed is not None and len(placed) else False) | \
        (idx.isin(kp.index) if kp is not None else False)
    todo = [k for k, kn in zip(idx, known) if not kn]
    now, later = todo[:limit], todo[limit:]
    if now:
        res = layout.place([smiles.get(k, "") for k in now])
        new = []
        for k, r in zip(now, res):
            u, pc = r.get("umap"), r.get("pca")
            row = {"key": k, "build": build, "umap_x": u[0] if u else np.nan, "umap_y": u[1] if u else np.nan,
                   "pca_x": pc[0] if pc else np.nan, "pca_y": pc[1] if pc else np.nan}
            new.append(row)
        nf = pd.DataFrame(new).set_index("key")[cols].astype(float)
        pos = pos.fillna(nf.reindex(pos.index))
        allp = pd.concat([kept, pd.DataFrame(new)], ignore_index=True) if len(kept) else pd.DataFrame(new)
        allp = allp.astype({"key": str, "build": str, "umap_x": float, "umap_y": float, "pca_x": float, "pca_y": float})
        _atomic(p, lambda t: allp.to_parquet(t, index=False), make=False)
    return pos, len(later), now
