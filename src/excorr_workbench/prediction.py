"""Predictions for new compounds in the app: the models of modeling/ fitted on every row of the loaded build, and for
each query the uncertainty metrics of modeling/uncertainty.py (chemical distance, distance in the conditions, spread
of the near compounds, model-based uncertainties, the cross-validated error at that distance, a domain verdict).

One Service per data build, kept by the app. Preparing it takes a while the first time, in a background thread whose
progress the page shows:
    rows          the paper's training rows of the build (a few seconds)
    reference     what the metrics compare a query with (a few seconds)
    models        each chosen model fitted on every row, or read from the cache folder (predict.get; FIT_SECONDS)
    calibration   the expected error by distance: one 5-fold cross-validation by paper group of the compact model
                  (about 3 minutes), stored in the cache folder per build
Later starts read models and calibration from the cache. No row and no value is left out (no value filter).

With the user's own samples (page Your data; setting "use my samples", training.py) the models are fitted on ExCorr 2.0
plus those samples, each weighted own_factor times a row of ExCorr 2.0, and stored under the training set's id; a
change of the samples or the settings refits in the background while the ready models keep answering (Service). The
calibration stays the one of ExCorr 2.0 alone. Without own samples everything is as before (training.set_id).
"""
import csv
import json
import math
import pathlib
import threading
import time
import types

import numpy as np
import pandas as pd

from . import config, training
from .data import Dataset

MODELS = ["compact", "lgbm_fp", "rf", "knn", "gp"]
DEFAULT_MODELS = ["compact", "knn", "gp"]
LABELS = {
    "compact": "compact LightGBM (the paper's model)",
    "lgbm_fp": "LightGBM on Morgan fingerprints",
    "rf": "random forest",
    "knn": "measured analogues (k nearest neighbours)",
    "gp": "Gaussian process (Tanimoto kernel)",
}
NOT_STORED = {"rf"}            # 139 MB on disk: fitted at every start instead (about 25 s)
CALIBRATION_MODEL = "compact"
MAX_QUERIES = 500
UNREADABLE = "unreadable"      # the store signature after the store could not be read (Service._check)
STORE_RETRY_S = 2              # a store still unreadable is tried again at most this often (seconds)
# columns a table may have (case and blanks ignored) -> the field of predict.build_queries
TABLE_FIELDS = {
    "smiles": "smiles", "isomeric_smiles": "smiles", "structure": "smiles",
    "metal": "metal", "base_metal": "metal", "basematerial": "metal",
    "alloy": "alloy", "material": "material",
    "composition": "material_composition", "material_composition": "material_composition",
    "composition_wt%": "material_composition", "composition,_wt%": "material_composition",
    "medium": "medium", "aggressivecomponent": "medium", "electrolyte": "medium",
    "medium_family": "medium_family", "medium_conc_m": "medium_conc_M", "medium_m": "medium_conc_M",   # as exported
    "conc": "conc", "concentration": "conc", "conc_value": "conc", "conc_unit": "conc_unit", "unit": "conc_unit",
    "conc_mm": "conc_mM",
    "temperature_c": "temperature_C", "temperature": "temperature_C", "t_c": "temperature_C",
    "temperatue_celsius": "temperature_C",
    "duration_h": "duration_h", "time_h": "duration_h", "immersion_h": "duration_h", "time": "duration_h",
    "ph": "pH", "method": "method", "name": "name", "id": "name", "label": "name",
}


CALIBRATION_FORMAT = 1


def _code_key() -> str:
    """Short hash of what a stored calibration depends on besides the data: its own format and the calibrated model
    (feature version, interval). Library versions do not count: the table holds cross-validated errors by distance,
    which a newer LightGBM does not change in substance, and a shipped calibration (bundle.py) must fit any install."""
    import hashlib

    from .modeling import models
    m = models.make(CALIBRATION_MODEL)
    parts = [CALIBRATION_FORMAT, CALIBRATION_MODEL, m.feature_version, getattr(m, "interval", "")]
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8]


def calibration_file(build: str, cache) -> pathlib.Path:
    """Where the calibration of a data build is stored (also inside a bundle, relative to the cache folder)."""
    return pathlib.Path(cache) / "calibration" / f"{build}__{CALIBRATION_MODEL}__kfold5__{_code_key()}.json"


def clean(obj):
    """JSON-safe copy: NaN and infinities become None, numpy values plain Python."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


class Service:
    """The models, the reference and the calibration of one data build, prepared in the background.

    The models are fitted on a training set (training.py): ExCorr 2.0 alone, or with the user's own samples, as the
    settings say (spec None) or as a fixed spec says (e.g. training.RELEASE for the bundle). The ready set (active)
    answers every prediction; when the store of own samples or the settings change (training_changed(), or seen by
    status() and predict() from the store file and config.json), the set of the new spec is prepared in the
    background (pending) and replaces the ready one when its reference and every model the ready one has are done,
    so predictions never fail meanwhile; when that refit fails, the ready set stays and the status says why
    (training.error; asking again retries). A newer change while one is prepared ends that one at the next step (a
    fit already running is finished) and goes on with the newest spec; one thread at a time. The calibration is that
    of ExCorr 2.0 alone."""

    # ------------------------------------------------------------------ the state of the preparation
    # State (changed under self._lock or by the one thread that owns the preparation, see (iv)):
    #   active     the ready training set: answers every prediction with its ref and models; None until the first
    #              set exists. The first set is prepared in place; later it is only replaced as a whole (iii).
    #   pending    the set being prepared to replace active (another id), or None
    #   _target    the set of the newest spec the thread has seen, made at change count _target_gen (_gen counts the
    #              changes of the spec or the store: training_changed)
    #   _failed    {"set", "gen", "step", "error"}: the refit to that set at that change count failed (or the store
    #              could not be read, set None); cleared by the next start (a retry)
    #   _owner     the token of the thread that owns the preparation, or None; _running is `_owner is not None`
    #   steps      key -> record; the records "reference" and "model:<name>" carry the id of their set ("set")
    # Invariants:
    #   (i)   a step record counts only for its own set: "done" or "failed" of another set's record is never read for
    #         this one, and records of other sets are dropped when the thread turns to a set (_own_steps)
    #   (ii)  every turn of the loop runs a step, changes the state (target, pending, active, _failed) or ends; a turn
    #         that does none of these raises (shown as the failed step "preparation") and ends the thread; inside a
    #         set, a model step that leaves neither a model nor a failure is marked failed
    #   (iii) pending replaces active only when its reference is built and every model active has and every model
    #         asked for since is fitted for it (a model active lacks too may fail without blocking: nothing is lost).
    #         If the reference or a model active has fails, active stays, pending is dropped, _failed says where and
    #         why, and the set is not tried again before the next change or a retry (prepare(), or POST
    #         /api/predict/training with no change)
    #   (iv)  one preparing thread: _start makes a new token and sets _owner to it; only the thread holding that token
    #         clears it (_finish, _run); a thread whose token is no longer _owner (close()) stops at its next step
    #   (v)   pending is set only while a thread owns the preparation (cleared when it ends); preparing_id is
    #         pending's id; stale (the ready set is not the newest spec's) without preparing means _failed is set;
    #         no ready set (predict refuses) without preparing means the status carries an error. The first set is
    #         prepared in place; if it is an own set and its reference or a wanted model fails, ExCorr 2.0 alone is
    #         prepared in its place (_failed with "fallback"), so predictions work. Every change of active, pending,
    #         _target, _failed, _gen and _owner happens under the lock, and status() reads them in one snapshot.

    def __init__(self, ds: Dataset, cache=None, spec=None):
        self.ds, self.build = ds, ds.sha256[:12]
        self.cache = pathlib.Path(cache) if cache else config.cache_dir()
        self.d = self.cal = None
        self.active = None             # the ready training set (training.TrainingSet with ref and models)
        self.pending = None            # the training set being prepared to replace it
        self.spec = None if spec is None else training.spec(spec)
        self.steps: dict = {}          # step -> {"state", "label", "expected_s", "started", "seconds", "error", "set"}
        self._lock = threading.Lock()
        self._thread = None
        self._owner = None             # token of the thread that owns the preparation (iv)
        self._tokens = 0
        self._closed = False           # replaced by the service of another data file: never starts again
        self._failed = None            # the last refit that failed (iii)
        self._work = 0                 # counts steps run and changes of the state: the guard of (ii)
        self._wanted: list = []
        self._files: dict = {}         # (model, set id) -> its stored files
        self._gen = 0                  # counts changes of the spec or the store
        self._target = None            # training set of the newest spec seen by the thread
        self._target_gen = -1
        self._building = None          # the set the steps of the thread fill
        self._first = True             # active is the first set, prepared in place, not yet complete (v)
        self._unreadable_at = None     # when the store was last found unreadable (its signature is then UNREADABLE)
        self._sig = self._signature()
        self._store_count = (None, 0)  # (signature, samples in the store)

    @property
    def _running(self) -> bool:
        """A thread owns the preparation (it runs, or is about to)."""
        return self._owner is not None

    def close(self) -> None:
        """This service is replaced (another data file): its thread stops at its next step (a fit already running
        is finished, into this service only) and no new one starts."""
        with self._lock:
            self._closed = True
            self._owner = None
            self._gen += 1
            self.pending = None

    # ------------------------------------------------------------------ the ready training set
    @property
    def ref(self):
        return self.active.ref if self.active is not None else None

    @property
    def models(self) -> dict:
        return self.active.models if self.active is not None else {}

    def current_spec(self) -> dict:
        return dict(self.spec) if self.spec is not None else training.settings()

    def _signature(self):
        return (tuple(sorted(self.current_spec().items())), training.store_signature())

    def _check(self):
        """A change of the settings or of the store file since the last look starts a refit (if anything was
        prepared before). A store found unreadable has the signature UNREADABLE: once readable again (or at least
        every STORE_RETRY_S seconds while it is not) the next look starts the refit by itself."""
        sig = self._signature()
        if sig != self._sig:
            if self._sig[1] == UNREADABLE and sig[0] == self._sig[0] and self._unreadable_at is not None and \
                    time.monotonic() - self._unreadable_at < STORE_RETRY_S:
                return
            self._sig = sig
            self.training_changed()

    def training_changed(self) -> None:
        """The spec or the store of own samples changed: prepare the newest training set in the background (once
        anything was prepared; otherwise prepare() will)."""
        with self._lock:
            self._gen += 1
            self._sig = self._signature()
            if self._wanted and self.d is not None and self._owner is None and not self._closed:
                self._start()

    def _start(self):                   # under the lock and only when no thread owns the preparation (iv)
        self._tokens += 1
        tok = self._owner = self._tokens
        if self._failed is not None and self._failed["set"] is None:
            self._target_gen = -1       # the store could not be read: read it again
        self._failed = None             # a new start retries a refit that failed (iii)
        for k in [k for k, s in self.steps.items() if s["state"] == "failed"]:
            del self.steps[k]           # every failed step is tried again (the calibration too)
        self._thread = threading.Thread(target=self._run, args=(tok,), name="excorr-prediction", daemon=True)
        self._thread.start()

    def _own_in_store(self):
        """Samples in the store; None when the store cannot be read now (another program holds the file)."""
        sig = self._sig[1]
        if self._store_count[0] != sig:
            n = 0
            if sig is not None:
                from . import own
                try:
                    n = int(len(own.samples()))
                except OSError:                              # own.StoreUnavailable: asked again at the next poll
                    return None
            self._store_count = (sig, n)
        return self._store_count[1]

    def _snapshot(self):
        """The state of the preparation read in one go under the lock (status() never mixes two moments: (v))."""
        with self._lock:
            act = self.active
            return types.SimpleNamespace(
                active=act, pending=self.pending, target=self._target, target_gen=self._target_gen, gen=self._gen,
                failed=dict(self._failed) if self._failed is not None else None,
                preparing=bool(self._owner is not None or (self._thread is not None and self._thread.is_alive())),
                steps=[(k, dict(v)) for k, v in self.steps.items()],
                models=sorted(act.models) if act is not None and act.ref is not None else [],
                calibrated=self.cal is not None, wanted=list(self._wanted))

    def _stale(self, sn=None) -> bool:
        sn = sn or self._snapshot()
        act, tgt = sn.active, sn.target
        return act is not None and (sn.target_gen != sn.gen or sn.failed is not None or
                                    (tgt is not None and tgt.id != act.id))

    def _refit_seconds(self, sn) -> int:
        """Expected seconds of the refit on a fast PC: the models that will be fitted (not those read from the cache
        or already done for the set being prepared) plus the reference."""
        from .modeling import predict
        act = sn.active
        ts = (sn.pending or sn.target) if sn.target_gen == sn.gen else None   # else: not known yet
        names = list(dict.fromkeys(list(act.models if act is not None else []) + (sn.wanted or DEFAULT_MODELS)))
        est = 10
        for n in names:
            if ts is not None and n in ts.models:
                continue
            est += 1 if ts is not None and self._model_cached(n, ts) else predict.FIT_SECONDS.get(n, 60)
        return est

    def _error_text(self, sn):
        f, act = sn.failed, sn.active
        answering = act is not None and act.ref is not None
        if f is None:
            if sn.preparing or answering or not sn.wanted:
                return None
            bad = [f"{s['label']}: {s['error']}" for _, s in sn.steps if s["state"] == "failed"]   # (v)
            return "No models are ready" + (" (" + "; ".join(bad) + ")" if bad else "") + "; ask again to retry."
        ready = f"the models trained on {act.describe()} keep answering" if answering else "no models are ready"
        if f.get("fallback"):
            return (f"The fit with your samples ({f['label']}) failed at the step \"{f['step']}\": {f['error']}; the "
                    f"models answer with ExCorr 2.0 only" + ("" if answering else " once they are ready") + ".")
        if f["set"] is None:
            return f"{f['error']}; {ready}."
        return f"The refit on {f['label']} failed at the step \"{f['step']}\": {f['error']}; {ready}."

    def training_status(self, sn=None) -> dict:
        """The training sets: the settings, the ready set, the one being prepared, whether the ready one is stale
        (a newer spec or store is not ready yet) and why a refit failed (error; asking again retries)."""
        sn = sn or self._snapshot()
        sp = self.current_spec()
        act, pen = sn.active, sn.pending
        tgt = sn.target if sn.target is not None else act
        return {"use_own": bool(sp["use_own"]), "own_factor": float(sp["own_factor"]),
                "factor_range": [training.FACTOR_MIN, training.FACTOR_MAX], "fixed": self.spec is not None,
                "own_in_store": self._own_in_store(),
                "own_rows_used": act.own_rows if act is not None else None,
                "own_skipped": list(getattr(tgt, "own_skipped", []) or []) if tgt is not None else [],
                "ready_id": act.id if act is not None else None, "ready": act.info() if act is not None else None,
                "preparing_id": pen.id if pen is not None else None,
                "preparing": pen.info() if pen is not None else None,
                "stale": self._stale(sn), "refit_seconds": self._refit_seconds(sn),
                "error": self._error_text(sn), "failed_id": (sn.failed or {}).get("set"),
                "calibration": "ExCorr 2.0 only: the expected error comes from a cross-validation on ExCorr 2.0 "
                               "alone and is not recomputed with your samples"}

    # ------------------------------------------------------------------ state
    def status(self, check: bool = True) -> dict:
        """The state for the page, from one snapshot (_snapshot): ready_models are those of a set that answers.
        check=False (an agent below the level run): a change of the store or the settings is reported (training:
        stale), not acted on."""
        from .modeling import predict
        if check:
            self._check()
        sn = self._snapshot()
        now = time.monotonic()
        steps = []
        rank = {"rows": 0, "training": 1, "reference": 2, "calibration": 4, "preparation": 5}
        for key, st in sorted(sn.steps, key=lambda kv: rank.get(kv[0], 3)):    # stable: models in order
            if st["state"] == "running" and st.get("started"):
                st["seconds"] = round(now - st["started"], 1)
            st.pop("started", None)
            steps.append({"step": key, **st})
        return {"build": self.build, "ready_models": sn.models, "calibrated": sn.calibrated,
                "preparing": sn.preparing, "steps": steps,
                "models": [{"name": m, "label": LABELS[m], "fit_seconds": predict.FIT_SECONDS.get(m),
                            "stored": m not in NOT_STORED, "ready": m in sn.models,
                            "cached": self._model_cached(m, sn.pending or sn.active)} for m in MODELS],
                "default_models": DEFAULT_MODELS, "training": self.training_status(sn)}

    def unavailable(self, names) -> dict:
        """Asked-for models the ready set does not have: name -> why (the error of the step that failed for the
        ready set or for the refit that failed), or None while it is still to be prepared."""
        with self._lock:
            act = self.active
            have = act.models if act is not None and act.ref is not None else {}
            sets = {act.id if act is not None else None, (self._failed or {}).get("set")}
            out = {}
            for n in names:
                if n in have:
                    continue
                rec = self.steps.get(f"model:{n}")
                failed = rec is not None and rec["state"] == "failed" and rec.get("set") in sets
                out[n] = f"its fit failed ({rec['error']})" if failed else None
            return out

    def ready(self, names) -> bool:
        return self.ref is not None and all(n in self.models for n in names)

    def _model_cached(self, name, ts=None) -> bool:
        """Is there a stored model to read for the training set (default: the one being prepared, else the ready
        one, else the release build): the pickle of this install, or for a release build the portable file (shipped
        in the bundle of the build, or written after a fit)?"""
        if name in NOT_STORED:
            return False
        ts = ts or self.pending or self.active
        sid = ts.id if ts is not None else self.build
        if (name, sid) not in self._files:       # the key hashes code and versions: computed once per process
            from .modeling import predict
            folder = self.cache / "models"
            self._files[(name, sid)] = [predict.model_file(name, sid, None, folder)]
            if name in predict.PORTABLE_MODELS and sid == self.build:
                self._files[(name, sid)].append(predict.portable_file(name, sid, None, folder))
        return any(f.exists() for f in self._files[(name, sid)])

    # ------------------------------------------------------------------ preparing
    def prepare(self, names=None) -> dict:
        names = [n for n in (names or DEFAULT_MODELS) if n in MODELS]
        self._check()
        with self._lock:
            self._wanted = list(dict.fromkeys(self._wanted + names))
            if self._owner is None and not self._closed:
                for k in [k for k, s in self.steps.items() if s["state"] == "failed"]:
                    del self.steps[k]                           # asking again retries what failed
                now = types.SimpleNamespace(active=self.active, target=self._target, target_gen=self._target_gen,
                                            gen=self._gen, failed=self._failed)
                if self._stale(now) or not (self.ready(self._wanted) and self.cal is not None):
                    self._start()
        return self.status()

    def _step(self, key, label, expected, fn, ts=None):
        """Run one step and keep its record; ts: the training set the step belongs to (i)."""
        sid = ts.id if ts is not None else None
        rec = self.steps.get(key)
        if sid is None and rec is not None and rec["state"] == "done":
            return True
        self.steps[key] = {"state": "running", "label": label, "expected_s": expected, "started": time.monotonic(),
                           "seconds": None, "error": None, "set": sid}
        self._work += 1
        t0 = time.monotonic()
        try:
            fn()
        except (Exception, SystemExit) as e:                     # shown on the page; the other steps go on
            self.steps[key].update(state="failed", error=f"{type(e).__name__}: {e}",
                                   seconds=round(time.monotonic() - t0, 1))
            return False
        self.steps[key].update(state="done", seconds=round(time.monotonic() - t0, 1))
        return True

    def _failed_here(self, key, ts) -> bool:
        """The step `key` failed for training set ts (a record of another set does not count: (i))."""
        rec = self.steps.get(key)
        return rec is not None and rec["state"] == "failed" and rec.get("set") == ts.id

    def _own_steps(self, ts) -> None:
        """Drop the records "reference" and "model:*" of other sets than ts (and of the refit that failed, which the
        page still shows): (i)."""
        keep = {ts.id} | ({self._failed["set"]} if self._failed is not None else set())
        for k in [k for k, s in list(self.steps.items())
                  if (k == "reference" or k.startswith("model:")) and s.get("set") not in keep]:
            self.steps.pop(k, None)

    def _run(self, tok):
        try:
            self._loop(tok)
        except Exception as e:                               # noqa: BLE001 - the guard of (ii), or a bug
            err = f"{type(e).__name__}: {e}"
            with self._lock:
                self.steps["preparation"] = {"state": "failed", "label": "preparation of the models",
                                             "expected_s": 1, "started": None, "seconds": None, "error": err,
                                             "set": None}
                if self._owner == tok:
                    pen = self.pending
                    self._failed = {"set": pen.id if pen is not None else None, "gen": self._gen,
                                    "label": pen.describe() if pen is not None else "",
                                    "step": "preparation of the models",
                                    "error": err if pen is not None else f"The preparation stopped ({err})"}
        finally:
            with self._lock:
                if self._owner == tok:                       # only the owner clears its flag (iv)
                    self._owner = None
                    self.pending = None                      # (v)

    def _finish(self, tok) -> bool:
        """True when the thread may end: no change came in since the target was made (checked under the lock, so
        that a change is never lost between this check and the end of the thread)."""
        with self._lock:
            if self._owner != tok:
                return True
            if self._gen != self._target_gen:
                return False
            self._owner = None
            self.pending = None
            return True

    def _new_target(self, gen) -> None:
        """The training set of the newest spec as _target. A store that cannot be read is an error (_failed, with
        the ready set kept), never a set without samples; only the very first set is then ExCorr 2.0 alone."""
        prev = [t for t in (self.pending, self._target) if t is not None]
        try:
            tgt = training.build(self.d, self.current_spec())
            if self.steps.get("training", {}).get("state") == "failed":
                del self.steps["training"]
        except Exception as e:                               # noqa: BLE001 - e.g. a store another program holds
            from . import own
            if isinstance(e, own.StoreUnavailable):
                text = "Your samples cannot be read at the moment (file open in another program?)"
            else:
                text = f"The training set with your samples cannot be built ({type(e).__name__}: {e})"
            tgt = self.active if self.active is not None else training.build(self.d, training.RELEASE)
            with self._lock:
                self.steps["training"] = {"state": "failed", "label": "training set with your samples",
                                          "expected_s": 1, "started": None, "seconds": None, "error": text,
                                          "set": None}
                self._failed = {"set": None, "gen": gen, "label": "", "step": "training set", "error": text}
                self._target, self._target_gen = tgt, gen
                if isinstance(e, own.StoreUnavailable):      # seen again by _check once the store reads
                    self._sig = (self._sig[0], UNREADABLE)
                    self._unreadable_at = time.monotonic()
            self._work += 1
            return
        for p in prev:                                       # what was done for the same set is kept
            if p is not tgt and p.id == tgt.id and p is not self.active:
                tgt.models.update(p.models)
        with self._lock:
            self._target, self._target_gen = tgt, gen
        self._work += 1

    def _loop(self, tok):
        if not self._step("rows", "training rows of the build", 5, self._load_rows):
            return
        last = None
        while True:
            if self._owner != tok:
                return                                       # closed: the service was replaced (iv)
            mark = (self._work, self._gen)                   # (ii): every turn does work, changes state or ends
            if mark == last:
                raise RuntimeError("the preparation made no progress; ask again to retry")
            last = mark
            gen = self._gen
            if self._target is None or self._target_gen != gen:
                self._new_target(gen)
            tgt = self._target
            if self.active is None:                          # the first set: prepared in place, as always
                with self._lock:
                    self.active = tgt
                self._work += 1
            if tgt.id != self.active.id:
                f = self._failed
                if f is None or f["set"] != tgt.id or f["gen"] != gen:
                    if self._refit(tgt, gen, tok) != "failed":
                        continue                             # a newer change, or swapped: look again
            else:
                if self.pending is not None:                 # back to the ready set's spec
                    with self._lock:
                        self.pending = None
                    self._work += 1
                if tgt is not self.active:                   # same id (e.g. a store change that does not count)
                    tgt.ref, tgt.models = self.active.ref, self.active.models
                    with self._lock:
                        self.active = tgt
                    self._work += 1
            # the ready set: models asked for later (also during the calibration), then the calibration
            self._own_steps(self.active)
            if self._prepare_set(self.active, gen, tok, strict=False) == "changed":
                continue
            if self._first and self._fall_back(gen):
                continue                                     # the first own set failed: ExCorr 2.0 alone next
            if self.cal is None and self.steps.get("calibration", {}).get("state") != "failed":
                self._step("calibration", "expected error by distance (5-fold cross-validation by paper, once per "
                           "build)", 200 if not self._calibration_file().exists() else 1, self._calibrate)
                continue
            if self._finish(tok):
                return

    def _fall_back(self, gen) -> bool:
        """The first set, prepared in place, is complete (False; it answers) or is an own set whose reference or
        a wanted model failed: then ExCorr 2.0 alone becomes the set prepared in place, and _failed says why (True)."""
        act = self.active
        bad = "reference" if act.ref is None else next(
            (f"model:{n}" for n in self._wanted if n not in act.models and self._failed_here(f"model:{n}", act)), None)
        if bad is None or act.weights is None:
            if act.ref is not None:
                self._first = False                          # a release set keeps its failed steps, as always
            return False
        rec = self.steps.get(bad) or {}
        release = training.build(self.d, training.RELEASE)
        with self._lock:
            self._failed = {"set": act.id, "gen": gen, "label": act.describe(), "step": rec.get("label", bad),
                            "error": rec.get("error") or "not done", "fallback": True}
            self.active = release
        self._work += 1
        return True

    def _refit(self, tgt, gen, tok) -> str:
        """Prepare tgt to replace the ready set: "changed" (a newer change came in), "swapped" or "failed" (iii)."""
        if self.pending is not tgt:
            with self._lock:
                self.pending = tgt
            self._work += 1
        self._own_steps(tgt)
        if self._prepare_set(tgt, gen, tok, strict=True) == "changed":
            return "changed"
        act = self.active
        missing = [n for n in act.models if n not in tgt.models]
        if tgt.ref is None or missing:
            key = "reference" if tgt.ref is None else f"model:{missing[0]}"
            rec = self.steps.get(key) or {}
            with self._lock:
                self._failed = {"set": tgt.id, "gen": gen, "label": tgt.describe(), "step": rec.get("label", key),
                                "error": rec.get("error") or "not done"}
                self.pending = None
            self._work += 1
            return "failed"
        with self._lock:
            self.active, self.pending = tgt, None            # ready: it answers from now on
        self._work += 1
        return "swapped"

    def _prepare_set(self, ts, gen, tok, strict) -> str:
        """The reference and the models of training set ts: "done", "changed" (a newer change came in; the set is
        left half done) or, with strict (a set to replace the ready one), "failed" at the first failure of the
        reference or of a model the ready set has. Without strict the wanted models only, and failures stay steps."""
        from .modeling import predict, uncertainty
        self._building = ts
        own = ts.own_rows > 0
        if self._gen != gen or self._owner != tok:
            return "changed"
        if ts.ref is None and not self._failed_here("reference", ts):
            self._step("reference", "reference for the uncertainty metrics" + (f" on {ts.describe()}" if own else ""),
                       10, lambda: setattr(ts, "ref", uncertainty.Reference(ts.frame)), ts)
        if strict and ts.ref is None:
            return "failed"
        while True:
            if self._gen != gen or self._owner != tok:
                return "changed"
            act = self.active
            names = list(dict.fromkeys(list(act.models) + self._wanted)) if strict else list(self._wanted)
            todo = [n for n in names if n not in ts.models and not self._failed_here(f"model:{n}", ts)]
            if not todo:
                return "done"
            n, key = todo[0], f"model:{todo[0]}"
            cached = self._model_cached(n, ts)
            where = f" on {ts.describe()}" if own else " on every row"
            self._step(key, ("reading " if cached else "fitting ") + LABELS[n] + where,
                       1 if cached else predict.FIT_SECONDS.get(n, 60), lambda n=n: self._fit(n), ts)   # _fit fills self._building, i.e. ts
            if n not in ts.models and not self._failed_here(key, ts):          # (ii): a model or a failure
                self.steps[key].update(state="failed", error="the step ended without a model", set=ts.id)
            if strict and n in act.models and n not in ts.models:
                return "failed"

    def _load_rows(self):
        from .modeling import rows
        self.d = rows.load(self.ds.path)
        if self.d.attrs.get("build") != self.build:          # the file changed on disk since the data view loaded it
            raise RuntimeError("the data file changed since it was loaded; restart the workbench")

    def _fit(self, name, ts=None):
        """Model `name` of training set ts (default: the one the thread prepares)."""
        from .modeling import predict
        ts = ts or self._building or self.active
        if ts.weights is None:                               # ExCorr 2.0 alone: exactly as without own samples
            if name in NOT_STORED:
                ts.models[name] = predict.fit(name, ts.frame)
            else:
                ts.models[name] = predict.get(name, ts.frame, folder=self.cache / "models")[0]
        elif name in NOT_STORED:
            m = predict.fit(name, ts.frame, weights=ts.weights)
            m.info["training_set"] = {"id": ts.id, "own_rows": ts.own_rows, "own_factor": ts.own_factor}
            ts.models[name] = m
        else:
            ts.models[name] = predict.get(name, ts.frame, folder=self.cache / "models", weights=ts.weights,
                                          set_id=ts.id)[0]

    def _calibration_file(self) -> pathlib.Path:
        return calibration_file(self.build, self.cache)

    def _calibrate(self):
        from .modeling import evaluate, models, uncertainty
        f = self._calibration_file()
        if f.exists():
            try:
                obj = json.loads(f.read_text(encoding="utf-8"))
                self.cal = uncertainty.Calibration(pd.DataFrame(obj["table"]), obj["model"], obj["scheme"])
                return
            except (OSError, ValueError, KeyError, TypeError):
                f.unlink(missing_ok=True)                     # damaged: computed again below
        res = evaluate.cross_validate(models.make(CALIBRATION_MODEL), self.d, k=5, seed=0)
        cal = uncertainty.calibrate(self.d, res.mean, res.folds, lo=res.lo, hi=res.hi, model=CALIBRATION_MODEL,
                                    scheme="kfold5")
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(clean({"model": cal.model, "scheme": cal.scheme, "build": self.build,
                                         "table": cal.table.to_dict("records")})), encoding="utf-8")
        tmp.replace(f)
        self.cal = cal

    # ------------------------------------------------------------------ input help (no model needed)
    def _rows(self):
        """The rows of the ready training set (ExCorr 2.0 and, if used, your samples; the release frame itself
        without them), else the release rows; None before they are loaded. Input help, messages and the metrics all
        count these rows."""
        act = self.active
        return act.frame if act is not None else self.d

    def options(self) -> dict:
        """Suggestion lists for the page's inputs (predict.options) from the rows of the ready training set (counts
        of your samples as `own`); ready False until the rows are loaded; training_id: the set they come from."""
        from .modeling import predict
        act = self.active
        out = clean(predict.options(self._rows()))
        out["training_id"] = act.id if act is not None else None
        return out

    def check(self, items) -> dict:
        """What the server reads from each item, without a model (predict.check); with fewer checks before the rows
        are loaded."""
        from .modeling import predict
        if len(items) > MAX_QUERIES:
            raise ValueError(f"At most {MAX_QUERIES} rows at once.")
        from . import materials
        return clean(predict.check(items, self._rows(), materials.lookup()))

    def known_metals(self) -> set:
        """The base metals of the training rows (empty before they are loaded)."""
        from .modeling import predict
        voc = predict.vocabulary(self._rows())
        return set(voc["metals"]) if voc else set()

    # ------------------------------------------------------------------ predicting
    def predict(self, items, names, check: bool = True) -> dict:
        """Records of uncertainty.assess for the items (dicts of predict.build_queries' fields). A model asked for
        that the ready set does not have is never dropped silently: not_available [{model, label, reason}].
        check=False: as status."""
        from . import materials
        from .modeling import predict, uncertainty
        if check:
            self._check()
        act = self.active                          # the ready training set; a refit swaps it, never half
        if act is None or act.ref is None:
            raise ValueError("The models are being prepared; the page shows the progress.")
        missing = [n for n in names if n not in act.models]
        why = self.unavailable(missing) if missing else {}
        names = [n for n in names if n in act.models]
        if not items:
            raise ValueError("No compound given.")
        if len(items) > MAX_QUERIES:
            raise ValueError(f"At most {MAX_QUERIES} compounds at once.")
        labels = [str(it.get("name") or "") for it in items]
        # messages and metrics both count the rows of the ready training set (the release frame without own samples)
        q, msgs = predict.build_queries([{k: v for k, v in it.items() if k != "name"} for it in items], act.frame,
                                        materials.lookup())
        recs = uncertainty.assess(q, models={n: act.models[n] for n in names}, calibration=self.cal,
                                  reference=act.ref)
        for k, (r, m, lab) in enumerate(zip(recs, msgs, labels)):
            r["messages"] = m + r.get("messages", [])
            r["name"] = lab
            if isinstance(r.get("query"), dict):          # the composition as read (exported, read back by a table)
                row = q.iloc[k].to_dict()
                basis = predict.composition_of(row)[1]
                own = q.attrs["material_kind"][k] == "own" and basis == "printed"
                r["query"].update(material_composition=row["material_composition"] or None,
                                  composition_basis="own alloy" if own else basis)
        out = {"build": self.build, "models": names, "calibrated": self.cal is not None,
               "domain_rules": uncertainty.DOMAIN_RULES, "records": recs, "training": act.info()}
        if missing:                                # only then: the answer without it is as before
            out["not_available"] = [{"model": n, "label": LABELS.get(n, n),
                                     "reason": why.get(n) or "not prepared for this training set"} for n in missing]
        return clean(out)


# ---------------------------------------------------------------------------------------------- tables
def _text(p: pathlib.Path) -> str:
    """A text file as UTF-8, else as Windows-1252 (CSV saved by a German Excel: "°C", "µM")."""
    raw = p.read_bytes()
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp1252", errors="replace")


def read_table(path) -> dict:
    """Query items from a CSV (comma, semicolon or tab), a plain list of SMILES (.smi, .txt) or an Excel sheet
    (.xlsx, needs openpyxl). Columns are matched by name (TABLE_FIELDS); unknown columns are reported."""
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_file():
        raise ValueError(f"No file {p}.")
    suffix = p.suffix.lower()
    if suffix in (".smi", ".txt"):
        lines = [x.strip() for x in _text(p).splitlines()]
        items = [{"smiles": x.split()[0], "name": " ".join(x.split()[1:])} for x in lines if x and not x.startswith("#")]
        return {"items": items[:MAX_QUERIES], "rows": len(items), "columns": {"(first word)": "smiles"}, "ignored": []}
    if suffix in (".xlsx", ".xlsm"):
        try:
            t = pd.read_excel(p, dtype=str)
        except ImportError:
            raise ValueError("Reading Excel files needs the package openpyxl; save the sheet as CSV instead.") from None
    else:
        text = _text(p)
        try:
            sep = csv.Sniffer().sniff(text[:5000], delimiters=",;\t").delimiter
        except csv.Error:
            sep = ","
        from io import StringIO
        t = pd.read_csv(StringIO(text), sep=sep, dtype=str, keep_default_na=False)
    used, ignored = {}, []
    for c in t.columns:
        key = str(c).strip().lower().replace(" ", "_").replace("°", "").replace("(", "").replace(")", "")
        field = TABLE_FIELDS.get(key)
        if field and field not in used.values():
            used[str(c)] = field
        else:
            ignored.append(str(c))
    if "smiles" not in used.values():
        raise ValueError("The table needs a column SMILES (also read: isomeric_SMILES, structure).")
    items = []
    for _, r in t.iterrows():
        it = {f: ("" if pd.isna(r[c]) else str(r[c]).strip()) for c, f in used.items()}
        if not it.get("smiles"):
            continue
        if it.get("conc_mM") and not it.get("conc"):            # the page has conc + unit
            it["conc"], it["conc_unit"] = it["conc_mM"], "mM"
        it.pop("conc_mM", None)
        fam, mol = it.pop("medium_family", ""), it.pop("medium_conc_M", "")
        if fam and not it.get("medium"):                       # the page has the medium as printed
            it["medium"] = f"{mol} M {fam}" if mol else fam
        items.append({k: v for k, v in it.items() if v != ""})
    return {"items": items[:MAX_QUERIES], "rows": len(items), "columns": used, "ignored": ignored}


def export_rows(result: dict) -> list[dict]:
    """One flat row per record: the query, the verdict, each model's prediction in IP and IE, the nearest similarity,
    the expected error, and the messages."""
    from . import scale
    out = []
    for r in result.get("records", []):
        q = r.get("query") or {}
        row = {"name": r.get("name", ""), "smiles": q.get("input_smiles"), "base_metal": q.get("BaseMaterial"),
               "alloy": q.get("Alloy"), "composition": q.get("material_composition"),
               "composition_basis": q.get("composition_basis"),
               "medium_family": q.get("medium_family"), "medium_M": q.get("medium_conc_M"),
               "conc_mM": q.get("conc_mM"), "T_C": q.get("Temperatue_Celsius"), "time_h": q.get("duration_h"),
               "pH": q.get("pH"), "method": q.get("Method"),
               "verdict": (r.get("domain") or {}).get("verdict"),
               "reasons": "; ".join((r.get("domain") or {}).get("reasons") or [])}
        for sec in (r.get("sections") or {}).values():
            for m in sec:
                name, v = m.get("name", ""), m.get("value")
                if name.endswith("_prediction") and isinstance(v, list) and len(v) == 3:
                    model = name[: -len("_prediction")]
                    for lab, x in zip(("IP", "IP_lo90", "IP_hi90"), v):
                        row[f"{model}_{lab}"] = x
                    for lab, x in zip(("IE", "IE_lo90", "IE_hi90"), v):
                        row[f"{model}_{lab}_pct"] = None if x is None else round(float(scale.ie_of(x)), 2)
                elif name == "expected_abs_error" and isinstance(v, list) and len(v) == 2:
                    row["expected_abs_error_IP_median"], row["expected_abs_error_IP_q90"] = v
                elif name in ("nearest_similarity", "top5_mean_similarity", "near_structures", "near_values",
                              "near_mean", "near_sd", "model_disagreement_sd", "skill_in_cells"):
                    row[name] = v if not isinstance(v, list) else json.dumps(v)
        row["messages"] = " | ".join(r.get("messages") or [])
        tr = result.get("training") or {}
        if tr:                                   # the training set the prediction was made with
            row["training_set"] = tr.get("id")
            row["training_own_samples"] = tr.get("own_rows")
            row["training_own_factor"] = tr.get("own_factor")
        out.append(row)
    return out


def _no_formula(v):
    """A text cell that a spreadsheet would run as a formula (=, +, -, @ first) is written with a leading '."""
    return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v


def write_export(result: dict, path) -> pathlib.Path:
    p = pathlib.Path(str(path).strip().strip('"'))
    if not p.is_absolute():
        raise ValueError("Give the full path of the file (choose it in the dialog).")
    rows_ = export_rows(result)
    if not rows_:
        raise ValueError("Nothing to save.")
    df = pd.DataFrame(rows_)
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].map(_no_formula)
    if p.suffix.lower() == ".xlsx":
        try:
            df.to_excel(p, index=False)
        except ImportError:
            raise ValueError("Writing Excel files needs the package openpyxl; save as .csv instead.") from None
    else:
        if p.suffix.lower() != ".csv":
            p = p.with_suffix(".csv")
        df.to_csv(p, index=False, encoding="utf-8-sig")       # with BOM: Excel opens umlauts and Greek letters
    return p
